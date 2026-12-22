"""Worker: claim a run from Supabase, build geometry, mesh, solve, report. Repeat."""

from __future__ import annotations

import json
import logging
import platform
import re
import shutil
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .config import Study, study_from_dict
from .flow import Flow
from .fluent import detect_gpu, run_fluent
from .geometry import DomainSpec, build_domain
from .naca import AirfoilSpec
from .store import Supabase
from . import sm as smmod

log = logging.getLogger("ansys_study_runner")


def domain_for(params: dict) -> DomainSpec:
    af = AirfoilSpec(code=str(params["naca"]), n_points=int(params["n_points"]), spacing=params["spacing"],
                     te_mode=params["te_mode"], te_cut=float(params["te_cut"]), chord=1.0)
    return DomainSpec(af, farfield_radius=float(params["farfield_radius"]))


def mesh_args(params: dict, flow: Flow) -> dict:
    c = flow.chord
    return {
        "method": params["method"],
        "first_layer_height": flow.first_layer_height(float(params["yplus_target"])),
        "inflation_layers": int(params["inflation_layers"]),
        "inflation_growth": float(params["inflation_growth"]),
        "surface_divisions": int(params["surface_divisions"]),
        "surface_bias": float(params["surface_bias"]),
        "te_divisions": int(params["te_divisions"]),
        "farfield_size": float(params["farfield_size"]) * c,
        "growth_rate": float(params["growth_rate"]),
    }


# Ansys Student runs one application at a time, so the runner has to wait while someone uses Ansys.
LICENSE_BUSY = re.compile(r"unexpected licen[sc]e problem|licen[sc]e[^\n]{0,60}(not available|denied|failed|could not|in use|limit)"
                          r"|(could not|failed to|unable to)[^\n]{0,40}licen[sc]e", re.I)
RECYCLE_AFTER = 25          # Ansys meshes per Workbench session
KEEP_MESH_BYTES = 5_000_000


class Heartbeat(threading.Thread):
    def __init__(self, sb: Supabase, run_id: str, worker: str, every: float = 60.0) -> None:
        super().__init__(daemon=True)
        self.sb, self.run_id, self.worker, self.every = sb, run_id, worker, every
        self._done = threading.Event()

    def run(self) -> None:
        while not self._done.wait(self.every):
            try:
                now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                self.sb.update("runs", {"id": self.run_id}, {"heartbeat_at": now})
                self.sb.update("workers", {"name": self.worker}, {"last_seen": now})
            except Exception as e:  # keep solving even if the network drops
                log.warning("heartbeat failed: %s", e)

    def stop(self) -> None:
        self._done.set()


class Worker:
    def __init__(self, study_name: str, workdir: Path, name: str | None = None, device: str | None = None,
                 sb: Supabase | None = None) -> None:
        self.study_name = study_name
        self.workdir = Path(workdir)
        self.sb = sb or Supabase(outbox=self.workdir / "outbox.sqlite")
        rows = self.sb.select("studies", name=f"eq.{study_name}")
        if not rows:
            raise SystemExit(f"Study '{study_name}' not found in Supabase; run 'ansys-study init' first.")
        self.study_row = rows[0]
        self.study: Study = study_from_dict(self.study_row["config"])
        self.is_sm = smmod.is_sm(self.study.raw)
        self.device = device or self.study.solver.device
        if self.device == "gpu" and self.study.solver.mode != "slab":
            raise SystemExit('device "gpu" needs a study with mode = "slab"')
        self.name = name or f"{socket.gethostname()}-{self.device}"
        self.mesher = None
        self.gpu = detect_gpu()

    def register(self) -> None:
        gpu = ", ".join(g["name"] for g in self.gpu.get("gpus", [])) or None
        self.sb.insert("workers", {"name": self.name, "device": self.device, "gpu": gpu,
                                   "host": {"os": platform.platform(), "python": platform.python_version(),
                                            "cuda": self.gpu.get("cuda")},
                                   "last_seen": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, upsert_on="name")

    def claim(self) -> dict | None:
        rows = self.sb.rpc("claim_run", {"p_study": self.study_name, "p_worker": self.name, "p_device": self.device})
        return rows[0] if rows else None

    def loop(self, exit_when_empty: bool = False, max_runs: int | None = None, idle_sleep: float = 60.0) -> int:
        self.register()
        if self.is_sm:
            smmod.sync(self)
        done = 0
        last_requeue = 0.0
        fast_failures = 0
        try:
            while max_runs is None or done < max_runs:
                if time.time() - last_requeue > 600:
                    try:
                        n = self.sb.rpc("requeue_stale", {"p_minutes": int(self.study.solver.timeout_min) + 30})
                        if n:
                            log.info("requeued %s stale runs", n)
                    except Exception as e:
                        log.warning("requeue_stale failed: %s", e)
                    last_requeue = time.time()
                self.sb.flush()
                run = self.claim()
                if not run and self.is_sm:
                    try:
                        n = smmod.refill(self)
                    except Exception as e:
                        log.warning("refill failed: %s", e)
                        n = 0
                    if n:
                        log.info("queued %s runs for new candidates", n)
                        continue
                if not run:
                    if exit_when_empty:
                        log.info("queue empty, stopping")
                        break
                    time.sleep(idle_sleep)
                    continue
                res = self.execute(run)
                done += 1
                if res.get("_license_busy"):
                    log.info("Ansys license in use; trying again in 10 minutes")
                    time.sleep(600)
                # Something is broken on this PC (disk full, Ansys update ...): do not burn through the queue.
                fast_failures = fast_failures + 1 if res.get("error") and res["duration_s"] < 45 else 0
                if fast_failures >= 4:
                    log.error("%d runs in a row failed at once; pausing for 30 minutes", fast_failures)
                    time.sleep(1800)
        finally:
            if self.mesher:
                self.mesher.close()
            self.sb.update("workers", {"name": self.name}, {"current_run": None})
        return done

    def execute(self, run: dict) -> dict:
        idx = run["idx"]
        params = dict(run["params"]) if getattr(self, "is_sm", False) else self.study.params(run["params"])
        rdir = self.workdir / "runs" / f"{idx:05d}"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
        log.info("run %s (%s): %s", idx, run["phase"], json.dumps(run["params"]))
        if run["id"] != "local":
            try:
                self.sb.update("workers", {"name": self.name}, {"current_run": run["id"]})
            except Exception as e:
                log.warning("worker status not sent: %s", e)
        hb = Heartbeat(self.sb, run["id"], self.name)
        hb.start()
        t0 = time.time()
        patch: dict[str, Any] = {}
        try:
            patch = self._pipeline(run, params, rdir)
        except Exception as e:
            log.error("run %s failed: %s", idx, e)
            patch = {"status": "failed", "error": "".join(traceback.format_exception_only(type(e), e))[-2000:]}
            (rdir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            hb.stop()
        patch["duration_s"] = round(time.time() - t0, 1)
        patch["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        retry = busy = False
        if getattr(self, "is_sm", False) and run.get("id") != "local" and patch.get("status") == "failed":
            busy = bool(LICENSE_BUSY.search(patch.get("error") or ""))
            retry = busy or run.get("attempts", 1) < 2          # Ansys Meshing sometimes crashes at random
        points = patch.pop("_points", [])
        (rdir / "result.json").write_text(json.dumps({"run": patch, "points": points}, indent=2, default=str),
                                          encoding="utf-8")
        if retry:
            patch = {"status": "pending", "worker": None, "error": patch.get("error"), "duration_s": patch["duration_s"],
                     "attempts": run.get("attempts", 1) - (1 if busy else 0)}
        elif patch.get("status") == "done":
            patch["error"] = None
        self.sb.durable("PATCH", "runs", patch, params={"id": f"eq.{run['id']}"}, prefer="return=minimal")
        if points:
            rows = [{"run_id": run["id"], **p} for p in points]
            self.sb.durable("POST", "polar_points", rows, params={"on_conflict": "run_id,aoa"},
                            prefer="resolution=merge-duplicates,return=minimal")
        log.info("run %s %s in %.0f s: cl=%s cd=%s cells=%s", idx, patch.get("status"), patch["duration_s"],
                 patch.get("cl"), patch.get("cd"), patch.get("cells"))
        self._tidy(rdir)
        if retry:
            return {**patch, "_license_busy": busy}
        if getattr(self, "is_sm", False) and run.get("id") != "local":
            try:
                self.sb.flush()
                smmod.after_run(self, run)
            except Exception as e:
                log.warning("candidate update failed: %s", e)
        return patch

    def _tidy(self, rdir: Path) -> None:
        """Weeks of runs: drop large meshes and restart Workbench (with a clean folder) now and then."""
        for f in rdir.glob("*.msh"):
            if f.stat().st_size > KEEP_MESH_BYTES:
                f.unlink(missing_ok=True)
        if self.mesher is not None and self.mesher.count >= RECYCLE_AFTER:
            folder = self.mesher.project_dir
            self.mesher.close()
            self.mesher = None
            shutil.rmtree(folder, ignore_errors=True)

    def _pipeline(self, run: dict, params: dict, rdir: Path) -> dict:
        if getattr(self, "is_sm", False):
            return smmod.pipeline(self, run, params, rdir)
        st = self.study
        mode = st.solver.mode
        flow = st.flow
        # geometry
        dom = build_domain(domain_for(params))
        info = dom.write(rdir / "domain.step", rdir / "domain.json")
        if mode == "slab":
            info["span"] = float(params["span"]) * flow.chord
        # mesh
        if self.mesher is None:
            from .mesh import WorkbenchMesher
            self.mesher = WorkbenchMesher(self.workdir / "workbench")
        margs = mesh_args(params, flow)
        if mode == "slab":
            margs["span"] = info["span"]
        t = time.time()
        stats = self.mesher.mesh(rdir / "domain.step", info, margs, rdir / "mesh.msh", mode=mode)
        mesh_s = time.time() - t
        cells = int(stats.get("elements") or 0)
        patch: dict[str, Any] = {
            "mesh_s": round(mesh_s, 1), "cells": cells, "nodes": stats.get("nodes"),
            "max_skewness": (stats.get("skewness") or {}).get("max"),
            "avg_skewness": (stats.get("skewness") or {}).get("avg"),
            "first_layer_height": margs["first_layer_height"],
            "info": {"te_thickness": info["te_thickness"], "mesh_messages": stats.get("messages"),
                     "orthogonal_meshing": stats.get("orthogonal"), "aspect_ratio": stats.get("aspect_ratio"),
                     "worker_device": self.device},
        }
        if cells > st.cell_limit:
            patch.update(status="skipped", error=f"{cells} cells exceed the cell limit ({st.cell_limit})")
            return patch
        # solve
        aoa = st.polar if run["phase"] == "polar" else st.aoa
        fp = {"mode": mode, "device": self.device, "processes": st.solver.processes,
              "precision": st.solver.precision, "gpu_ids": st.solver.gpu_ids, "aoa": aoa,
              "chunk": st.solver.chunk, "max_iterations": st.solver.max_iterations,
              "tolerance": st.solver.tolerance, "loose_tolerance": st.solver.loose_tolerance, "chord": flow.chord, "velocity": flow.velocity,
              "density": flow.density, "viscosity": flow.viscosity, "turbulence_model": flow.turbulence_model,
              "turbulent_intensity": flow.turbulent_intensity,
              "turbulent_viscosity_ratio": flow.turbulent_viscosity_ratio,
              "span": info.get("span")}
        res = run_fluent(rdir / "mesh.msh", rdir / "fluent", fp, timeout_s=st.solver.timeout_min * 60)
        pts = res.get("points") or []
        patch["solve_s"] = res.get("wall_s")
        patch["min_orth_quality"] = res.get("min_orth_quality")
        patch["info"]["fluent_warnings"] = res.get("warnings")
        if pts:
            main = next((p for p in pts if abs(p["aoa"] - st.aoa[0]) < 1e-9), pts[0])
            # strict: Cl/Cd settled to the tolerance; loose: mean of a small remaining oscillation
            patch.update(cl=main["cl"], cd=main["cd"], cm=main["cm"], yplus_avg=main["yplus_avg"],
                         yplus_max=main["yplus_max"], converged=all(p.get("converged_loose", p["converged"]) for p in pts),
                         iterations=sum(p["iterations"] for p in pts))
            patch["info"]["convergence"] = [{k: p.get(k) for k in ("aoa", "converged", "cl_amp", "cd_amp", "history")}
                                            for p in pts]
            patch["_points"] = [{k: p.get(k) for k in ("aoa", "cl", "cd", "cm", "yplus_avg", "yplus_max",
                                                       "iterations", "converged")} for p in pts]
        if res.get("ok"):
            patch["status"] = "done"
        else:
            patch["status"] = "failed"
            patch["error"] = (res.get("error") or "")[-1500:] + "\n" + (res.get("transcript_tail") or "")[-800:]
        return patch
