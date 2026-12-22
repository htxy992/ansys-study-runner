"""The whole SM study against an in-memory stand-in for Supabase (PostgREST filters, 1000-row limit)."""
import copy
import json
import random
import re
import time

import pytest

pytest.importorskip("optuna")
from pathlib import Path

from ansys_study_runner import cli, runner, sm
from ansys_study_runner.config import load_study
from ansys_study_runner.store import Supabase, SupabaseError

STUDY = Path(__file__).resolve().parents[1] / "studies/sm_naca2412.toml"
KEYS = {"studies": ("name",), "candidates": ("study_id", "idx"), "runs": ("study_id", "idx"), "workers": ("name",)}


class FakeSB(Supabase):
    def __init__(self):
        self.t = {k: [] for k in KEYS}
        self.outbox = None
        self.fail_next = 0

    def _get(self, row, col):
        parts = re.split(r"->>?", col)
        v = row.get(parts[0])
        for p in parts[1:]:
            v = v.get(p) if isinstance(v, dict) else None
        return v

    def _match(self, row, params):
        for k, f in (params or {}).items():
            if k in ("select", "order", "limit", "offset", "on_conflict"):
                continue
            op, val = f.split(".", 1)
            v = self._get(row, k)
            v = ("%g" % v) if isinstance(v, float) else str(v)
            if op == "eq" and v != val or op == "in" and v not in val.strip("()").split(","):
                return False
        return True

    def request(self, method, path, body=None, params=None, prefer=None, retries=4):
        if self.fail_next:
            self.fail_next -= 1
            raise SupabaseError("no connection")
        body = json.loads(json.dumps(body, allow_nan=False)) if body is not None else None
        if path == "rpc/claim_run":
            for r in sorted(self.t["runs"], key=lambda r: r["idx"]):
                if r["status"] == "pending":
                    r.update(status="running", worker=body["p_worker"], attempts=r["attempts"] + 1)
                    return [copy.deepcopy(r)]
            return []
        if path == "rpc/requeue_stale":
            return 0
        rows = self.t[path]
        if method == "GET":
            out = [r for r in rows if self._match(r, params)]
            if "order" in params:
                c, d = params["order"].split(".")
                out.sort(key=lambda r: r[c], reverse=d == "desc")
            o = int(params.get("offset", 0))
            return copy.deepcopy(out[o:o + min(int(params.get("limit", 1000)), 1000)])
        if method == "PATCH":
            hit = [r for r in rows if self._match(r, params)]
            for r in hit:
                r.update(copy.deepcopy(body))
            return copy.deepcopy(hit)
        new = body if isinstance(body, list) else [body]
        for n in new:
            same = [r for r in rows if all(r.get(k) == n.get(k) for k in KEYS[path])]
            if same and "merge-duplicates" not in (prefer or ""):
                raise SupabaseError("POST %s: HTTP 409: duplicate" % path)
        out = []
        for n in new:
            same = [r for r in rows if all(r.get(k) == n.get(k) for k in KEYS[path])]
            if same:
                same[0].update(n)
                out.append(same[0])
                continue
            base = {"id": "%s-%d" % (path, len(rows)), "created_at": "2026-12-22"}
            if path == "runs":
                base.update(status="pending", attempts=0)
            if path == "candidates":
                base.update(status="queued", score=None)
            rows.append({**base, **n})
            out.append(rows[-1])
        return copy.deepcopy(out)


def physics(p, rng):
    """Cheap stand-in: CD error shrinks with a small normal angle; some meshes crash."""
    ref = p["kind"] == "reference"
    cells = {1: 90000, 2: 180000}[p["level"]] if ref else int(7000 * (0.5 / p["face_size"]) ** 1.5)
    err = 0.0 if ref else 0.01 * p["normal_angle_deg"] + 0.004 * rng.random() / (1 + p["level"])
    n = 60
    x = [i / (n - 1) for i in range(n)]
    wall = {"x-coordinate": x * 2, "y-coordinate": [0.06 * (1 - v) + 0.01 for v in x] + [-0.06 * (1 - v) - 0.01 for v in x],
            "pressure-coefficient": [-1 + v for v in x] + [1 - v for v in x], "y-plus": [1.5] * (2 * n)}
    return {"status": "done", "cells": cells, "cl": 0.85 * (1 - err / 5), "cd": 0.0128 * (1 + err), "converged": True,
            "max_skewness": 0.7, "info": {"sm": {"wall": sm.wall_post(wall), "wall_faces": 100}}}


@pytest.fixture
def study(monkeypatch, tmp_path):
    sb = FakeSB()
    monkeypatch.setattr(cli, "Supabase", lambda *a, **k: sb)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    text = STUDY.read_text(encoding="utf-8").replace("doe_candidates = 40", "doe_candidates = 12").replace(
        "max_candidates = 400", "max_candidates = 160")
    f = tmp_path / "s.toml"
    f.write_text(text, encoding="utf-8")
    cli.main(["init", str(f)])
    rng = random.Random(1)
    calls = {"n": 0}

    def pipe(worker, run, p, rdir):
        calls["n"] += 1
        if p["kind"] == "family" and p["local_min_size"] < 4e-4 and p["face_size"] < 0.1:
            raise RuntimeError("Meshing produced no elements")
        if calls["n"] % 50 == 0:
            raise RuntimeError("Unexpected license problem; exiting.")
        if calls["n"] % 37 == 0:
            raise RuntimeError("random crash")
        return physics(p, rng)
    monkeypatch.setattr(sm, "pipeline", pipe)
    return sb, tmp_path


def test_study_runs_to_the_confirmation_phase(study, capsys):
    sb, tmp = study
    a = runner.Worker("sm-naca2412-search", tmp / "a", name="pc", device="cpu", sb=sb)
    b = runner.Worker("sm-naca2412-search", tmp / "b", name="laptop", device="cpu", sb=sb)
    for _ in range(400):                       # two workers taking turns
        if a.loop(exit_when_empty=True, max_runs=5) + b.loop(exit_when_empty=True, max_runs=3) == 0:
            break
    runs, cands = sb.t["runs"], sb.t["candidates"]
    assert len(runs) > 1000                    # more than one page
    assert {r["status"] for r in runs} <= {"done", "failed", "skipped"}
    assert {c["status"] for c in cands} <= {"done", "failed"}
    assert sum(c["phase"] != "confirm" for c in cands) >= 160 and sum(c["phase"] == "confirm" for c in cands) == 10
    for c in cands:
        fam = [r for r in runs if r["params"].get("candidate") == c["idx"]]
        assert sorted(r["params"]["level"] for r in fam) == list(range(8))
    refs = [(r["params"]["ref_key"], r["params"]["level"]) for r in runs if r["params"]["kind"] == "reference"]
    assert len(refs) == len(set(refs))
    # random crashes and a busy license never cost a mesh that can be made
    bad = [r for r in runs if r["status"] == "failed" and "no elements" not in r["error"]]
    assert len(bad) <= 2
    # the search moves to better settings
    opt = [c["score"] for c in cands if c["phase"] == "opt" and c["score"] is not None]
    assert sorted(opt[-40:])[20] < sorted(c["score"] for c in cands if c["phase"] == "doe" and c["score"] is not None)[4]
    cli.main(["status", "sm-naca2412-search"])
    out = capsys.readouterr().out
    assert "<- V9" in out and "RESULT: candidate" in out and "still running" not in out


def test_sync_scores_what_an_outage_left_behind(study):
    sb, tmp = study
    w = runner.Worker("sm-naca2412-search", tmp / "a", name="pc", device="cpu", sb=sb)
    orig, sm_after = sm.after_run, []
    sm.after_run = lambda *a: sm_after.append(1)       # network down after every run
    try:
        w.loop(max_runs=12, exit_when_empty=True)
    finally:
        sm.after_run = orig
    base = next(c for c in sb.t["candidates"] if c["phase"] == "baseline")
    assert base["status"] == "queued"
    sm.sync(w)
    assert base["status"] == "done"
