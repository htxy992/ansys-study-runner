"""Supabase (PostgREST) client with a local outbox, so a dropped connection never loses a result."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

log = logging.getLogger("ansys_study_runner.store")


class SupabaseError(RuntimeError):
    pass


class Supabase:
    def __init__(self, url: str | None = None, key: str | None = None, outbox: Path | None = None) -> None:
        self.url = (url or os.environ.get("SUPABASE_URL", "")).rstrip("/")
        self.key = key or os.environ.get("SUPABASE_SECRET_KEY", "") or os.environ.get("SUPABASE_KEY", "")
        if not self.url or not self.key:
            raise SupabaseError("Set SUPABASE_URL and SUPABASE_SECRET_KEY (in .env next to your study file).")
        self.outbox = Outbox(outbox) if outbox else None

    # -- HTTP -----------------------------------------------------------

    def _headers(self, prefer: str | None = None) -> dict:
        h = {"apikey": self.key, "Content-Type": "application/json", "Accept": "application/json"}
        if self.key.startswith("eyJ"):  # legacy JWT keys also go in Authorization
            h["Authorization"] = "Bearer " + self.key
        if prefer:
            h["Prefer"] = prefer
        return h

    def request(self, method: str, path: str, body: Any = None, params: dict | None = None,
                prefer: str | None = None, retries: int = 4) -> Any:
        url = f"{self.url}/rest/v1/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params, safe="(),.*:")
        data = json.dumps(body).encode() if body is not None else None
        last: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=data, method=method, headers=self._headers(prefer))
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(2 * (attempt + 1))
                    last = SupabaseError(f"HTTP {e.code}: {text}")
                    continue
                raise SupabaseError(f"{method} {path}: HTTP {e.code}: {text}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                time.sleep(3 * (attempt + 1))
        raise SupabaseError(f"{method} {path}: no connection ({last})")

    def rpc(self, fn: str, args: dict) -> Any:
        return self.request("POST", f"rpc/{fn}", args)

    def select(self, table: str, **filters: str) -> list[dict]:
        params = {"select": filters.pop("select", "*")}
        params.update(filters)
        return self.request("GET", table, params=params) or []

    def select_all(self, table: str, **filters: str) -> list[dict]:
        """Every matching row in idx order; the API returns at most 1000 rows per request."""
        out: list[dict] = []
        while True:
            page = self.select(table, order="idx.asc", limit="1000", offset=str(len(out)), **filters)
            out += page
            if len(page) < 1000:
                return out

    def insert(self, table: str, rows: list[dict] | dict, upsert_on: str | None = None) -> list[dict]:
        prefer = "return=representation"
        params = None
        if upsert_on:
            prefer += ",resolution=merge-duplicates"
            params = {"on_conflict": upsert_on}
        return self.request("POST", table, rows, params=params, prefer=prefer) or []

    def update(self, table: str, match: dict, values: dict) -> list[dict]:
        params = {k: f"eq.{v}" for k, v in match.items()}
        return self.request("PATCH", table, values, params=params, prefer="return=representation") or []

    # -- writes that must not be lost --------------------------------------

    def durable(self, method: str, path: str, body: Any, params: dict | None = None, prefer: str | None = None) -> None:
        """Send now; on connection failure keep it in the outbox and resend later."""
        if self.outbox:
            self.flush()
        try:
            self.request(method, path, body, params=params, prefer=prefer)
        except SupabaseError as e:
            if self.outbox and "no connection" in str(e):
                log.warning("Supabase unreachable, queued locally: %s %s", method, path)
                self.outbox.put(method, path, body, params, prefer)
            else:
                raise

    def flush(self) -> int:
        if not self.outbox:
            return 0
        sent = 0
        for oid, (method, path, body, params, prefer) in self.outbox.items():
            try:
                self.request(method, path, body, params=params, prefer=prefer, retries=1)
            except SupabaseError as e:
                if "no connection" in str(e):
                    break
                log.error("dropping queued write %s %s: %s", method, path, e)
            self.outbox.remove(oid)
            sent += 1
        return sent


class Outbox:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("create table if not exists outbox (id integer primary key, payload text not null)")
        self.db.commit()

    def put(self, *payload: Any) -> None:
        self.db.execute("insert into outbox (payload) values (?)", (json.dumps(payload),))
        self.db.commit()

    def items(self) -> list[tuple[int, list]]:
        return [(i, json.loads(p)) for i, p in self.db.execute("select id, payload from outbox order by id")]

    def remove(self, oid: int) -> None:
        self.db.execute("delete from outbox where id = ?", (oid,))
        self.db.commit()


def load_env(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    for p in [path] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]:
        if p and p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return
