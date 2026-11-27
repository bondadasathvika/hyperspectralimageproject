"""Background job manager (threads) for training and inference, with progress reporting."""
from __future__ import annotations

import threading
import traceback
import uuid
from typing import Callable

from app.core.logging import get_logger
from app.utils.store import now_iso

log = get_logger("jobs")


class JobManager:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._stops: dict[str, threading.Event] = {}

    def submit(self, kind: str, fn: Callable, **kwargs) -> str:
        jid = f"job-{uuid.uuid4().hex[:10]}"
        stop = threading.Event()
        with self._lock:
            self._jobs[jid] = {"job_id": jid, "kind": kind, "status": "queued", "progress": 0.0, "message": "",
                               "created": now_iso(), "finished": None, "result": None, "error": None,
                               "epoch": None, "total_epochs": None, "stage": None, "train_loss": None,
                               "val_loss": None, "history": []}
            self._stops[jid] = stop

        def progress(**kw):
            with self._lock:
                j = self._jobs[jid]
                if "pct" in kw:
                    j["progress"] = float(kw.pop("pct"))
                if "epoch" in kw and kw.get("total_epochs"):
                    j["progress"] = 100.0 * kw["epoch"] / kw["total_epochs"]
                if "history" in kw:
                    j["history"] = [dict(h) for h in kw.pop("history")]
                j.update(kw)

        def run():
            self._set(jid, status="running", message="started")
            try:
                res = fn(progress=progress, should_stop=stop.is_set, **kwargs)
                self._set(jid, status="completed", progress=100.0, result=res, finished=now_iso(), message="completed")
            except Exception as e:  # noqa: BLE001
                log.error(f"Job {jid} failed: {e}\n{traceback.format_exc()}")
                status = "cancelled" if type(e).__name__ == "Stopped" else "failed"
                self._set(jid, status=status, error=str(e) or type(e).__name__, finished=now_iso())

        threading.Thread(target=run, daemon=True, name=jid).start()
        return jid

    def _set(self, jid, **kw):
        with self._lock:
            self._jobs[jid].update(kw)

    def get(self, jid: str) -> dict:
        with self._lock:
            if jid not in self._jobs:
                raise KeyError(f"Job '{jid}' not found")
            return dict(self._jobs[jid])

    def cancel(self, jid: str):
        self._stops[jid].set()

    def list(self):
        with self._lock:
            return [{k: v for k, v in j.items() if k != "history"} for j in self._jobs.values()]


JOBS = JobManager()
