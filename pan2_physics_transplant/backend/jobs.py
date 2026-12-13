"""Thread-based in-memory job registry (one daemon thread per job).

start_job(kind, step_names, fn) -> JobState  ; fn(progress) runs in a background thread.
progress(step_name, status, detail="") updates a step (unknown step names are appended).
"""
from __future__ import annotations

import logging
import secrets
import threading
import traceback
from typing import Any, Callable

from . import config
from .schemas import JobState, JobStep

log = logging.getLogger("jobs")

_LOCK = threading.RLock()
_JOBS: dict[str, JobState] = {}
_MAX_JOBS = 200
_STEP_STATUSES = {"pending", "running", "done", "error"}
_STATUS_ALIASES = {"ok": "done", "cached": "done", "skipped": "done", "failed": "error", "start": "running"}


def _to_dict(result: Any) -> Any:
    if result is None:
        return None
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if isinstance(result, dict):
        return {k: _to_dict(v) for k, v in result.items()}
    if isinstance(result, (list, tuple)):
        return [_to_dict(v) for v in result]
    return result


def _update_step(job_id: str, name: str, status: str, detail: str = "") -> None:
    status = _STATUS_ALIASES.get(status, status)
    if status not in _STEP_STATUSES:
        status = "running"
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        for step in job.steps:
            if step.name == name:
                step.status = status
                step.detail = str(detail or "")
                return
        job.steps.append(JobStep(name=name, status=status, detail=str(detail or "")))


def _prune() -> None:
    if len(_JOBS) <= _MAX_JOBS:
        return
    finished = [j for j in _JOBS.values() if j.status != "running"]
    finished.sort(key=lambda j: j.created_at)
    for j in finished[: len(_JOBS) - _MAX_JOBS]:
        _JOBS.pop(j.job_id, None)


def start_job(kind: str, step_names: list[str], fn: Callable[[Callable[..., None]], Any]) -> JobState:
    job_id = f"job-{kind}-{secrets.token_hex(4)}"
    job = JobState(job_id=job_id, kind=kind, status="running",
                   steps=[JobStep(name=n) for n in step_names], created_at=config.now_iso())
    with _LOCK:
        _JOBS[job_id] = job
        _prune()

    def progress(step: str, status: str = "running", detail: str = "") -> None:
        _update_step(job_id, step, status, detail)

    def runner() -> None:
        try:
            result = _to_dict(fn(progress))
        except Exception as exc:
            tb = traceback.format_exc(limit=6)
            log.error("job %s failed: %s\n%s", job_id, exc, tb)
            with _LOCK:
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                for s in job.steps:
                    if s.status == "running":
                        s.status = "error"
            return
        with _LOCK:
            job.result = result if isinstance(result, dict) else {"value": result}
            for s in job.steps:
                if s.status == "running":
                    s.status = "done"
            job.status = "done"

    threading.Thread(target=runner, name=job_id, daemon=True).start()
    return get_job(job_id)


def get_job(job_id: str) -> JobState | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return job.model_copy(deep=True) if job else None


def list_jobs() -> list[JobState]:
    with _LOCK:
        return [j.model_copy(deep=True) for j in _JOBS.values()]
