"""FastAPI app for the Physics Transplant Console (routes per CONTRACT.md "HTTP API").

Run:  python -m uvicorn backend.server:app --port 8000     (or: python -m backend.server)
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import benchmark, config, jobs, pipeline

log = logging.getLogger("server")

VERSION = "1.0"

app = FastAPI(title="Physics Transplant Console")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)
# frontend/ may still be empty while it is being written; don't fail at import.
app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR), check_dir=False), name="static")

_PLACEHOLDER = """<!doctype html><html><head><meta charset="utf-8"><title>Physics Transplant Console</title></head>
<body style="font-family:system-ui;background:#0b0f14;color:#e6edf3;padding:40px">
<h1>Physics Transplant Console</h1><p>Backend is running. <code>frontend/index.html</code> is not built yet.</p>
<p>Try <a style="color:#58a6ff" href="/api/health">/api/health</a> or <a style="color:#58a6ff" href="/docs">/docs</a>.</p>
</body></html>"""

_MEDIA = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json"}


# ----------------------------------------------------------------- bodies
class ProbeRequest(BaseModel):
    scenario_id: str
    source: Literal["A", "B"]
    seed: int = 1000


class CompareRequest(BaseModel):
    scenario_id: str
    seed: int = 1000
    reuse_cards: bool = True
    reference_cards: list[Literal["A", "B"]] = []   # ground these sources on a Verified Reference Card


class MysteryRequest(BaseModel):
    seed: int = 1000
    reuse_cards: bool = False   # the fresh probe is the point of the mystery chain


# ----------------------------------------------------------------- helpers
def _scenario_or_404(scenario_id: str):
    try:
        return pipeline.get_scenario(scenario_id)
    except KeyError:
        raise HTTPException(404, f"unknown scenario {scenario_id!r}")
    except ImportError as exc:
        raise HTTPException(503, f"scenarios module unavailable: {exc}")


def _safe_part(part: str) -> bool:
    return bool(part) and part not in (".", "..") and not any(c in part for c in "/\\:") and "\x00" not in part


# ----------------------------------------------------------------- pages / files
@app.get("/", include_in_schema=False)
def index():
    page = Path(config.FRONTEND_DIR) / "index.html"
    if page.is_file():
        return FileResponse(page, media_type="text/html")
    return HTMLResponse(_PLACEHOLDER)


@app.get("/runs/{run_id}/{filename}", include_in_schema=False)
@app.head("/runs/{run_id}/{filename}", include_in_schema=False)
def run_file(run_id: str, filename: str):
    """Cached run files. FileResponse honours HTTP Range (206) so the browser can scrub the mp4."""
    if not (_safe_part(run_id) and _safe_part(filename)):
        raise HTTPException(404, "not found")
    path = Path(config.RUNS_DIR) / run_id / filename
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type=_MEDIA.get(path.suffix.lower()),
                        headers={"Cache-Control": "no-cache"})


# ----------------------------------------------------------------- api
@app.get("/api/health")
def health():
    return {"backend": config.backend_name(), "reactor_configured": bool(config.reactor_api_key()),
            "version": VERSION}


@app.get("/api/scenarios")
def scenarios():
    try:
        items = pipeline.list_scenarios()
    except ImportError as exc:
        raise HTTPException(503, f"scenarios module unavailable: {exc}")
    out = []
    for sc in items:
        d = sc.model_dump(mode="json")
        d["has_cache"] = pipeline.latest_bundle(sc.id) is not None
        out.append(d)
    return out


@app.get("/api/scenario/{scenario_id}/latest")
def scenario_latest(scenario_id: str):
    bundle = pipeline.latest_bundle(scenario_id)
    if bundle is None:
        raise HTTPException(404, f"no cached run for {scenario_id!r}")
    return bundle


@app.get("/api/cards")
def cards():
    return [c.model_dump(mode="json") for c in pipeline.list_latest_cards()]


@app.post("/api/run-probe")
def run_probe(req: ProbeRequest):
    sc = _scenario_or_404(req.scenario_id)
    if req.source not in {s.key for s in sc.sources}:
        raise HTTPException(404, f"scenario {req.scenario_id!r} has no source {req.source!r}")

    def fn(progress):
        card, audit = pipeline.run_source_probe(req.scenario_id, req.source, req.seed, progress=progress)
        return {"card": card.model_dump(mode="json") if card else None, "audit": audit.model_dump(mode="json")}

    job = jobs.start_job("probe", pipeline.probe_step_names(sc, req.source), fn)
    return {"job_id": job.job_id}


@app.post("/api/run-compare")
def run_compare(req: CompareRequest):
    sc = _scenario_or_404(req.scenario_id)
    if sc.kind == "mystery":
        steps = pipeline.mystery_step_names(sc)
        job = jobs.start_job("mystery", steps, lambda p: pipeline.run_mystery_chain(
            seed=req.seed, reuse_cards=req.reuse_cards, progress=p))
    else:
        steps = pipeline.compare_step_names(sc)
        job = jobs.start_job("compare", steps, lambda p: pipeline.run_compare(
            req.scenario_id, seed=req.seed, reuse_cards=req.reuse_cards, progress=p,
            reference_cards=tuple(req.reference_cards)))
    return {"job_id": job.job_id}


@app.get("/api/reference-card/{scenario_id}/{key}")
def get_reference_card(scenario_id: str, key: str):
    _scenario_or_404(scenario_id)
    if key not in ("A", "B"):
        raise HTTPException(404, "source must be A or B")
    try:
        return pipeline.reference_card(scenario_id, key).model_dump(mode="json")
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/live-audit")
def live_audit():
    """Real FastPAN2 clips (backend reactor) with their physics audits, newest first."""
    return {"runs": pipeline.list_live_audits()}


@app.get("/api/export-rejected/{run_id}")
def export_rejected(run_id: str):
    """PAN-3 rejected sample for a clip that broke its known law (written at gating time, or built now)."""
    if not _safe_part(run_id):
        raise HTTPException(404, "not found")
    path = pipeline._rejected_path(run_id)
    if not path.is_file():
        audit = pipeline._run_audit(run_id)
        if audit is None or audit.status != "VIOLATION":
            raise HTTPException(404, "no rejected sample: the clip is not a VIOLATION")
        if audit.training_grade is False:
            raise HTTPException(409, "not exported: the measurement is not training grade — "
                                     + "; ".join(audit.quality_issues[:2]))
        pipeline._write_json(path, pipeline.build_rejected_sample(audit))
    return FileResponse(path, media_type="application/json", filename=f"pan3_rejected_{run_id}.json")


@app.post("/api/run-mystery-chain")
def run_mystery_chain(req: MysteryRequest | None = None):
    req = req or MysteryRequest()
    sc = _scenario_or_404(pipeline.MYSTERY_ID)
    job = jobs.start_job("mystery", pipeline.mystery_step_names(sc), lambda p: pipeline.run_mystery_chain(
        seed=req.seed, reuse_cards=req.reuse_cards, progress=p))
    return {"job_id": job.job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"unknown job {job_id!r}")
    return job.model_dump(mode="json")


@app.get("/api/benchmark")
def get_benchmark():
    path = Path(config.BENCHMARK_SUMMARY)
    if not path.is_file():
        raise HTTPException(404, "no benchmark yet — run POST /api/benchmark/run or python -m backend.benchmark")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise HTTPException(500, "benchmark_summary.json is corrupt")


@app.post("/api/benchmark/run")
def run_benchmark_job(body: dict | None = None):
    try:
        steps = benchmark.step_names()
    except ImportError as exc:
        raise HTTPException(503, f"scenarios module unavailable: {exc}")
    job = jobs.start_job("benchmark", steps, lambda p: benchmark.run_benchmark(progress=p))
    return {"job_id": job.job_id}


@app.get("/api/export-pair/{pair_id}")
def export_pair(pair_id: str):
    pair = pipeline.load_pair(pair_id)
    if pair is None:
        raise HTTPException(404, f"unknown pair {pair_id!r}")
    return JSONResponse(pair, headers={
        "Content-Disposition": f'attachment; filename="pan3_pair_{pair_id}.json"'})


# --------------------------------------------------------------- manual tracking fixes
class CalibrateRequest(BaseModel):
    p1: list[float]
    p2: list[float]
    length_m: float


class BallColorRequest(BaseModel):
    t: float = 0.0
    x: float
    y: float
    apply_to_future: bool = True


def _tuning_call(fn, *args, **kwargs):
    from . import tuning

    try:
        return fn(*args, **kwargs)
    except tuning.TuningError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # keep the stage alive; surface the reason
        logging.getLogger(__name__).exception("tracking fix failed")
        raise HTTPException(500, f"re-audit failed: {exc}")


@app.post("/api/runs/{run_id}/calibrate")
def calibrate_run(run_id: str, req: CalibrateRequest):
    """Click-to-calibrate: two points `length_m` apart in video pixels -> px/m -> re-audit."""
    from . import tuning

    return _tuning_call(tuning.calibrate_points, run_id, req.p1, req.p2, req.length_m)


@app.post("/api/runs/{run_id}/ball-color")
def ball_color(run_id: str, req: BallColorRequest):
    """Click-the-ball: sample its HSV at (x, y, t), track that colour, re-audit."""
    from . import tuning

    return _tuning_call(tuning.pick_ball_color, run_id, req.t, req.x, req.y, req.apply_to_future)


@app.post("/api/runs/{run_id}/reset-tracking")
def reset_tracking(run_id: str):
    from . import tuning

    return _tuning_call(tuning.reset_overrides, run_id)


@app.get("/api/tracking-defaults")
def get_tracking_defaults():
    from . import tuning

    return tuning.tracking_defaults()


@app.delete("/api/tracking-defaults")
def clear_tracking_defaults():
    from . import tuning

    tuning.clear_tracking_defaults()
    return {"cleared": True}


# --------------------------------------------------------------- 20 s X demo clip
class SocialRequest(BaseModel):
    scenario_id: str = "lunar_golf"
    include_mystery: bool = True


SOCIAL_STEPS = ["Load cached runs", "Render frames", "Encode MP4 (ffmpeg)"]
_SOCIAL_LOCK = threading.Lock()  # one export at a time: each one decodes three clips into memory


@app.post("/api/export-social")
def export_social(req: SocialRequest | None = None):
    req = req or SocialRequest()
    _scenario_or_404(req.scenario_id)

    if not _SOCIAL_LOCK.acquire(blocking=False):
        raise HTTPException(409, "an X clip export is already running — wait for it to finish")

    def work(progress):
        from . import social

        try:
            return social.export_social_clip(req.scenario_id, include_mystery=req.include_mystery,
                                             progress=progress)
        finally:
            _SOCIAL_LOCK.release()

    job = jobs.start_job("social", SOCIAL_STEPS, work)
    return {"job_id": job.job_id}


@app.get("/exports/{filename}", include_in_schema=False)
@app.head("/exports/{filename}", include_in_schema=False)
def export_file(filename: str):
    if not _safe_part(filename) or not filename.endswith(".mp4"):
        raise HTTPException(404, "not found")
    path = Path(config.DATA_DIR) / "exports" / filename
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
