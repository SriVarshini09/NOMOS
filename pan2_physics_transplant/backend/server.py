"""FastAPI app for the Physics Transplant Console (routes per CONTRACT.md "HTTP API").

Run:  python -m uvicorn backend.server:app --port 8000     (or: python -m backend.server)
"""
from __future__ import annotations

import json
import logging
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
            req.scenario_id, seed=req.seed, reuse_cards=req.reuse_cards, progress=p))
    return {"job_id": job.job_id}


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


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
