"""HTTP API tests with fakes (no network, data dirs redirected to tmp_path)."""
from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, pipeline, server
from backend.video_io import write_mp4
from tests.test_pipeline import install


@pytest.fixture
def env(monkeypatch, tmp_path):
    return install(monkeypatch, tmp_path)


@pytest.fixture
def client(env):
    return TestClient(server.app)


def _wait(client, job_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] in ("mock", "reactor") and body["version"] == "1.0"
    assert isinstance(body["reactor_configured"], bool)


def test_index_serves_something(client):
    r = client.get("/")
    assert r.status_code == 200 and "html" in r.headers["content-type"]


def test_scenarios_has_cache_flag(client):
    r = client.get("/api/scenarios")
    assert r.status_code == 200
    items = {s["id"]: s for s in r.json()}
    assert items["lunar_golf"]["has_cache"] is False
    pipeline.run_compare("lunar_golf")
    items = {s["id"]: s for s in client.get("/api/scenarios").json()}
    assert items["lunar_golf"]["has_cache"] is True


def test_real_scenarios_module_if_ready(monkeypatch):
    """Against the real backend/scenarios.py (skipped while it is still being written)."""
    try:
        import backend.scenarios  # noqa: F401
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"scenarios.py not importable yet: {exc}")
    r = TestClient(server.app).get("/api/scenarios")
    assert r.status_code == 200
    ids = {s["id"] for s in r.json()}
    assert {"lunar_golf", "ice_bank", "mystery_dome"} <= ids
    assert all("has_cache" in s for s in r.json())


def test_unknown_scenario_404(client):
    assert client.get("/api/scenario/lunar_golf/latest").status_code == 404
    assert client.post("/api/run-compare", json={"scenario_id": "nope"}).status_code == 404
    assert client.get("/api/jobs/job-nope").status_code == 404


def test_compare_job_flow_and_export(client):
    r = client.post("/api/run-compare", json={"scenario_id": "lunar_golf", "seed": 1000, "reuse_cards": True})
    assert r.status_code == 200 and set(r.json()) == {"job_id"}
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done", job
    assert all(s["status"] == "done" for s in job["steps"]), job["steps"]
    bundle = job["result"]
    assert bundle["kind"] == "compare" and bundle["pair_exportable"]

    latest = client.get("/api/scenario/lunar_golf/latest").json()
    assert latest["bundle_id"] == bundle["bundle_id"]

    cards = client.get("/api/cards").json()
    assert {c["source_key"] for c in cards} == {"A", "B"}

    exp = client.get(f"/api/export-pair/{bundle['pair_id']}")
    assert exp.status_code == 200
    assert "attachment" in exp.headers["content-disposition"]
    assert f"pan3_pair_{bundle['pair_id']}.json" in exp.headers["content-disposition"]
    assert exp.json()["pair_id"] == bundle["pair_id"]


def test_export_pair_404(client):
    assert client.get("/api/export-pair/does-not-exist").status_code == 404


def test_probe_job(client):
    r = client.post("/api/run-probe", json={"scenario_id": "lunar_golf", "source": "B", "seed": 1000})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done"
    assert job["result"]["card"]["source_key"] == "B" and job["result"]["audit"]["status"] == "VERIFIED"


def test_mystery_job(client):
    r = client.post("/api/run-mystery-chain", json={"seed": 1000})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done", job
    assert job["result"]["kind"] == "mystery" and job["result"]["chain"]["starting_frame_uploaded"] is True


def test_job_error_is_captured(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(pipeline, "run_compare", boom)
    r = client.post("/api/run-compare", json={"scenario_id": "lunar_golf"})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "error" and "kaboom" in job["error"]


def test_benchmark_routes(client):
    assert client.get("/api/benchmark").status_code == 404
    r = client.post("/api/benchmark/run", json={})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done", job
    summary = client.get("/api/benchmark").json()
    assert summary["arms"]["transplanted"]["n"] == job["result"]["arms"]["transplanted"]["n"]


def test_mp4_range_request_206(client):
    run = config.run_dir("range-test-run")
    write_mp4([np.full((64, 96, 3), 20 * i, np.uint8) for i in range(10)], run / "output.mp4")
    size = (run / "output.mp4").stat().st_size
    full = client.get("/runs/range-test-run/output.mp4")
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4"
    assert full.headers.get("accept-ranges") == "bytes"
    r = client.get("/runs/range-test-run/output.mp4", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes 0-99/{size}"
    assert len(r.content) == 100
    assert client.get("/runs/range-test-run/missing.mp4").status_code == 404
    assert client.get("/runs/..%2F..%2Fsecret/x.mp4").status_code == 404
