"""Probe card gating, Verified Reference Cards, PAN-3 rejected samples, real-photo targets, live-audit API.

Every test uses the mock client explicitly (or a fake): no test can reach the live Reactor API.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend import config, pipeline
from backend.pan2_client import MockPAN2Client
from backend.scenarios import get_scenario
from backend.schemas import PhysicsCard, RolloutAudit


@pytest.fixture
def dirs(monkeypatch, tmp_path):
    for name in ("RUNS_DIR", "CARDS_DIR", "BUNDLES_DIR", "PAIRS_DIR", "START_IMAGES_DIR"):
        d = tmp_path / name.lower()
        d.mkdir()
        monkeypatch.setattr(config, name, d)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "get_client", lambda: MockPAN2Client())
    return tmp_path


def _audit(status, g=None, run_id="r1", backend="mock"):
    return RolloutAudit(run_id=run_id, backend=backend, clip_url=f"/runs/{run_id}/output.mp4", prompt="p",
                        law_type="gravity", primary_param="g_mps2", status=status,
                        measured_params={"g_mps2": g} if g is not None else {}, expected_params={"g_mps2": 1.62},
                        physics_error_pct=abs(g - 1.62) / 1.62 * 100 if g is not None else None,
                        violation_reason="Measured g ..." if status == "VIOLATION" else "")


# ----------------------------------------------------------------- gating
def test_gate_accepts_verified_and_rejects_violation_with_signed_error():
    moon = get_scenario("lunar_golf").sources[1]
    assert pipeline.gate_probe(moon, _audit("VERIFIED", 1.60)) == "accepted"
    low = pipeline.gate_probe(moon, _audit("VIOLATION", 1.21))
    high = pipeline.gate_probe(moon, _audit("VIOLATION", 4.87))
    assert low.startswith("rejected") and "-25%" in low
    assert high.startswith("rejected") and "+201%" in high
    assert pipeline.gate_probe(moon, _audit("INCONCLUSIVE")) is None


def test_unknown_world_probe_is_never_gated():
    dome = get_scenario("mystery_dome").sources[1]          # no known law: whatever is measured IS the card
    assert pipeline.gate_probe(dome, _audit("VIOLATION", 3.71)) is None


def test_rejected_probe_is_not_saved_as_a_card_and_writes_a_pan3_sample(dirs, monkeypatch):
    def fake_extract(video, source, card_id, scenario_id, **kw):
        card = PhysicsCard(id=card_id, name="Gravity Card", source_world="moon", law_type="gravity",
                           params={"g_mps2": 4.87}, confidence_r2=0.99, px_per_meter=208.0)
        a = _audit("VIOLATION", 4.87, run_id=video.run_id)
        return card, a
    monkeypatch.setattr(pipeline, "_tracker", lambda: SimpleNamespace(extract_card=fake_extract))
    card, audit = pipeline.run_source_probe("lunar_golf", "B", 1000, client=MockPAN2Client())
    assert card is None
    assert audit.card_gate.startswith("rejected")
    assert not (config.CARDS_DIR / "latest_lunar_golf_B.json").exists()     # never becomes a reusable card
    sample = json.loads(pipeline._rejected_path(audit.run_id).read_text(encoding="utf-8"))
    assert sample["type"] == "pan3_rejected_sample"
    assert sample["law"] == {"param": "g_mps2", "expected": 1.62, "measured": 4.87,
                             "error_pct": pytest.approx(200.6, abs=0.1)}
    assert audit.rejected_sample_url == f"/api/export-rejected/{audit.run_id}"
    saved = json.loads((config.RUNS_DIR / audit.run_id / "audit.json").read_text(encoding="utf-8"))
    assert saved["card_gate"].startswith("rejected")


def test_mock_probe_that_verifies_is_accepted_and_saved(dirs):
    card, audit = pipeline.run_source_probe("lunar_golf", "B", 1000, client=MockPAN2Client())
    assert audit.status == "VERIFIED" and audit.card_gate == "accepted"
    assert card is not None and (config.CARDS_DIR / "latest_lunar_golf_B.json").exists()


# ----------------------------------------------------------------- reference cards
def test_reference_cards_carry_the_known_law():
    b = pipeline.reference_card("lunar_golf", "B")
    assert b.params == {"g_mps2": 1.62} and b.calibration_method.startswith("reference")
    a = pipeline.reference_card("lunar_golf", "A")
    assert a.params["g_mps2"] == 9.81 and a.params["launch_speed_mps"] > 0
    with pytest.raises(ValueError):
        pipeline.reference_card("mystery_dome", "B")


def test_compare_grounded_on_reference_cards_runs_no_probes(dirs):
    bundle = pipeline.run_compare("lunar_golf", seed=1000, reference_cards=("A", "B"))
    assert bundle.reference_keys == ["A", "B"]
    assert bundle.probe_a is None and bundle.probe_b is None
    assert bundle.composed.expected_params["g_mps2"] == 1.62
    assert bundle.transplanted is not None and bundle.vanilla is not None
    assert bundle.vanilla.seed == bundle.transplanted.seed == 1000
    labels = [json.loads(p.read_text(encoding="utf-8"))["label"] for p in config.RUNS_DIR.glob("*/request.json")]
    assert not any("probe" in lab for lab in labels)        # only the two target rollouts were rendered


# ----------------------------------------------------------------- real-photo targets
def _photo(dirs, name, ppm=200.0):
    img = config.START_IMAGES_DIR / name
    cv2.imwrite(str(img), np.zeros((704, 1248, 3), np.uint8))
    img.with_suffix(".json").write_text(json.dumps({"px_per_meter": ppm, "px_per_meter_how": "test",
                                                    "ball_diameter_m": 0.25}), encoding="utf-8")
    return img


def test_live_golf_target_is_natural_text_only_with_shared_scene(dirs):
    sc = get_scenario("lunar_golf")
    live, start = pipeline.effective_target(sc, "reactor")
    assert start is None                                   # nothing painted in: PAN 2 draws its own frame 0
    v = live.target.vanilla_prompt
    assert "white golf ball" in v and "orange" not in v and v.endswith("toward the flag on the Moon.")
    composed = pipeline._composer().compose(live, pipeline.reference_card("lunar_golf", "A"),
                                            pipeline.reference_card("lunar_golf", "B"))
    shared = v[:v.index(" The golfer hits")]
    assert composed.prompt.startswith(shared)              # both arms: identical scene text, word for word
    assert "rises slowly for" in composed.prompt and "hangs gently" in composed.prompt
    assert "white golf ball" in composed.prompt and "orange" not in composed.prompt
    assert live.target.calibration.method == "flagstick"
    mock, mock_start = pipeline.effective_target(sc, "mock")             # the mock keeps its synthetic scene
    assert mock.target.vanilla_prompt == sc.target.vanilla_prompt


def test_photo_without_scale_sidecar_falls_back_to_ball_size(dirs):
    img = config.START_IMAGES_DIR / "moon_drop_start.png"
    cv2.imwrite(str(img), np.zeros((704, 1248, 3), np.uint8))
    src, start = pipeline.effective_source(get_scenario("lunar_golf").sources[1], "reactor")
    assert start == str(img) and src.calibration.method == "ball_size"
    img.with_suffix(".json").write_text(json.dumps({"px_per_meter": 200.0}), encoding="utf-8")
    src, _ = pipeline.effective_source(get_scenario("lunar_golf").sources[1], "reactor")
    assert src.calibration.method == "fixed" and src.calibration.px_per_meter_hint == 200.0


# ----------------------------------------------------------------- API
def test_live_audit_and_rejected_export_endpoints(dirs):
    from fastapi.testclient import TestClient
    from backend.server import app

    for run_id, backend, g, status in (("live-1", "reactor", 4.87, "VIOLATION"), ("mock-1", "mock", 1.62, "VERIFIED")):
        rd = config.RUNS_DIR / run_id
        rd.mkdir()
        (rd / "audit.json").write_text(_audit(status, g, run_id=run_id, backend=backend).model_dump_json(),
                                       encoding="utf-8")
        (rd / "request.json").write_text(json.dumps({"backend": backend, "label": run_id}), encoding="utf-8")
    c = TestClient(app)
    runs = c.get("/api/live-audit").json()["runs"]
    assert [r["run_id"] for r in runs] == ["live-1"]                 # live clips only
    assert runs[0]["rejected_sample_url"] == "/api/export-rejected/live-1"
    r = c.get("/api/export-rejected/live-1")
    assert r.status_code == 200 and r.json()["type"] == "pan3_rejected_sample"
    assert c.get("/api/export-rejected/mock-1").status_code == 404   # VERIFIED: nothing to reject
    assert c.get("/api/export-rejected/..%2Fx").status_code == 404
    ref = c.get("/api/reference-card/lunar_golf/B").json()
    assert ref["params"] == {"g_mps2": 1.62}
    assert c.get("/api/reference-card/mystery_dome/B").status_code == 404


# ----------------------------------------------------------------- live chain + credit cap
class _LiveLikeMock(MockPAN2Client):
    """The mock renderer, reporting itself as the live backend so run_compare takes the live (chained) path."""
    name = "reactor"

    def __init__(self):
        super().__init__()
        self.calls = []

    def generate(self, prompt, seconds=5, seed=1000, starting_image=None, label=""):
        self.calls.append({"label": label, "seed": seed, "starting_image": starting_image, "prompt": prompt})
        return super().generate(prompt, seconds, seed, starting_image=starting_image, label=label)


def test_live_text_target_renders_grounded_first_then_vanilla_from_its_frame0(dirs, monkeypatch):
    client = _LiveLikeMock()
    monkeypatch.setattr(config, "get_client", lambda: client)
    bundle = pipeline.run_compare("lunar_golf", seed=1000, reference_cards=("A", "B"))
    assert [c["label"] for c in client.calls] == ["lunar_golf-transplanted", "lunar_golf-vanilla"]
    first, second = client.calls
    assert first["starting_image"] is None and first["seed"] == second["seed"] == 1000
    assert second["starting_image"].endswith("frame0.png")
    assert second["starting_image"].startswith(str(config.RUNS_DIR))
    assert "white golf ball" in second["prompt"] and second["prompt"] != first["prompt"]
    assert bundle.vanilla.starting_image_url


def test_vanilla_is_not_rendered_when_the_grounded_clip_fails(dirs, monkeypatch):
    client = _LiveLikeMock()
    monkeypatch.setattr(config, "get_client", lambda: client)
    real_audit = pipeline._audit

    def failing(video, composed, target, cal, label, errors):
        a = real_audit(video, composed, target, cal, label, errors)
        a.status, a.violation_reason = "VIOLATION", "Measured g = 9.6 vs expected 1.62"
        return a
    monkeypatch.setattr(pipeline, "_audit", failing)
    bundle = pipeline.run_compare("lunar_golf", seed=1000, reference_cards=("A", "B"))
    assert [c["label"] for c in client.calls] == ["lunar_golf-transplanted"]     # one credit, not two
    assert bundle.vanilla is None and "credit saved" in bundle.pair_note


def test_live_budget_ledger_caps_paid_calls(dirs, monkeypatch):
    from backend import pan2_client
    monkeypatch.setattr(config, "DATA_DIR", dirs)
    assert pan2_client.live_budget() is None
    pan2_client.spend_live_budget("no ledger = no cap")
    pan2_client.live_budget_path().write_text(json.dumps({"remaining": 2}), encoding="utf-8")
    pan2_client.spend_live_budget("one")
    pan2_client.spend_live_budget("two")
    assert pan2_client.live_budget() == 0
    with pytest.raises(pan2_client.PAN2Error, match="used up"):
        pan2_client.spend_live_budget("three")
    log = json.loads(pan2_client.live_budget_path().read_text(encoding="utf-8"))["log"]
    assert [e["label"] for e in log] == ["one", "two"]


def test_reactor_client_refuses_before_any_network_call_when_budget_is_spent(dirs, monkeypatch):
    from backend import pan2_client
    monkeypatch.setattr(config, "DATA_DIR", dirs)
    pan2_client.live_budget_path().write_text(json.dumps({"remaining": 0}), encoding="utf-8")
    c = pan2_client.ReactorPAN2Client(api_key="test-not-a-real-key")
    monkeypatch.setattr(c, "_send", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    with pytest.raises(pan2_client.PAN2Error, match="used up"):
        c.generate("anything", label="x")


def test_injected_transport_never_draws_on_the_real_ledger(dirs, monkeypatch):
    """Regression: the reactor-client tests (fake transport) used to spend the real 2-generation ledger."""
    import httpx
    from backend import pan2_client
    monkeypatch.setattr(config, "DATA_DIR", dirs)
    pan2_client.live_budget_path().write_text(json.dumps({"remaining": 0}), encoding="utf-8")
    c = pan2_client.ReactorPAN2Client(api_key="test-not-a-real-key",
                                      transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(pan2_client.PAN2Error) as e:
        c.generate("anything", label="x")
    assert "budget" not in str(e.value)                  # it reached the (fake) network: not metered
