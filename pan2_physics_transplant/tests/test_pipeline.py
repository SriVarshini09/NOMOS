"""Fakes for orchestration tests (no network, no real tracker/composer needed).

`install(monkeypatch, tmp_path)` redirects every config data dir to tmp_path and swaps
pipeline's lazy deps (scenarios / tracker / composer) and config.get_client for fakes.
"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend import config, pipeline
from backend.schemas import (
    CalibrationSpec, ComposedScript, PhysicsCard, RolloutAudit, Scenario, SourceSpec, TargetSpec, VideoResult,
)
from backend.video_io import save_png, write_mp4


def _src(key, label, world, scene, prompt, law, card_name, primary, calib):
    return SourceSpec(key=key, label=label, world=world, scene=scene, prompt=prompt, law_type=law,
                      card_name=card_name, calibration=calib, primary_param=primary)


GOLF_A = _src("A", "Earth Golf", "earth", "golf_earth", "A golfer swings on an Earth course.", "strike_bounce",
              "Strike & Bounce Card", "g_mps2", CalibrationSpec(method="flagstick", ref_m=2.0))

SCENARIOS = {
    "lunar_golf": Scenario(
        id="lunar_golf", title="Lunar Golf", kind="compare", tagline="t", description="d",
        sources=[GOLF_A, _src("B", "Moon Drop", "moon", "moon_drop", "An astronaut drops a ball on the moon.",
                              "gravity", "Gravity Card", "g_mps2",
                              CalibrationSpec(method="drop_height", ref_m=1.5))],
        target=TargetSpec(world="moon", scene="golf_moon", title="Golf on the Moon",
                          vanilla_prompt="VANILLA golf on the moon", law_type="strike_bounce",
                          primary_param="g_mps2", calibration=CalibrationSpec(method="flagstick", ref_m=2.0),
                          composer_kind="lunar_golf"),
        starting_image="lunar_golf.png", benchmark_seeds=[1000, 1001]),
    "mystery_dome": Scenario(
        id="mystery_dome", title="Mystery Dome", kind="mystery", tagline="t", description="d",
        sources=[GOLF_A, _src("B", "Dome Drop", "dome", "dome_drop", "Inside a dome a ball is dropped.",
                              "gravity", "Gravity Card", "g_mps2",
                              CalibrationSpec(method="drop_height", ref_m=1.5))],
        target=TargetSpec(world="dome", scene="dome_shot", title="Shot in the Dome",
                          vanilla_prompt="VANILLA shot inside the dome", law_type="strike_bounce",
                          primary_param="g_mps2", calibration=CalibrationSpec(method="fixed", px_per_meter_hint=1.0),
                          composer_kind="dome_shot"),
        unknown_physics=True, benchmark_seeds=[1000]),
}


class FakeClient:
    name = "mock"

    def __init__(self):
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def generate(self, prompt, seconds=5, seed=1000, starting_image=None, label=""):
        with self._lock:
            self.calls.append(dict(prompt=prompt, seed=seed, starting_image=starting_image, label=label))
        run_id = config.new_run_id(label, seed)
        d = config.run_dir(run_id)
        frames = [np.full((64, 96, 3), 40 + 10 * i, np.uint8) for i in range(6)]
        write_mp4(frames, d / "output.mp4", fps=24)
        save_png(frames[-1], d / "last_frame.png")
        (d / "result.json").write_text("{}", encoding="utf-8")
        return VideoResult(run_id=run_id, run_dir=str(d), video_path=str(d / "output.mp4"),
                           last_frame_path=str(d / "last_frame.png"), result_json_path=str(d / "result.json"),
                           prompt=prompt, seed=seed, seconds=seconds, starting_image=starting_image,
                           backend="mock", label=label)


class FakeTracker:
    """extract_card: returns a card unless `fail_keys` contains the source key.
    audit_rollout: VERIFIED if prompt contains 'TRANSPLANT', else `vanilla_status`."""

    def __init__(self):
        self.fail_keys: set[str] = set()
        self.vanilla_status = "VIOLATION"
        self.audit_calls: list[dict] = []

    def _audit(self, video, status, law, primary, expected, measured, ppm=100.0, label=""):
        err = abs(measured - expected) / expected * 100 if expected else None
        return RolloutAudit(run_id=video.run_id, label=label, backend=video.backend, seed=video.seed,
                            clip_url=config.run_url(video.run_id, "output.mp4"),
                            last_frame_url=config.run_url(video.run_id, "last_frame.png"),
                            prompt=video.prompt, law_type=law, primary_param=primary,
                            measured_params={primary: measured}, expected_params={primary: expected},
                            physics_error_pct=err, status=status,
                            first_violation_s=1.25 if status == "VIOLATION" else None,
                            px_per_meter=ppm)

    def extract_card(self, video, source, card_id, scenario_id):
        g = {"earth": 9.81, "moon": 1.62, "dome": 3.71}.get(source.world, 1.0)
        ppm = 250.0 if source.world == "dome" else 100.0
        if source.key in self.fail_keys:
            return None, self._audit(video, "INCONCLUSIVE", source.law_type, source.primary_param, g, g, ppm)
        card = PhysicsCard(id=card_id, name=source.card_name, source_world=source.world,
                           law_type=source.law_type, params={"g_mps2": g}, confidence_r2=0.99,
                           px_per_meter=ppm, scenario_id=scenario_id, source_key=source.key,
                           source_run_id=video.run_id, calibration_method=source.calibration.method)
        return card, self._audit(video, "VERIFIED", source.law_type, source.primary_param, g, g, ppm)

    def audit_rollout(self, video, expected_params, law_type, primary_param, calibration, label="",
                      analysis_window_s=None, tolerance_pct=15.0):
        self.audit_calls.append(dict(prompt=video.prompt, calibration=calibration, label=label,
                                     starting_image=video.starting_image))
        exp = expected_params[primary_param]
        if "TRANSPLANT" in video.prompt:
            return self._audit(video, "VERIFIED", law_type, primary_param, exp, exp * 1.02, label=label)
        status = self.vanilla_status
        measured = exp if status == "VERIFIED" else 9.81
        return self._audit(video, status, law_type, primary_param, exp, measured, label=label)


def fake_compose(scenario, card_a, card_b):
    g = card_b.params["g_mps2"]
    return ComposedScript(scenario_id=scenario.id, target_world=scenario.target.world,
                          prompt=f"TRANSPLANT {scenario.target.title} gravity of {g:.2f} m/s²",
                          card_ids=[card_a.id, card_b.id], law_type=scenario.target.law_type,
                          primary_param="g_mps2", params={"g_mps2": g}, expected_params={"g_mps2": g},
                          timeline={"launch_s": 0.8})


def install(monkeypatch, tmp_path: Path):
    data = tmp_path / "data"
    dirs = dict(DATA_DIR=data, RUNS_DIR=data / "runs", CARDS_DIR=data / "cards", BUNDLES_DIR=data / "bundles",
                PAIRS_DIR=data / "pairs", START_IMAGES_DIR=data / "start_images")
    for name, p in dirs.items():
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, p)
    monkeypatch.setattr(config, "BENCHMARK_SUMMARY", data / "benchmark_summary.json")

    client, tracker = FakeClient(), FakeTracker()
    scen_mod = SimpleNamespace(SCENARIOS=SCENARIOS, get_scenario=lambda sid: SCENARIOS[sid],
                               list_scenarios=lambda: list(SCENARIOS.values()))
    monkeypatch.setattr(config, "get_client", lambda: client)
    monkeypatch.setattr(config, "backend_name", lambda: "mock")
    monkeypatch.setattr(pipeline, "_scenarios", lambda: scen_mod)
    monkeypatch.setattr(pipeline, "_tracker", lambda: tracker)
    monkeypatch.setattr(pipeline, "_composer", lambda: SimpleNamespace(compose=fake_compose))
    return SimpleNamespace(client=client, tracker=tracker, data=data)


# =================================================================== tests
import json  # noqa: E402

import pytest  # noqa: E402

from backend import benchmark  # noqa: E402


@pytest.fixture
def env(monkeypatch, tmp_path):
    return install(monkeypatch, tmp_path)


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def test_probe_saves_card_latest_and_audit(env):
    card, audit = pipeline.run_source_probe("lunar_golf", "B", 1000)
    assert card is not None and audit.status == "VERIFIED"
    cards = config.CARDS_DIR
    assert (cards / f"{card.id}.json").is_file()
    assert _read(cards / "latest_lunar_golf_B.json")["id"] == card.id
    assert (config.RUNS_DIR / audit.run_id / "audit.json").is_file()
    assert env.client.calls[0]["starting_image"] is None


def test_get_or_probe_reuses_cache(env):
    first, _ = pipeline.get_or_probe_card("lunar_golf", "A", 1000)
    n = len(env.client.calls)
    again, audit = pipeline.get_or_probe_card("lunar_golf", "A", 1000, reuse=True)
    assert again.id == first.id and audit is None and len(env.client.calls) == n
    fresh, audit = pipeline.get_or_probe_card("lunar_golf", "A", 1000, reuse=False)
    assert fresh.id != first.id and audit is not None


def test_mystery_strike_card_reuses_lunar_golf_A(env):
    golf, _ = pipeline.get_or_probe_card("lunar_golf", "A", 1000)
    n = len(env.client.calls)
    card, audit = pipeline.get_or_probe_card("mystery_dome", "A", 1000)
    assert card.id == golf.id and audit is None and len(env.client.calls) == n


def test_compare_bundle_saved_and_pair_exported(env):
    events = []
    b = pipeline.run_compare("lunar_golf", seed=1234, progress=lambda s, st, d="": events.append((s, st)))
    assert b.vanilla.status == "VIOLATION" and b.transplanted.status == "VERIFIED"
    assert b.pair_exportable and b.pair_id
    assert b.probe_a is not None and b.probe_b is not None
    latest = _read(config.BUNDLES_DIR / "lunar_golf" / "latest.json")
    assert latest["bundle_id"] == b.bundle_id
    assert (config.BUNDLES_DIR / "lunar_golf" / f"{b.bundle_id}.json").is_file()
    assert pipeline.latest_bundle("lunar_golf")["bundle_id"] == b.bundle_id
    pair = _read(config.PAIRS_DIR / f"{b.pair_id}.json")
    assert pair["rejected_clip"] == b.vanilla.clip_url and pair["verified_clip"] == b.transplanted.clip_url
    assert pair["violation_timestamp_s"] == 1.25 and pair["seed"] == 1234
    mve = pair["measured_vs_expected"]
    assert mve["primary_param"] == "g_mps2" and mve["expected"] == pytest.approx(1.62)
    assert mve["vanilla_measured"] == pytest.approx(9.81)
    # same seed for both arms, audits written
    gen = [c for c in env.client.calls if "probe" not in c["label"]]
    assert {c["seed"] for c in gen} == {1234} and len(gen) == 2
    for a in (b.vanilla, b.transplanted):
        assert (config.RUNS_DIR / a.run_id / "audit.json").is_file()
    assert ("Export pair", "done") in events and ("Compose law", "done") in events


def test_compare_uses_start_image_when_present(env):
    from backend.video_io import save_png
    save_png(np.zeros((8, 8, 3), np.uint8), config.START_IMAGES_DIR / "lunar_golf.png")
    pipeline.run_compare("lunar_golf")
    gen = [c for c in env.client.calls if "probe" not in c["label"]]
    assert all(c["starting_image"] and c["starting_image"].endswith("lunar_golf.png") for c in gen)


def test_compare_no_start_image_means_none(env):
    pipeline.run_compare("lunar_golf")
    gen = [c for c in env.client.calls if "probe" not in c["label"]]
    assert [c["starting_image"] for c in gen] == [None, None]


def test_both_verified_not_exported(env):
    env.tracker.vanilla_status = "VERIFIED"
    b = pipeline.run_compare("lunar_golf")
    assert not b.pair_exportable and b.pair_id is None
    assert "Both clips VERIFIED" in b.pair_note
    assert not list(config.PAIRS_DIR.glob("*.json"))


def test_pair_verdict_rules():
    mk = lambda s: RolloutAudit(run_id="r", clip_url="/c", prompt="p", law_type="gravity",  # noqa: E731
                                primary_param="g_mps2", status=s)
    assert pipeline.pair_verdict(mk("VIOLATION"), mk("VERIFIED"))[0]
    ok, note = pipeline.pair_verdict(mk("VIOLATION"), mk("INCONCLUSIVE"))
    assert not ok and "Transplanted clip INCONCLUSIVE" in note
    assert not pipeline.pair_verdict(mk("INCONCLUSIVE"), mk("VERIFIED"))[0]
    assert not pipeline.pair_verdict(None, mk("VERIFIED"))[0]


def test_missing_card_returns_bundle_with_note(env):
    env.tracker.fail_keys = {"B"}
    b = pipeline.run_compare("lunar_golf", reuse_cards=False)
    assert b.card_a is not None and b.card_b is None
    assert b.vanilla is None and b.composed is None and not b.pair_exportable
    assert "Probe B" in b.pair_note and "INCONCLUSIVE" in b.pair_note
    assert pipeline.latest_bundle("lunar_golf")["bundle_id"] == b.bundle_id


def test_mystery_chain_uses_probe_last_frame_and_fixed_ppm(env):
    b = pipeline.run_mystery_chain(seed=1000)
    assert b.ambiguity["status"] == "AMBIGUOUS — PROBE REQUIRED"
    assert b.probe_card is not None and b.probe_card.px_per_meter == 250.0
    probe_run = b.probe_card.source_run_id
    expected_frame = str(config.RUNS_DIR / probe_run / "last_frame.png")
    gen = [c for c in env.client.calls if c["label"].startswith("mystery_dome-") and "probe" not in c["label"]]
    assert len(gen) == 2
    assert all(c["starting_image"] == expected_frame for c in gen)
    assert {c["seed"] for c in gen} == {1000}
    cals = [c["calibration"] for c in env.tracker.audit_calls]
    assert all(c.method == "fixed" and c.px_per_meter_hint == 250.0 for c in cals)
    assert b.chain == {"source_run_id": probe_run, "last_frame_url": f"/runs/{probe_run}/last_frame.png",
                       "starting_frame_uploaded": True}
    assert b.composed.expected_params["g_mps2"] == pytest.approx(3.71)
    assert b.pair_exportable and b.vanilla.status == "VIOLATION" and b.transplanted.status == "VERIFIED"
    assert _read(config.BUNDLES_DIR / "mystery_dome" / "latest.json")["kind"] == "mystery"


def test_mystery_probe_is_fresh_by_default(env):
    pipeline.run_mystery_chain()
    first = _read(config.CARDS_DIR / "latest_mystery_dome_B.json")["id"]
    b = pipeline.run_mystery_chain()
    assert b.probe_card.id != first
    b2 = pipeline.run_mystery_chain(reuse_cards=True)
    assert b2.probe_card.id == b.probe_card.id and b2.probe is not None  # audit reloaded from run dir


def test_mystery_inconclusive_probe_does_not_crash(env):
    env.tracker.fail_keys = {"B"}
    b = pipeline.run_mystery_chain()
    assert b.probe_card is None and b.probe is not None and b.transplanted is None
    assert "refusing to compose" in b.pair_note


def test_generation_failure_is_captured(env, monkeypatch):
    orig = env.client.generate

    def flaky(prompt, *a, **k):
        if prompt.startswith("VANILLA"):
            raise RuntimeError("boom")
        return orig(prompt, *a, **k)

    monkeypatch.setattr(env.client, "generate", flaky)
    b = pipeline.run_compare("lunar_golf")
    assert b.vanilla is None and b.transplanted is not None and not b.pair_exportable
    assert "boom" in b.pair_note


def test_benchmark_summary(env):
    s = benchmark.run_benchmark()
    assert s.backend == "mock" and s.note.startswith("SYNTHETIC")
    # lunar 2 seeds + mystery 1 seed = 3 matched pairs
    assert s.arms["vanilla"].n == 3 and s.arms["transplanted"].n == 3
    assert s.arms["transplanted"].pct_verified == 100.0 and s.arms["vanilla"].pct_violation == 100.0
    assert s.arms["transplanted"].mean_error_pct == pytest.approx(2.0)
    assert _read(config.BENCHMARK_SUMMARY)["arms"]["vanilla"]["n"] == 3
    assert "transplanted" in benchmark.format_table(s)
