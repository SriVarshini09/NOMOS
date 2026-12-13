"""Tracker tests on synthetic H.264 clips (tests/synth.py). No network, no mock PAN 2 dependency."""
from __future__ import annotations

import math

import numpy as np
import pytest

from backend import tracker
from backend.scene_constants import EARTH_G, MOON_G
from backend.schemas import CalibrationSpec, SourceSpec
from tests.synth import SideClip, TopClip, make_side, make_top

FLAG = CalibrationSpec(method="flagstick", ref_m=2.0, view="side")
DROP = CalibrationSpec(method="drop_height", ref_m=1.5, view="side")
ICE = CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top")


def _drop_clip(g: float, e: float, **kw) -> SideClip:
    base = dict(g=g, e=e, ppm=250.0, ground_y=620, r=14, x0_px=560, launch_t=0.5, speed=0.0,
                drop_height_m=1.5, roll_decel=0.0, flag_x=None)
    base.update(kw)
    return SideClip(**base)


def _pct(a: float, b: float) -> float:
    return abs(a - b) / abs(b) * 100.0


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tracker_clips")
    c = {}
    c["golf_earth"] = make_side(tmp, "golf_earth", SideClip())
    c["earth_drop"] = make_side(tmp, "earth_drop", _drop_clip(EARTH_G, 0.55, x0_px=420, r=12))
    c["moon_drop"] = make_side(tmp, "moon_drop", _drop_clip(MOON_G, 0.35))
    # transplanted lunar golf: range-limited swing (~4.5 m) at lunar g
    c["golf_moon_ok"] = make_side(tmp, "golf_moon_ok", SideClip(g=MOON_G, e=0.35, speed=2.8, roll_decel=0.41))
    c["ice"] = make_top(tmp, "ice", TopClip())
    c["rail"] = make_top(tmp, "rail", TopClip(start=(300.0, 600.0), speed=2.6, aim_deg=55.0))
    c["blank"] = make_side(tmp, "blank", SideClip(show_ball=False))
    c["golf_noisy"] = make_side(tmp, "golf_noisy", SideClip(noise_sigma=4.0, hide_frames=(24, 31), seed=7))
    c["moon_noisy"] = make_side(tmp, "moon_noisy", _drop_clip(MOON_G, 0.35, noise_sigma=4.0, hide_frames=(22, 35),
                                                              seed=3))
    return c


# ------------------------------------------------------------------ tracking / codec
def test_h264_tracking_accuracy(clips):
    for name in ("golf_earth", "moon_drop", "rail"):
        video, truth = clips[name]
        tr = tracker.track_ball(video.video_path)
        assert tr.n_frames == 121 and tr.fps == pytest.approx(24.0)
        assert tr.detection_ratio() == 1.0, name
        err = [math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(tr.points, truth)]
        assert np.mean(err) < 0.5 and np.max(err) < 1.5, (name, np.mean(err), np.max(err))


def test_noisy_tracking_drops_hidden_frames_only(clips):
    video, truth = clips["golf_noisy"]
    tr = tracker.track_ball(video.video_path)
    missing = [i for i, p in enumerate(tr.points) if p is None]
    assert missing == [24, 31]


# ------------------------------------------------------------------ calibration
def test_flagstick_calibration(clips):
    video, _ = clips["golf_earth"]
    tr = tracker.track_ball(video.video_path)
    ppm, how = tracker.calibrate(video.video_path, tr, FLAG)
    assert how == "flagstick"
    assert _pct(ppm, 100.0) < 3.0


def test_drop_height_calibration(clips):
    video, _ = clips["moon_drop"]
    tr = tracker.track_ball(video.video_path)
    ppm, how = tracker.calibrate(video.video_path, tr, DROP)
    assert how == "drop_height"
    assert _pct(ppm, 250.0) < 3.0


def test_calibration_failures(clips):
    video, _ = clips["moon_drop"]  # no flagstick in a drop scene
    tr = tracker.track_ball(video.video_path)
    assert tracker.calibrate(video.video_path, tr, FLAG) == (None, "flagstick not found")
    fb = CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=123.0, allow_hint_fallback=True)
    ppm, how = tracker.calibrate(video.video_path, tr, fb)
    assert ppm == 123.0 and how.startswith("fixed")
    ppm, how = tracker.calibrate(video.video_path, tr, CalibrationSpec(method="fixed"))
    assert ppm is None


# ------------------------------------------------------------------ gravity
def test_earth_drop_gravity(clips):
    video, _ = clips["earth_drop"]
    a = tracker.audit_rollout(video, {"g_mps2": EARTH_G}, "gravity", "g_mps2", DROP)
    print("earth drop", a.measured_params, a.px_per_meter, a.fit_r2)
    assert a.status == "VERIFIED"
    assert _pct(a.measured_params["g_mps2"], EARTH_G) < 10
    assert _pct(a.measured_params["restitution_e"], 0.55) < 15


def test_moon_drop_card(clips):
    video, _ = clips["moon_drop"]
    src = SourceSpec(key="B", label="Moon Drop", world="moon", scene="moon_drop", prompt="lunar drop",
                     law_type="gravity", card_name="Gravity Card", calibration=DROP,
                     reference_params={"g_mps2": MOON_G}, primary_param="g_mps2")
    card, audit = tracker.extract_card(video, src, "card-test-moon", "lunar_golf")
    print("moon card", card.params, card.px_per_meter, card.notes)
    assert audit.status == "VERIFIED" and card is not None
    assert set(card.params) == {"g_mps2", "restitution_e"}
    assert _pct(card.params["g_mps2"], MOON_G) < 10
    assert _pct(card.params["restitution_e"], 0.35) < 15
    assert card.calibration_method == "drop_height" and _pct(card.px_per_meter, 250) < 3
    assert card.frozen and card.source_run_id == video.run_id and card.confidence_r2 > 0.99
    assert audit.clip_url == f"/runs/{video.run_id}/output.mp4"


# ------------------------------------------------------------------ golf strike card
def test_golf_strike_card(clips):
    video, _ = clips["golf_earth"]
    src = SourceSpec(key="A", label="Earth Golf", world="earth", scene="golf_earth", prompt="golf swing",
                     law_type="strike_bounce", card_name="Strike & Bounce Card", calibration=FLAG,
                     reference_params={"g_mps2": 9.81, "restitution_e": 0.55}, primary_param="g_mps2")
    card, audit = tracker.extract_card(video, src, "card-test-golf", "lunar_golf")
    print("golf card", card.params, card.notes)
    p = card.params
    assert audit.status == "VERIFIED"
    assert _pct(p["launch_speed_mps"], 6.0) < 10
    assert _pct(p["launch_angle_deg"], 35.0) < 10
    assert _pct(p["g_mps2"], EARTH_G) < 10
    assert _pct(p["restitution_e"], 0.55) < 15
    assert _pct(p.get("roll_decel_mps2", 2.5), 2.5) < 25
    assert audit.expected_xy and audit.tracked_xy


# ------------------------------------------------------------------ top view
def test_ice_friction(clips):
    video, _ = clips["ice"]
    a = tracker.audit_rollout(video, {"decel_mps2": 0.45}, "friction", "decel_mps2", ICE)
    print("ice", a.measured_params, a.fit_r2)
    assert a.status == "VERIFIED"
    assert _pct(a.measured_params["decel_mps2"], 0.45) < 10


def test_rail_bounce(clips):
    video, _ = clips["rail"]
    a = tracker.audit_rollout(video, {"restitution_e": 0.82}, "strike_bounce", "restitution_e", ICE)
    print("rail", a.measured_params, a.fit_r2)
    assert a.status == "VERIFIED"
    assert _pct(a.measured_params["restitution_e"], 0.82) < 10


def test_ice_violation_against_carpet(clips):
    video, _ = clips["ice"]
    a = tracker.audit_rollout(video, {"decel_mps2": 2.0}, "friction", "decel_mps2", ICE)
    assert a.status == "VIOLATION" and not a.earth_prior_drift
    assert a.first_violation_frame is not None


# ------------------------------------------------------------------ gate
def test_blank_video_inconclusive(clips):
    video, _ = clips["blank"]
    a = tracker.audit_rollout(video, {"g_mps2": MOON_G}, "gravity", "g_mps2", FLAG)
    assert a.status == "INCONCLUSIVE" and a.fault_source == "TRACKING"
    assert a.physics_error_pct is None and a.measured_params == {}
    src = SourceSpec(key="A", label="x", world="earth", scene="golf_earth", prompt="p", law_type="strike_bounce",
                     card_name="c", calibration=FLAG, reference_params={"g_mps2": 9.81}, primary_param="g_mps2")
    card, audit = tracker.extract_card(video, src, "card-x", "lunar_golf")
    assert card is None and audit.status == "INCONCLUSIVE"


def test_window_without_ball_inconclusive(clips):
    video, _ = clips["golf_earth"]
    # restrict analysis to the pre-launch rest: no flight -> INCONCLUSIVE, never a fabricated number
    a = tracker.audit_rollout(video, {"g_mps2": 9.81}, "gravity", "g_mps2", FLAG, analysis_window_s=(0.0, 0.7))
    assert a.status == "INCONCLUSIVE" and a.physics_error_pct is None and "g_mps2" not in a.measured_params


# ------------------------------------------------------------------ verdicts + fault attribution
def test_vanilla_lunar_golf_violation(clips):
    video, _ = clips["golf_earth"]
    v_low = video.model_copy(update={"caption": "the ball floats in the Moon's low gravity"})
    a = tracker.audit_rollout(v_low, {"g_mps2": MOON_G}, "gravity", "g_mps2", FLAG, label="vanilla")
    print("vanilla", a.violation_reason)
    assert a.status == "VIOLATION"
    assert a.earth_prior_drift is True
    assert a.first_violation_frame is not None and a.first_violation_frame > 19
    assert a.first_violation_s == pytest.approx(a.first_violation_frame / 24, abs=1e-3)
    assert a.fault_source == "PERCEPTUAL_MMDIT"
    assert a.physics_error_pct > 100 and a.expected_xy
    assert "Earth-prior drift" in a.violation_reason

    v_earth = video.model_copy(update={"caption": "ball arcs under normal gravity"})
    a2 = tracker.audit_rollout(v_earth, {"g_mps2": MOON_G}, "gravity", "g_mps2", FLAG)
    assert a2.status == "VIOLATION" and a2.fault_source == "CONCEPTUAL_LLM"

    v_raw = video.model_copy(update={"caption": "golf on the moon", "rewrite_status": "fallback_raw"})
    a3 = tracker.audit_rollout(v_raw, {"g_mps2": MOON_G}, "gravity", "g_mps2", FLAG)
    assert a3.status == "VIOLATION" and "raw prompt" in a3.violation_reason


def test_transplanted_lunar_golf_verified(clips):
    video, _ = clips["golf_moon_ok"]
    a = tracker.audit_rollout(video, {"g_mps2": MOON_G}, "gravity", "g_mps2", FLAG)
    print("lunar ok", a.measured_params, a.physics_error_pct)
    assert a.status == "VERIFIED" and a.fault_source == "NONE"
    assert a.first_violation_frame is None and a.expected_xy


def test_attribute_fault_rules():
    exp = {"g_mps2": 1.62}
    assert tracker.attribute_fault("floats in lunar gravity", "gravity", "g_mps2", exp, {}) == "PERCEPTUAL_MMDIT"
    assert tracker.attribute_fault("normal gravity arc", "gravity", "g_mps2", exp, {}) == "CONCEPTUAL_LLM"
    assert tracker.attribute_fault("", "gravity", "g_mps2", exp, {}) == "CONCEPTUAL_LLM"
    ice = {"decel_mps2": 0.45}
    assert tracker.attribute_fault("the puck slows quickly", "friction", "decel_mps2", ice, {}) == "CONCEPTUAL_LLM"
    assert tracker.attribute_fault("the puck glides on ice", "friction", "decel_mps2", ice, {}) == "PERCEPTUAL_MMDIT"


# ------------------------------------------------------------------ noise robustness
def test_noise_robustness(clips):
    video, _ = clips["golf_noisy"]
    a = tracker.audit_rollout(video, {"g_mps2": EARTH_G}, "strike_bounce", "g_mps2", FLAG)
    m = a.measured_params
    print("noisy golf", m)
    assert a.status == "VERIFIED"
    assert _pct(m["g_mps2"], EARTH_G) < 10
    assert _pct(m["launch_speed_mps"], 6.0) < 10
    assert _pct(m["launch_angle_deg"], 35.0) < 10

    video, _ = clips["moon_noisy"]
    a = tracker.audit_rollout(video, {"g_mps2": MOON_G}, "gravity", "g_mps2", DROP)
    print("noisy moon", a.measured_params, a.px_per_meter)
    assert a.status == "VERIFIED"
    assert _pct(a.measured_params["g_mps2"], MOON_G) < 10
