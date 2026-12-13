"""Training-grade measurement on a NATURAL ball (white golf ball, no neon colour) + the quality gate.

Known-answer clips: textured gray dust, film grain, round rocks, a swaying astronaut with a gold visor (a moving
distractor the colour tracker used to lock onto), and a ~10 px white golf ball whose true g is known.
"""
from __future__ import annotations

import math

import pytest

from backend import pipeline, tracker
from backend.schemas import CalibrationSpec, RolloutAudit
from tests.natural_synth import N, golf_positions, render_natural
from tests.synth import video_result

PPM = 230.0
CAL = CalibrationSpec(method="fixed", px_per_meter_hint=PPM, view="side", label="manual 2-point (2 m = 460 px)")


def _audit(tmp_path, name, balls, expected_g, cal=CAL):
    p = tmp_path / name / "output.mp4"
    p.parent.mkdir()
    render_natural(p, balls)
    return tracker.audit_rollout(video_result(p, name), {"g_mps2": expected_g}, "strike_bounce", "g_mps2", cal,
                                 track_mode="auto")


@pytest.mark.parametrize("g,v", [(1.62, 2.0), (9.81, 4.5)])
def test_white_golf_ball_measured_by_motion(tmp_path, g, v):
    a = _audit(tmp_path, f"g{g}", [golf_positions(g, PPM, 5.0, v=v)], g)
    assert a.track_method == "motion"                    # no colour band can see a white ball on gray dust
    assert a.status == "VERIFIED"
    assert a.measured_params["g_mps2"] == pytest.approx(g, rel=0.03)
    assert a.training_grade is True and a.quality_issues == []


def test_visor_is_not_mistaken_for_the_white_ball(tmp_path):
    """Regression: 'auto' once returned the clean colour track of the swaying gold visor."""
    p = tmp_path / "v" / "output.mp4"
    p.parent.mkdir()
    render_natural(p, [golf_positions(1.62, PPM, 5.0)])
    t = tracker.track_ball(str(p), mode="auto")
    true = golf_positions(1.62, PPM, 5.0)
    hits = [i for i, q in enumerate(t.points) if q and math.hypot(q[0] - true[i][0], q[1] - true[i][1]) < 8]
    assert t.method == "motion" and len(hits) >= 0.9 * len(t.detected_indices())


def test_moon_ball_against_an_earth_plan_is_a_trustworthy_violation(tmp_path):
    a = _audit(tmp_path, "plan", [golf_positions(1.62, PPM, 5.0)], 9.81)
    assert a.status == "VIOLATION" and a.training_grade is True


def test_second_ball_makes_the_clip_not_training_grade(tmp_path):
    main = golf_positions(1.62, PPM, 5.0)
    other = [(x + 40, y - 60) if i > 12 else None for i, (x, y) in enumerate(golf_positions(1.62, PPM, 5.0, v=1.6))]
    a = _audit(tmp_path, "two", [main, other], 1.62)
    assert a.training_grade is False
    assert any("other moving ball" in q for q in a.quality_issues)


def test_ball_popping_into_the_middle_of_the_shot_is_flagged(tmp_path):
    pos = [q if i >= 30 else None for i, q in enumerate(golf_positions(1.62, PPM, 5.0))]
    a = _audit(tmp_path, "pop", [pos], 1.62)
    assert a.training_grade is False
    assert any("appears from nowhere" in q for q in a.quality_issues)


def test_teleporting_ball_is_flagged(tmp_path):
    pos = [(x + (260 if i >= 40 else 0), y) for i, (x, y) in enumerate(golf_positions(1.62, PPM, 5.0))]
    a = _audit(tmp_path, "jump", [pos], 1.62)
    assert a.training_grade is False
    assert any("teleports" in q or "R²" in q or "Inconclusive" in q for q in a.quality_issues)


# ---------------------------------------------------------------- scale confidence (no video needed)
def _measured(method, ppm=200.0, r2=0.999):
    m = tracker._Measurement()
    m.ppm, m.method, m.r2 = ppm, method, {"g_mps2": r2}
    return m


def _track(r=4.0):
    pts = [(100.0 + 5 * i, 300.0, r) for i in range(N)]
    return tracker.Track(fps=24.0, n_frames=N, width=1248, height=704, points=pts, camera_shift=[0.0] * N,
                         first_seen=0)


def _a(status, g):
    return RolloutAudit(run_id="x", backend="reactor", clip_url="", prompt="", law_type="strike_bounce",
                        primary_param="g_mps2", status=status, measured_params={"g_mps2": g},
                        expected_params={"g_mps2": 1.62})


def test_mock_scenes_have_exact_scale_by_construction():
    cal = CalibrationSpec(method="flagstick", ref_m=2.0)
    mock = _a("VERIFIED", 1.6)
    mock.backend = "mock"
    assert tracker.quality_issues(_track(), _measured("flagstick"), cal, audit=mock) == []


def test_unconfirmed_scale_cannot_certify_a_pass_or_a_small_miss():
    cal = CalibrationSpec(method="flagstick", ref_m=2.0)
    m = _measured("flagstick (2 m = 400 px)")
    assert any("one assumption" in q for q in tracker.quality_issues(_track(), m, cal, audit=_a("VERIFIED", 1.6)))
    assert any("one assumption" in q for q in tracker.quality_issues(_track(), m, cal, audit=_a("VIOLATION", 1.2)))
    # a 3x miss is far outside anything a ±35% scale error could cause: still a trustworthy violation
    assert tracker.quality_issues(_track(), m, cal, audit=_a("VIOLATION", 4.87)) == []


def test_known_frame0_or_clicked_scale_is_confirmed():
    cal = CalibrationSpec(method="fixed", px_per_meter_hint=200.0)
    for method in ("photo frame 0 (200 px/m, …)", "manual 2-point (2 m = 400 px)"):
        assert tracker.quality_issues(_track(), _measured(method), cal, audit=_a("VERIFIED", 1.6)) == []


def test_ball_size_cross_check_confirms_or_contradicts_the_scale():
    cal = CalibrationSpec(method="flagstick", ref_m=2.0, ball_diameter_m=0.25)
    agree = _track(r=25.0)                       # 50 px / 0.25 m = 200 px/m
    assert tracker.quality_issues(agree, _measured("flagstick"), cal, audit=_a("VERIFIED", 1.6)) == []
    clash = _track(r=12.0)                       # 96 px/m vs 200
    assert any("scale disagrees" in q
               for q in tracker.quality_issues(clash, _measured("flagstick"), cal, audit=_a("VERIFIED", 1.6)))


# ---------------------------------------------------------------- export gates
def _pair_audit(status, grade, issues=()):
    a = _a(status, 1.62 if status == "VERIFIED" else 9.8)
    a.training_grade, a.quality_issues = grade, list(issues)
    return a


def test_pair_with_an_untrustworthy_clip_is_not_exported():
    ok, note = pipeline.pair_verdict(_pair_audit("VIOLATION", False, ["1 other moving ball(s) in the clip"]),
                                     _pair_audit("VERIFIED", True))
    assert not ok and "not training grade" in note and "other moving ball" in note
    ok, _ = pipeline.pair_verdict(_pair_audit("VIOLATION", True), _pair_audit("VERIFIED", True))
    assert ok
    ok, _ = pipeline.pair_verdict(_pair_audit("VIOLATION", None), _pair_audit("VERIFIED", None))
    assert ok                                     # audits written before the gate existed keep working
