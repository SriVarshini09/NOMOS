"""Fixes found on the first live FastPAN2 clip (2026-12-13).

1. PAN 2 renders the "neon-orange" ball red-orange (hue ~0-12, wrapping through red) and the astronaut's gold
   visor sits inside the old narrow band: the tracker must follow the ball, not the visor.
2. PAN 2 tossed the probe ball instead of dropping it from rest, so drop-height calibration has nothing to measure:
   the stated ball diameter is the fallback scale.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from backend import tracker
from backend.schemas import CalibrationSpec, SourceSpec
from backend.scenarios import PROBE_BALL_DIAMETER_M, get_scenario
from backend.video_io import write_mp4
from tests.synth import video_result

FPS, N, W, H = 24, 121, 1248, 704
GROUND = 560


def _toss_positions(g: float, ppm: float, r: int, vx_mps=0.9, vy_mps=0.6, t0=2 / FPS):
    """Ball starts moving after only 2 frames (no clean rest) and is tossed slightly upward."""
    x0, y0 = 500.0, 120.0
    out, bounced = [], False
    for i in range(N):
        t = i / FPS
        if t < t0:
            out.append((x0, y0))
            continue
        tau = t - t0
        x = x0 + vx_mps * ppm * tau
        y = y0 - vy_mps * ppm * tau + 0.5 * g * ppm * tau * tau
        if y > GROUND - r:
            y, bounced = GROUND - r, True
        if bounced:
            x = out[-1][0]  # lands and stays (keeps the test about the flight + scale)
        out.append((x, y))
    return out


def _render(path, pos, r, ball_bgr=(0, 40, 255), visor=True):
    frames = []
    for (x, y) in pos:
        f = np.full((H, W, 3), (40, 40, 40), np.uint8)
        f[GROUND:] = (110, 110, 110)
        cv2.rectangle(f, (300, 150), (360, GROUND), (225, 225, 225), -1)  # static "astronaut"
        if visor:  # small gold patch, hue ~19, inside the OLD band (5..22) but not a ball
            cv2.ellipse(f, (330, 160), (14, 9), 0, 0, 360, (20, 120, 140), -1)
        cv2.circle(f, (int(round(x)), int(round(y))), r, ball_bgr, -1, cv2.LINE_AA)
        frames.append(f)
    write_mp4(frames, path, fps=FPS)


def _spec(diam=PROBE_BALL_DIAMETER_M):
    return CalibrationSpec(method="drop_height", ref_m=1.5, px_per_meter_hint=250.0, view="side",
                           ball_diameter_m=diam)


def _source(cal):
    base = get_scenario("lunar_golf").sources[1]
    return SourceSpec(**{**base.model_dump(), "calibration": cal})


def test_red_orange_ball_is_tracked_not_the_visor(tmp_path):
    ppm, r = 250.0, 31
    pos = _toss_positions(1.62, ppm, r)
    p = tmp_path / "toss.mp4"
    _render(p, pos, r)
    tr = tracker.track_ball(str(p))
    hits = [(i, pt) for i, pt in enumerate(tr.points) if pt is not None]
    assert len(hits) >= 0.95 * N
    err = [math.hypot(pt[0] - pos[i][0], pt[1] - pos[i][1]) for i, pt in hits]
    assert max(err) < 4.0, max(err)                     # never jumps to the visor at (330, 160)
    assert abs(tr.median_radius() - r) < 2.0


@pytest.mark.parametrize("g", [1.62, 3.71])
def test_tossed_ball_falls_back_to_ball_size_scale(tmp_path, g):
    ppm = 250.0
    r = int(round(PROBE_BALL_DIAMETER_M * ppm / 2))     # 31 px: a 25 cm ball at 250 px/m
    p = tmp_path / f"toss_{g}.mp4"
    _render(p, _toss_positions(g, ppm, r), r)
    v = video_result(p, f"toss-{g}")
    card, a = tracker.extract_card(v, _source(_spec()), card_id="c", scenario_id="lunar_golf")
    assert a.calibration_method.startswith("ball size (25 cm")
    assert abs(a.px_per_meter - ppm) / ppm < 0.05
    assert card is not None
    assert abs(card.params["g_mps2"] - g) / g < 0.06, card.params


def test_without_ball_diameter_the_toss_stays_inconclusive(tmp_path):
    r = 31
    p = tmp_path / "toss_nodiam.mp4"
    _render(p, _toss_positions(1.62, 250.0, r), r)
    card, a = tracker.extract_card(video_result(p, "nodiam"), _source(_spec(diam=None)),
                                   card_id="c", scenario_id="lunar_golf")
    assert card is None and a.status == "INCONCLUSIVE"
    assert "thrown, not dropped" in a.violation_reason


def test_tiny_ball_is_refused_as_a_scale(tmp_path):
    r = 5
    p = tmp_path / "tiny.mp4"
    _render(p, _toss_positions(1.62, 250.0, r), r, visor=False)
    card, a = tracker.extract_card(video_result(p, "tiny"), _source(_spec()), card_id="c", scenario_id="lunar_golf")
    assert card is None and a.status == "INCONCLUSIVE"
    assert "ball too small" in a.violation_reason


def test_probe_specs_carry_the_prompted_diameter():
    for sid in ("lunar_golf", "mystery_dome"):
        src = get_scenario(sid).sources[1]
        assert src.calibration.ball_diameter_m == PROBE_BALL_DIAMETER_M
        assert "25cm" in src.prompt and "perfectly still" in src.prompt


def test_static_round_visor_bigger_than_the_ball_is_ignored(tmp_path):
    """Second live Moon Drop: a round gold visor (bigger than the ball, in the colour band) sat still all clip.
    The tracker started on the largest blob and stayed there ("ball never moves")."""
    ppm, r = 250.0, 24
    pos = _toss_positions(1.62, ppm, r, vy_mps=0.0)
    frames_path = tmp_path / "visor.mp4"
    frames = []
    for (x, y) in pos:
        f = np.full((H, W, 3), (40, 40, 40), np.uint8)
        f[GROUND:] = (110, 110, 110)
        cv2.circle(f, (430, 160), 28, (0, 140, 255), -1, cv2.LINE_AA)    # static orange "visor", r 28 > 24
        cv2.circle(f, (int(round(x)), int(round(y))), r, (0, 40, 255), -1, cv2.LINE_AA)
        frames.append(f)
    write_mp4(frames, frames_path, fps=FPS)
    tr = tracker.track_ball(str(frames_path))
    hits = [(i, pt) for i, pt in enumerate(tr.points) if pt is not None]
    assert len(hits) >= 0.95 * N
    assert max(math.hypot(pt[0] - pos[i][0], pt[1] - pos[i][1]) for i, pt in hits) < 4.0


def test_ball_that_never_moves_is_still_reported(tmp_path):
    p = tmp_path / "still.mp4"
    frames = []
    for _ in range(N):
        f = np.full((H, W, 3), (40, 40, 40), np.uint8)
        cv2.circle(f, (600, 300), 20, (0, 40, 255), -1, cv2.LINE_AA)
        frames.append(f)
    write_mp4(frames, p, fps=FPS)
    tr = tracker.track_ball(str(p))
    assert sum(pt is not None for pt in tr.points) == N               # static ball kept when nothing moves


def test_ball_size_as_primary_calibration(tmp_path):
    ppm = 200.0
    r = int(round(PROBE_BALL_DIAMETER_M * ppm / 2))     # 25 px
    p = tmp_path / "photo_drop.mp4"
    _render(p, _toss_positions(1.62, ppm, r, vx_mps=0.0, vy_mps=0.0), r)
    cal = CalibrationSpec(method="ball_size", ball_diameter_m=PROBE_BALL_DIAMETER_M, view="side")
    card, a = tracker.extract_card(video_result(p, "photo"), _source(cal), card_id="c", scenario_id="lunar_golf")
    assert a.calibration_method.startswith("ball size")
    assert card is not None and abs(card.params["g_mps2"] - 1.62) / 1.62 < 0.06


def test_photo_overrides_only_for_live_probes(monkeypatch, tmp_path):
    from backend import config, pipeline
    src = get_scenario("lunar_golf").sources[1]
    img = tmp_path / "moon_drop_start.png"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))
    monkeypatch.setattr(config, "START_IMAGES_DIR", tmp_path)
    mock_src, mock_img = pipeline.effective_source(src, "mock")
    assert mock_img is None and mock_src.prompt == src.prompt and mock_src.calibration.method == "drop_height"
    live_src, live_img = pipeline.effective_source(src, "reactor")
    assert live_img == str(img)
    assert live_src.prompt == src.photo_prompt and live_src.calibration.method == "ball_size"
    monkeypatch.setattr(config, "START_IMAGES_DIR", tmp_path / "missing")
    monkeypatch.setattr(config, "ROOT", tmp_path / "missing")
    nophoto_src, nophoto_img = pipeline.effective_source(src, "reactor")
    assert nophoto_img is None and nophoto_src.prompt == src.prompt
