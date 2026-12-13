"""Camera-motion rejection + manual tracking overrides (click-to-calibrate, click-the-ball colour).

Uses the real mock renderer, tracker, composer and pipeline, redirected into a temp data dir.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend import config, pipeline, tracker, tuning
from backend.pan2_client import MockPAN2Client
from backend.scene_constants import BALL_HSV_HI, BALL_HSV_LO, SCENES
from backend.schemas import CalibrationSpec
from backend.video_io import read_frames, write_mp4

MOON_DROP = ("Static wide-angle tripod camera on the lunar surface, zero camera movement. 0.0s–0.5s: An astronaut "
             "releases a bright neon-orange sphere from 1.5m shoulder height. 0.5s–3.5s: The sphere falls very slowly "
             "in 1/6 lunar gravity, lands gently in gray lunar dust around 1.4s after release, bounces slowly, and settles.")


@pytest.fixture()
def data(monkeypatch, tmp_path: Path):
    root = tmp_path / "data"
    for name, sub in dict(DATA_DIR="", RUNS_DIR="runs", CARDS_DIR="cards", BUNDLES_DIR="bundles",
                          PAIRS_DIR="pairs", START_IMAGES_DIR="start_images").items():
        p = root / sub
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, p)
    monkeypatch.setattr(config, "BENCHMARK_SUMMARY", root / "benchmark_summary.json")
    client = MockPAN2Client()
    monkeypatch.setattr(config, "get_client", lambda: client)
    monkeypatch.setattr(config, "backend_name", lambda: "mock")
    return root


def _moon_drop_run(client=None):
    video = (client or MockPAN2Client()).generate(MOON_DROP, 5, 1000, label="moon-drop-test")
    return video


def _write_loose_audit(video, spec: CalibrationSpec):
    audit = tracker.audit_rollout(video, {"g_mps2": 1.62}, "gravity", "g_mps2", spec, label="test")
    (Path(video.run_dir) / "audit.json").write_text(audit.model_dump_json(), encoding="utf-8")
    return audit


# ---------------------------------------------------------------- camera motion
def _pan(src: str, dst: Path, px_per_frame: tuple[float, float]) -> None:
    frames, _ = read_frames(src)
    out = []
    for i, f in enumerate(frames):
        m = np.float32([[1, 0, -px_per_frame[0] * i], [0, 1, -px_per_frame[1] * i]])
        out.append(cv2.warpAffine(f, m, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REFLECT))
    write_mp4(out, dst)


def test_static_camera_is_not_flagged(data):
    video = _moon_drop_run()
    track = tracker.track_ball(video.video_path)
    assert track.camera_motion_px() < 0.2
    audit = tracker.audit_rollout(video, {"g_mps2": 1.62}, "gravity", "g_mps2",
                                  CalibrationSpec(method="drop_height", ref_m=1.5))
    assert audit.status == "VERIFIED"
    assert "camera" not in audit.violation_reason


def test_panning_camera_is_rejected_inconclusive(data):
    video = _moon_drop_run()
    panned = Path(video.run_dir) / "output.mp4"
    tmp = Path(video.run_dir) / "orig.mp4"
    panned.rename(tmp)
    _pan(str(tmp), panned, (2.0, 0.5))  # slow pan: ~2 px/frame
    track = tracker.track_ball(str(panned))
    assert track.camera_motion_px() > tracker.CAMERA_MOTION_MAX_PX
    audit = tracker.audit_rollout(video, {"g_mps2": 1.62}, "gravity", "g_mps2",
                                  CalibrationSpec(method="drop_height", ref_m=1.5))
    assert audit.status == "INCONCLUSIVE"
    assert audit.fault_source == "TRACKING"
    assert audit.violation_reason == "camera motion detected"
    assert audit.physics_error_pct is None
    assert "g_mps2" not in audit.measured_params          # never report physics from a moving camera
    assert audit.measured_params["camera_shift_px"] > 1.0


def test_camera_motion_also_blocks_card_extraction(data):
    from backend.scenarios import get_scenario

    video = _moon_drop_run()
    out = Path(video.run_dir) / "output.mp4"
    tmp = Path(video.run_dir) / "orig.mp4"
    out.rename(tmp)
    _pan(str(tmp), out, (0.0, 2.5))  # vertical tilt would otherwise fake gravity
    src = get_scenario("lunar_golf").sources[1]
    card, audit = tracker.extract_card(video, src, card_id="c", scenario_id="lunar_golf")
    assert card is None
    assert audit.violation_reason == "camera motion detected"


# ---------------------------------------------------------------- manual calibration override
def test_click_to_calibrate_rescues_failed_auto_calibration(data):
    video = _moon_drop_run()
    # Wrong auto method for this scene: no flagstick in a moon-drop clip -> INCONCLUSIVE
    before = _write_loose_audit(video, CalibrationSpec(method="flagstick", ref_m=2.0))
    assert before.status == "INCONCLUSIVE"
    assert "flagstick" in before.violation_reason

    sc = SCENES["moon_drop"]
    x = sc["drop_x_px"]
    y_contact = sc["ground_y_px"] - sc["ball_r_px"]
    y_release = y_contact - sc["drop_height_m"] * sc["ppm"]
    out = tuning.calibrate_points(video.run_id, [x, y_release], [x, y_contact], 1.5)

    audit = out["audit"]
    assert abs(out["px_per_meter"] - sc["ppm"]) < 0.5
    assert audit["status"] == "VERIFIED"
    assert audit["calibration_method"].startswith("manual 2-point")
    assert abs(audit["measured_params"]["g_mps2"] - 1.62) / 1.62 < 0.05
    run = Path(video.run_dir)
    assert (run / "overrides.json").is_file()
    assert json.loads((run / "audit_original.json").read_text(encoding="utf-8"))["status"] == "INCONCLUSIVE"


def test_manual_scale_is_a_real_remeasurement_and_patches_bundle(data):
    bundle = pipeline.run_compare("lunar_golf", seed=1000, reuse_cards=False)
    assert bundle.transplanted.status == "VERIFIED" and bundle.pair_exportable
    run_id = bundle.transplanted.run_id
    ppm = bundle.transplanted.px_per_meter
    g0 = bundle.transplanted.measured_params["g_mps2"]

    # Correct manual scale (2 m flagstick at the true ppm) keeps it VERIFIED.
    flag_x, ground = SCENES["golf_moon"]["flag_x_px"], SCENES["golf_moon"]["ground_y_px"]
    ok = tuning.calibrate_points(run_id, [flag_x, ground], [flag_x, ground - 2.0 * ppm], 2.0)
    assert ok["audit"]["status"] == "VERIFIED"
    assert ok["role"] == "transplanted"

    # Half the scale -> the SAME pixels now measure double g -> VIOLATION, pair withdrawn.
    bad = tuning.calibrate_points(run_id, [flag_x, ground], [flag_x, ground - 1.0 * ppm], 2.0)
    g_bad = bad["audit"]["measured_params"]["g_mps2"]
    assert abs(g_bad / g0 - 2.0) < 0.05
    assert bad["audit"]["status"] == "VIOLATION"
    latest = json.loads((config.BUNDLES_DIR / "lunar_golf" / "latest.json").read_text(encoding="utf-8"))
    assert latest["transplanted"]["status"] == "VIOLATION"
    assert latest["pair_exportable"] is False
    assert latest["vanilla"]["run_id"] == bundle.vanilla.run_id   # matched-seed partner untouched
    assert latest["vanilla"]["seed"] == latest["transplanted"]["seed"] == 1000

    # Reset restores the pipeline's own flagstick calibration.
    back = tuning.reset_overrides(run_id)
    assert back["audit"]["status"] == "VERIFIED"
    assert back["audit"]["calibration_method"] == "flagstick"
    assert back["bundle"]["pair_exportable"] is True


def test_calibrate_rejects_bad_input(data):
    video = _moon_drop_run()
    _write_loose_audit(video, CalibrationSpec(method="drop_height", ref_m=1.5))
    with pytest.raises(tuning.TuningError):
        tuning.calibrate_points(video.run_id, [100, 100], [102, 101], 1.0)   # 2 px apart
    with pytest.raises(tuning.TuningError):
        tuning.calibrate_points(video.run_id, [100, 100], [100, 400], 0)
    with pytest.raises(tuning.TuningError):
        tuning.calibrate_points("no-such-run", [0, 0], [0, 300], 1.0)


# ---------------------------------------------------------------- click-the-ball colour
def test_pick_ball_color_tracks_a_recoloured_ball(data):
    video = _moon_drop_run()
    truth = json.loads(Path(video.result_json_path).read_text(encoding="utf-8"))["mock_truth"]
    # Repaint the neon-orange ball magenta: the default tracker can no longer see it.
    frames, fps = read_frames(video.video_path)
    lo, hi = np.array(BALL_HSV_LO, np.uint8), np.array(BALL_HSV_HI, np.uint8)
    out = []
    for f in frames:
        m = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), lo, hi)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        g = f.copy()
        g[m > 0] = (200, 40, 220)
        out.append(g)
    write_mp4(out, video.video_path, fps)
    before = _write_loose_audit(video, CalibrationSpec(method="drop_height", ref_m=1.5))
    assert before.status == "INCONCLUSIVE"

    x, y = truth["trajectory_px"][0][:2] if isinstance(truth["trajectory_px"][0], list) else truth["trajectory_px"][0]
    res = tuning.pick_ball_color(video.run_id, 0.0, x, y, apply_to_future=False)
    assert res["audit"]["status"] == "VERIFIED"
    assert abs(res["audit"]["measured_params"]["g_mps2"] - 1.62) / 1.62 < 0.1
    assert res["hsv"]["frame_coverage"] < 0.03
    assert tuning.tracking_defaults() == {}          # apply_to_future=False leaves defaults alone


def test_pick_ball_color_rejects_background_click(data):
    video = _moon_drop_run()
    _write_loose_audit(video, CalibrationSpec(method="drop_height", ref_m=1.5))
    with pytest.raises(tuning.TuningError):
        tuning.pick_ball_color(video.run_id, 0.0, 50, 40)   # black sky: too dark to track
