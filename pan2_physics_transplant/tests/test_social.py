"""Social clip export: 1280x720, 24 fps, exactly 480 frames, from a fake cached data dir."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend import config
from backend.schemas import CompareBundle, MysteryBundle, PhysicsCard, RolloutAudit
from backend.social import export_social_clip
from backend.video_io import write_mp4

SW, SH, N = 1248, 704, 36   # 1.5 s synthetic source clips (short keeps the test fast)


def _clip(runs: Path, run_id: str, g: float) -> list[list[float]]:
    """Write a ballistic-ball clip; return its tracked_xy ([t, x, y] in source pixels)."""
    frames, tracked = [], []
    for i in range(N):
        t = i / 24.0
        x = 150 + 400 * t
        y = 600 - (300 * t - 0.5 * g * 100 * t * t)
        y = min(y, 600.0)
        img = np.full((SH, SW, 3), (60, 50, 40), np.uint8)
        cv2.rectangle(img, (0, 610), (SW, SH), (90, 90, 90), -1)
        cv2.circle(img, (int(x), int(y)), 10, (0, 110, 255), -1, cv2.LINE_AA)
        frames.append(img)
        tracked.append([round(t, 4), round(x, 2), round(y, 2)])
    write_mp4(frames, runs / run_id / "output.mp4", fps=24.0)
    return tracked


def _expected(g: float) -> list[list[float]]:
    out = []
    for i in range(N):
        t = i / 24.0
        out.append([round(t, 4), 150 + 400 * t, 600 - (300 * t - 0.5 * g * 100 * t * t)])
    return out


def _audit(run_id: str, tracked, status: str, measured: float, **kw) -> RolloutAudit:
    return RolloutAudit(run_id=run_id, clip_url=config.run_url(run_id, "output.mp4"), prompt="p",
                        law_type="gravity", primary_param="g_mps2", measured_params={"g_mps2": measured},
                        expected_params={"g_mps2": 1.62}, status=status, fps=24.0, n_frames=N,
                        tracked_xy=tracked, expected_xy=_expected(1.62), **kw)


def _card(name: str, world: str, params: dict) -> PhysicsCard:
    return PhysicsCard(id=f"card-{world}", name=name, source_world=world, law_type="gravity", params=params,
                       confidence_r2=0.999, px_per_meter=100.0)


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "BUNDLES_DIR", tmp_path / "bundles")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    runs = tmp_path / "runs"
    van = _audit("van", _clip(runs, "van", 9.81), "VIOLATION", 9.85, earth_prior_drift=True,
                 physics_error_pct=508.0, first_violation_s=0.5, first_violation_frame=12)
    tra = _audit("tra", _clip(runs, "tra", 1.62), "VERIFIED", 1.62, physics_error_pct=0.1)
    bundle = CompareBundle(bundle_id="b1", scenario_id="lunar_golf", backend="mock", created_at="now", seed=1000,
                           card_a=_card("Strike & Bounce Card", "earth", {"g_mps2": 9.81, "restitution_e": 0.55}),
                           card_b=_card("Gravity Card", "moon", {"g_mps2": 1.62}),
                           vanilla=van, transplanted=tra, pair_note="Vanilla VIOLATION vs transplanted VERIFIED")
    d = tmp_path / "bundles" / "lunar_golf"
    d.mkdir(parents=True)
    (d / "latest.json").write_text(json.dumps(bundle.model_dump(mode="json")), encoding="utf-8")
    return tmp_path


def _add_mystery(root: Path) -> None:
    probe = _audit("probe", _clip(root / "runs", "probe", 3.71), "VERIFIED", 3.71)
    mb = MysteryBundle(bundle_id="m1", backend="mock", created_at="now", seed=1000, probe=probe,
                       probe_card=_card("Hidden Gravity Card", "dome", {"g_mps2": 3.71}),
                       transplanted=_audit("tra", [], "VERIFIED", 3.71))
    d = root / "bundles" / "mystery_dome"
    d.mkdir(parents=True)
    (d / "latest.json").write_text(json.dumps(mb.model_dump(mode="json")), encoding="utf-8")


def _probe_video(path: str) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(path)
    assert cap.isOpened()
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return w, h, fps, n


def test_export_with_mystery(fake_data):
    _add_mystery(fake_data)
    steps = []
    res = export_social_clip("lunar_golf", progress=lambda s, st, d="": steps.append((s, st)))
    p = Path(res["path"])
    assert p.exists() and p.parent == fake_data / "exports"
    assert res["url"] == f"/exports/{p.name}"
    assert (res["width"], res["height"], res["frames"]) == (1280, 720, 480)
    assert res["duration_s"] == pytest.approx(20.0)
    w, h, fps, n = _probe_video(str(p))
    assert (w, h) == (1280, 720)
    assert fps == pytest.approx(24.0, abs=0.01)
    assert abs(n - 480) <= 1
    assert ("Encode MP4 (ffmpeg)", "done") in steps and ("Render frames", "done") in steps


def test_export_without_mystery(fake_data, tmp_path):
    out = tmp_path / "custom" / "clip.mp4"
    res = export_social_clip("lunar_golf", include_mystery=False, out_path=str(out))
    assert Path(res["path"]) == out.resolve()
    w, h, fps, n = _probe_video(res["path"])
    assert (w, h) == (1280, 720) and abs(n - 480) <= 1


def test_missing_bundle_raises(fake_data):
    with pytest.raises(ValueError, match="No cached bundle"):
        export_social_clip("ice_bank")


def test_missing_clip_raises(fake_data):
    (fake_data / "runs" / "tra" / "output.mp4").unlink()
    with pytest.raises(ValueError, match="transplanted"):
        export_social_clip("lunar_golf", include_mystery=False)
