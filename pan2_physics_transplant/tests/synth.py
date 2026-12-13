"""Tiny synthetic clip generator for tracker tests (independent of the mock PAN 2 renderer).

Side view: ballistic launch / drop with bounces and roll (scene_constants kinematic rules).
Top view : ice slide with constant deceleration and a horizontal rail bounce.
Clips are written as H.264 via backend.video_io.write_mp4, so codec artefacts are part of the test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend.scene_constants import BALL_BGR, BOUNCE_TANGENTIAL_RETENTION, FPS, H, N_FRAMES, ROLL_THRESHOLD_MPS, W
from backend.schemas import VideoResult
from backend.video_io import save_png, write_mp4

SHIFT = 4  # sub-pixel drawing (1/16 px)


@dataclass
class SideClip:
    g: float = 9.81
    e: float = 0.55
    ppm: float = 100.0
    ground_y: int = 600
    r: int = 9
    x0_px: float = 180.0
    launch_t: float = 0.8
    speed: float = 6.0          # m/s
    angle_deg: float = 35.0
    drop_height_m: float = 0.0  # ball-center height above contact at release (drop clips)
    roll_decel: float = 2.5
    flag_x: Optional[int] = 1080
    flag_m: float = 2.0
    show_ball: bool = True
    noise_sigma: float = 0.0
    hide_frames: tuple = ()
    seed: int = 0


@dataclass
class TopClip:
    ppm: float = 160.0
    r: int = 12
    rail_y: int = 90
    start: tuple = (200.0, 380.0)
    push_t: float = 0.5
    speed: float = 1.8          # m/s
    aim_deg: float = 0.0        # from +x toward screen-up
    decel: float = 0.45         # m/s^2
    e_rail: float = 0.82
    noise_sigma: float = 0.0
    hide_frames: tuple = ()
    seed: int = 0


# ------------------------------------------------------------------ physics
def side_positions(c: SideClip, n: int = N_FRAMES, fps: float = FPS) -> list[tuple[float, float]]:
    """Ball-center pixel positions per frame (exact, event-driven)."""
    segs = []  # (t0, t1, kind, x, h, vx, vy, decel)
    th = math.radians(c.angle_deg)
    x, h = 0.0, c.drop_height_m
    vx, vy = c.speed * math.cos(th), c.speed * math.sin(th)
    t = c.launch_t
    segs.append((0.0, t, "rest", x, h, 0.0, 0.0, 0.0))
    for _ in range(60):
        tau = (vy + math.sqrt(vy * vy + 2 * c.g * h)) / c.g
        segs.append((t, t + tau, "fly", x, h, vx, vy, 0.0))
        t += tau
        x += vx * tau
        vy_imp = vy - c.g * tau
        h = 0.0
        vy = -c.e * vy_imp
        vx *= BOUNCE_TANGENTIAL_RETENTION
        if vy < ROLL_THRESHOLD_MPS:
            if c.roll_decel > 0 and abs(vx) > 0:
                tr = abs(vx) / c.roll_decel
                segs.append((t, t + tr, "roll", x, 0.0, vx, 0.0, c.roll_decel))
                x += math.copysign(vx * vx / (2 * c.roll_decel), vx)
                t += tr
            segs.append((t, 1e9, "rest", x, 0.0, 0.0, 0.0, 0.0))
            break
    out = []
    for i in range(n):
        ti = i / fps
        for (t0, t1, kind, sx, sh, svx, svy, dec) in segs:
            if t0 <= ti < t1:
                tau = ti - t0
                if kind == "rest":
                    xx, hh = sx, sh
                elif kind == "fly":
                    xx, hh = sx + svx * tau, sh + svy * tau - 0.5 * c.g * tau * tau
                else:
                    xx, hh = sx + svx * tau - math.copysign(0.5 * dec * tau * tau, svx), 0.0
                break
        out.append((c.x0_px + xx * c.ppm, c.ground_y - c.r - hh * c.ppm))
    return out


def top_positions(c: TopClip, n: int = N_FRAMES, fps: float = FPS) -> list[tuple[float, float]]:
    a = c.decel * c.ppm
    th = math.radians(c.aim_deg)
    p = np.array(c.start, float)
    u = np.array([math.cos(th), -math.sin(th)])
    v = c.speed * c.ppm
    t = c.push_t
    segs = [(0.0, t, p.copy(), u.copy(), 0.0)]
    y_line = c.rail_y + c.r
    for _ in range(10):
        smax = v * v / (2 * a) if a > 0 else 1e9
        hit = None
        if u[1] < 0:
            s_star = (y_line - p[1]) / u[1]
            if 0 <= s_star < smax:
                hit = (v - math.sqrt(max(0.0, v * v - 2 * a * s_star))) / a if a > 0 else s_star / v
        if hit is None:
            tstop = v / a if a > 0 else 1e9
            segs.append((t, t + tstop, p.copy(), u.copy(), v))
            p = p + u * smax
            segs.append((t + tstop, 1e9, p.copy(), u.copy(), 0.0))
            break
        segs.append((t, t + hit, p.copy(), u.copy(), v))
        s = v * hit - 0.5 * a * hit * hit
        p = p + u * s
        vel = u * (v - a * hit)
        vel[1] = -c.e_rail * vel[1]
        v = float(np.hypot(*vel))
        u = vel / v
        t += hit
    out = []
    for i in range(n):
        ti = i / fps
        for (t0, t1, sp, su, sv) in segs:
            if t0 <= ti < t1:
                tau = ti - t0
                s = sv * tau - 0.5 * a * tau * tau if sv > 0 else 0.0
                q = sp + su * s
                out.append((float(q[0]), float(q[1])))
                break
    return out


# ------------------------------------------------------------------ render
def _circle(img, x, y, r, color):
    cv2.circle(img, (int(round(x * 16)), int(round(y * 16))), int(r * 16), color, -1, cv2.LINE_AA, SHIFT)


def _noise(frame: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return frame
    n = rng.standard_normal(frame.shape, dtype=np.float32) * sigma
    return np.clip(frame.astype(np.float32) + n, 0, 255).astype(np.uint8)


def render_side(c: SideClip, path: Path) -> list[tuple[float, float]]:
    bg = np.empty((H, W, 3), np.uint8)
    bg[:] = (120, 115, 110)              # gray sky
    bg[c.ground_y:] = (50, 120, 55)      # green ground
    if c.flag_x is not None:
        hpx = int(round(c.flag_m * c.ppm))
        cv2.rectangle(bg, (c.flag_x - 3, c.ground_y - hpx), (c.flag_x + 2, c.ground_y - 1), (255, 255, 255), -1)
        tri = np.array([[c.flag_x + 3, c.ground_y - hpx], [c.flag_x + 60, c.ground_y - hpx + 18],
                        [c.flag_x + 3, c.ground_y - hpx + 36]], np.int32)
        cv2.fillPoly(bg, [tri], (200, 60, 20))  # blue flag
    pos = side_positions(c)
    rng = np.random.default_rng(c.seed)
    frames = []
    for i, (x, y) in enumerate(pos):
        f = bg.copy()
        if c.show_ball and i not in c.hide_frames:
            _circle(f, x, y, c.r, BALL_BGR)
        frames.append(_noise(f, rng, c.noise_sigma))
    write_mp4(frames, path, FPS)
    save_png(frames[-1], Path(path).with_name("last_frame.png"))
    return pos


def render_top(c: TopClip, path: Path) -> list[tuple[float, float]]:
    bg = np.empty((H, W, 3), np.uint8)
    bg[:] = (235, 222, 205)                                     # pale-blue ice
    cv2.rectangle(bg, (0, c.rail_y - 10), (W, c.rail_y - 1), (90, 60, 40), -1)  # dark rail
    cv2.rectangle(bg, (60, H - 50), (60 + int(c.ppm), H - 44), (40, 40, 40), -1)  # 1 m scale bar
    pos = top_positions(c)
    rng = np.random.default_rng(c.seed)
    frames = []
    for i, (x, y) in enumerate(pos):
        f = bg.copy()
        if i not in c.hide_frames:
            _circle(f, x, y, c.r, BALL_BGR)
        frames.append(_noise(f, rng, c.noise_sigma))
    write_mp4(frames, path, FPS)
    save_png(frames[-1], Path(path).with_name("last_frame.png"))
    return pos


def video_result(path: Path, run_id: str, prompt: str = "synthetic clip", caption: str = "",
                 rewrite_status: str = "ok", seed: int = 1000) -> VideoResult:
    d = Path(path).parent
    return VideoResult(run_id=run_id, run_dir=str(d), video_path=str(path),
                       last_frame_path=str(d / "last_frame.png"), result_json_path=str(d / "result.json"),
                       prompt=prompt, seed=seed, seconds=5, backend="mock", caption=caption,
                       rewrite_status=rewrite_status, fps=FPS, width=W, height=H, n_frames=N_FRAMES,
                       label=run_id)


def make_side(tmp: Path, name: str, clip: SideClip, **vr) -> tuple[VideoResult, list]:
    p = Path(tmp) / name / "output.mp4"
    pos = render_side(clip, p)
    return video_result(p, name, **vr), pos


def make_top(tmp: Path, name: str, clip: TopClip, **vr) -> tuple[VideoResult, list]:
    p = Path(tmp) / name / "output.mp4"
    pos = render_top(clip, p)
    return video_result(p, name, **vr), pos
