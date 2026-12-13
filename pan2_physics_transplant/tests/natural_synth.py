"""Known-answer clips with a NATURAL ball: a small white golf ball on textured gray lunar dust, film grain, and a
swaying astronaut as a moving distractor. Used to prove the motion tracker + training-grade gate before any
live generation is trusted (or paid for)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from backend.video_io import write_mp4

FPS, N, W, H = 24, 121, 1248, 704
GROUND_Y = 540


def golf_positions(g: float, ppm: float, r: float, x0=300.0, t_strike=0.8, v=2.0, angle_deg=55.0, e=0.45,
                   roll_decel=0.6):
    """Ball rests, is struck at t_strike, flies under g, bounces with restitution e, then rolls to a stop."""
    vx = v * math.cos(math.radians(angle_deg)) * ppm
    vy = -v * math.sin(math.radians(angle_deg)) * ppm
    y_rest = GROUND_Y - r
    out = []
    x, y, t_prev = x0, y_rest, 0.0
    state, tb = "rest", 0.0
    vx_c, vy_c = vx, vy
    for i in range(N):
        t = i / FPS
        if state == "rest":
            if t >= t_strike:
                state, tb, x_b, y_b = "fly", t_strike, x0, y_rest
            else:
                out.append((x0, y_rest))
                continue
        if state == "fly":
            tau = t - tb
            x = x_b + vx_c * tau
            y = y_b + vy_c * tau + 0.5 * g * ppm * tau * tau
            if y >= y_rest and tau > 0.05:
                # analytic landing time, then bounce
                a, b, c = 0.5 * g * ppm, vy_c, y_b - y_rest
                tl = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
                x_l = x_b + vx_c * tl
                v_land = vy_c + g * ppm * tl
                vy_c = -e * v_land
                vx_c = vx_c * 0.8
                tb, x_b, y_b = tb + tl, x_l, y_rest
                if abs(vy_c) < 0.25 * ppm:
                    state, x_roll, t_roll = "roll", x_l, tb
                    x, y = x_l, y_rest
                else:
                    tau = t - tb
                    x = x_b + vx_c * tau
                    y = y_b + vy_c * tau + 0.5 * g * ppm * tau * tau
        if state == "roll":
            tau = t - t_roll
            t_stop = vx_c / (roll_decel * ppm)
            tau = min(tau, t_stop)
            x = x_roll + vx_c * tau - 0.5 * roll_decel * ppm * tau * tau
            y = y_rest
        out.append((x, y))
    return out


def _terrain(seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.zeros((H, W, 3), np.uint8)
    f[:GROUND_Y - 120] = (8, 8, 8)                                     # black lunar sky
    noise = rng.normal(0, 1, (H // 8 + 1, W // 8 + 1)).astype(np.float32)
    noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    base = 128 + 22 * noise + rng.normal(0, 6, (H, W))
    ramp = np.linspace(0.75, 1.1, H)[:, None]
    dust = np.clip(base * ramp, 60, 200).astype(np.uint8)
    f[GROUND_Y - 120:] = np.dstack([dust, dust, dust])[GROUND_Y - 120:]
    for (cx, cy, rr) in ((900, 600, 26), (240, 470, 14), (1100, 460, 10)):   # static rocks (round, like a ball)
        cv2.circle(f, (cx, cy), rr, (95, 95, 98), -1, cv2.LINE_AA)
        cv2.circle(f, (cx - rr // 3, cy - rr // 3), rr // 3, (175, 175, 178), -1, cv2.LINE_AA)
    return f


def render_natural(path: Path, balls: list[list], r: float = 5.0, grain: float = 4.0, astronaut=True,
                   seed=11) -> None:
    """balls: per-ball list of per-frame (x, y) or None (not in shot)."""
    rng = np.random.default_rng(seed)
    bg = _terrain()
    frames = []
    for i in range(N):
        f = bg.copy()
        if astronaut:                                                  # sways ~30 px: a moving distractor
            ax = int(180 + 30 * math.sin(i / FPS * 2.0))
            cv2.rectangle(f, (ax - 40, 250), (ax + 40, GROUND_Y + 10), (215, 215, 220), -1)
            cv2.ellipse(f, (ax, 230), (36, 30), 0, 0, 360, (225, 225, 230), -1)
            cv2.ellipse(f, (ax, 232), (20, 14), 0, 0, 360, (30, 120, 170), -1)          # gold visor
            cv2.line(f, (ax + 40, 380), (ax + 95, GROUND_Y - 4), (90, 92, 96), 3, cv2.LINE_AA)  # club
        for traj in balls:
            p = traj[i]
            if p is None:
                continue
            x, y = p
            cv2.ellipse(f, (int(x + 3), int(GROUND_Y + 2)), (int(r + 2), 2), 0, 0, 360, (70, 70, 70), -1)
            cv2.circle(f, (int(round(x)), int(round(y))), int(round(r)), (238, 240, 242), -1, cv2.LINE_AA)
        noisy = f.astype(np.float32) + rng.normal(0, grain, f.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
    write_mp4(frames, path, fps=FPS)
