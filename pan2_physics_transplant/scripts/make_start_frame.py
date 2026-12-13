"""Build a real-photo starting frame: crop a public-domain photo to 1248x704 and paint in a shaded orange ball.

    python -m scripts.make_start_frame                      # Apollo 17 Moon Drop frame (defaults below)

The ball is lit to match the photo (sun from camera-left, as the astronaut's shadow shows), softened to the
photo's sharpness and given the photo's grain, so frame 0 already contains the ball PAN 2 must drop.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from backend.pan2_client import fit_frame

# px_per_meter at the astronaut's depth in frame 0: the suited astronaut (helmet top to boot sole, ~1.95 m with
# boots and helmet) spans ~395 px in the 1248x704 crop -> ~200 px/m. The painted ball is sized to match
# (25 cm = 50 px), so the frame-0 scale and the ball-size backup agree by construction.
DEFAULTS = dict(src="data/start_images/moon_as17-134-20382.jpg", out="data/start_images/moon_drop_start.png",
                focus_y=0.62, cx=580.0, cy=396.0, r=25.0, light=(-0.62, -0.38, 0.69),
                ppm=200.0, ppm_how="suited astronaut ~1.95 m = 395 px", diameter=0.25,
                credit="NASA AS17-134-20382 (Apollo 17), public domain")


def paint_ball(img: np.ndarray, cx: float, cy: float, r: float, light=(-0.62, -0.38, 0.69),
               base_bgr=(38, 96, 218), seed: int = 0) -> np.ndarray:
    ss = 4                                              # supersample for a clean, anti-aliased edge
    pad = int(r) + 4
    x0, y0 = int(cx) - pad, int(cy) - pad
    size = 2 * pad
    yy, xx = np.mgrid[0:size * ss, 0:size * ss].astype(np.float32) / ss
    dx = (xx + x0 - cx) / r
    dy = (yy + y0 - cy) / r
    rr = dx * dx + dy * dy
    inside = rr <= 1.0
    nz = np.sqrt(np.clip(1.0 - rr, 0, 1))
    L = np.array(light, np.float32)
    L /= np.linalg.norm(L)
    lam = np.clip(dx * L[0] + dy * L[1] + nz * L[2], 0, 1)
    H = L + np.array([0, 0, 1], np.float32)
    H /= np.linalg.norm(H)
    spec = np.clip(dx * H[0] + dy * H[1] + nz * H[2], 0, 1) ** 40
    shade = 0.18 + 0.95 * lam
    col = np.empty(dx.shape + (3,), np.float32)
    for c in range(3):
        col[..., c] = base_bgr[c] * shade + 255 * 0.55 * spec
    col = np.clip(col, 0, 255)
    alpha = inside.astype(np.float32)
    col_s = cv2.resize(col, (size, size), interpolation=cv2.INTER_AREA)
    a_s = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)[..., None]
    out = img.astype(np.float32).copy()
    roi = out[y0:y0 + size, x0:x0 + size]
    roi[:] = roi * (1 - a_s) + col_s * a_s
    # match the photo: slight softness + film grain inside the ball
    soft = cv2.GaussianBlur(out[y0:y0 + size, x0:x0 + size], (0, 0), 0.8)
    out[y0:y0 + size, x0:x0 + size] = roi * (1 - a_s) + soft * a_s
    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 4.0, roi.shape).astype(np.float32)
    out[y0:y0 + size, x0:x0 + size] += grain * a_s
    return np.clip(out, 0, 255).astype(np.uint8)


GOLF = dict(DEFAULTS, out="data/start_images/moon_golf_start.png", cx=690.0, cy=530.0, r=25.0)
# club: aluminium shaft from the right glove to an iron head just behind (left of) the ball, like Apollo 14's
# lunar "6-iron" (an iron head on a sample-tool handle)
CLUB = dict(grip=(578.0, 390.0), heel=(648.0, 553.0), head_len=34.0, head_h=12.0)


def paint_shadow(img: np.ndarray, cx: float, cy: float, r: float, dx: float = 0.7, strength: float = 0.75) -> np.ndarray:
    """Soft contact shadow on the ground, cast to the right (sun from camera-left)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (int(cx + dx * r), int(cy + 0.92 * r)), (int(1.5 * r), int(0.32 * r)), 0, 0, 360, 1.0, -1,
                cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.25 * r)[..., None]
    return np.clip(img.astype(np.float32) * (1 - strength * mask), 0, 255).astype(np.uint8)


def paint_club(img: np.ndarray, grip, heel, head_len: float, head_h: float) -> np.ndarray:
    ss = 4
    h, w = img.shape[:2]
    big = cv2.resize(img, (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    g = (int(grip[0] * ss), int(grip[1] * ss))
    e = (int(heel[0] * ss), int(heel[1] * ss))
    cv2.line(big, g, e, (82, 84, 90), int(4.2 * ss), cv2.LINE_AA)              # shaft, shaded aluminium
    off = (int(-0.9 * ss), int(-0.6 * ss))
    cv2.line(big, (g[0] + off[0], g[1] + off[1]), (e[0] + off[0], e[1] + off[1]), (150, 152, 158), int(1.1 * ss),
             cv2.LINE_AA)                                                      # sunlit edge (light from the left)
    head = np.array([[heel[0] - 2, heel[1] - head_h], [heel[0] + head_len, heel[1] - head_h * 0.55],
                     [heel[0] + head_len, heel[1] + 1], [heel[0] - 3, heel[1] + 2]], np.float32) * ss
    cv2.fillConvexPoly(big, head.astype(np.int32), (70, 72, 78), cv2.LINE_AA)    # iron head, darker steel
    cv2.line(big, tuple((head[0]).astype(int)), tuple((head[1]).astype(int)), (150, 152, 158), int(1.0 * ss),
             cv2.LINE_AA)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", choices=["drop", "golf"], default="drop")
    for k, v in DEFAULTS.items():
        if k != "light":
            ap.add_argument(f"--{k.replace('_', '-')}", dest=k, type=type(v), default=v)
    a = ap.parse_args(argv)
    if a.scene == "golf":   # golf preset unless overridden on the command line
        given = {x.split("=")[0].lstrip("-").replace("-", "_") for x in (argv or __import__("sys").argv[1:])}
        for k, v in GOLF.items():
            if k != "light" and k not in given:
                setattr(a, k, v)
    img = cv2.imread(a.src)
    if img is None:
        raise SystemExit(f"cannot read {a.src}")
    frame = fit_frame(img, focus_y=a.focus_y)
    if a.scene == "golf":
        frame = paint_club(frame, **CLUB)
        frame = paint_shadow(frame, a.cx, a.cy, a.r)
    frame = paint_ball(frame, a.cx, a.cy, a.r, DEFAULTS["light"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, frame)
    meta = {"px_per_meter": a.ppm, "px_per_meter_how": a.ppm_how, "ball_diameter_m": a.diameter,
            "ball_px": [a.cx, a.cy, a.r], "ball_size_check_ppm": round(2 * a.r / a.diameter, 1),
            "photo": a.src, "credit": a.credit, "focus_y": a.focus_y, "size": [frame.shape[1], frame.shape[0]]}
    side = Path(a.out).with_suffix(".json")
    side.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {a.out} {frame.shape[1]}x{frame.shape[0]} (ball r={a.r:.0f} px at {a.cx:.0f},{a.cy:.0f}) + {side.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
