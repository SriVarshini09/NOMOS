"""Build a real-photo starting frame: crop a public-domain photo to 1248x704 and paint in a shaded orange ball.

    python -m scripts.make_start_frame                      # Apollo 17 Moon Drop frame (defaults below)

The ball is lit to match the photo (sun from camera-left, as the astronaut's shadow shows), softened to the
photo's sharpness and given the photo's grain, so frame 0 already contains the ball PAN 2 must drop.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from backend.pan2_client import fit_frame

DEFAULTS = dict(src="data/start_images/moon_as17-134-20382.jpg", out="data/start_images/moon_drop_start.png",
                focus_y=0.62, cx=580.0, cy=396.0, r=25.0, light=(-0.62, -0.38, 0.69))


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k, v in DEFAULTS.items():
        if k != "light":
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args(argv)
    img = cv2.imread(a.src)
    if img is None:
        raise SystemExit(f"cannot read {a.src}")
    frame = paint_ball(fit_frame(img, focus_y=a.focus_y), a.cx, a.cy, a.r, DEFAULTS["light"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, frame)
    print(f"wrote {a.out} {frame.shape[1]}x{frame.shape[0]} (ball r={a.r:.0f} px at {a.cx:.0f},{a.cy:.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
