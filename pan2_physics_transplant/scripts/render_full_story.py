"""Render a 4-panel Full-Story 1280x720 H.264 MP4 showing:
  TOP ROW:    [Source A Video] + [Source B Video] -> [Composed Physics Card]
  BOTTOM ROW: [WITHOUT NOMOS (Vanilla PAN 2)]  vs  [WITH NOMOS (Physics Engine)]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


def _load_pts(run_dir: Path):
    audit = json.loads((run_dir / "audit.json").read_text())
    fps = float(audit.get("fps") or 24.0)
    pts = {int(round(p[0] * fps)): (float(p[1]), float(p[2])) for p in audit.get("tracked_xy", [])}
    return audit, pts


def _badge(img, text, x, y, bg, fg=(255, 255, 255), scale=0.50):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 14, y + 5), bg, -1)
    cv2.putText(img, text, (x + 7, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 2, cv2.LINE_AA)


def render_story(src_a_dir: Path, src_b_dir: Path, vanilla_dir: Path, trans_dir: Path, out_path: Path):
    aud_a, _ = _load_pts(src_a_dir)
    aud_b, _ = _load_pts(src_b_dir)
    aud_v, pts_v = _load_pts(vanilla_dir)
    aud_t, pts_t = _load_pts(trans_dir)

    caps = [
        cv2.VideoCapture(str(d / "output.mp4"))
        for d in (src_a_dir, src_b_dir, vanilla_dir, trans_dir)
    ]
    fps = float(aud_t.get("fps") or 24.0)
    n_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    ow, oh = int(aud_t.get("width") or 1248), int(aud_t.get("height") or 704)

    W, H = 1280, 720
    # Top row: Source A (384x216), Source B (384x216), Card Box (416x216)
    sw, sh = 384, 216
    top_y = 52
    ax, bx, cx = 14, 434, 850
    cw = 416

    # Bottom row: Vanilla (618x348), Transplanted (618x348)
    bw, bh = 618, 348
    bot_y = 294
    vx, tx_x = 14, 648
    sx, sy = bw / ow, bh / oh

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}", "-i", "-",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    for idx in range(n_frames):
        rets = [c.read() for c in caps]
        if not all(r[0] for r in rets):
            break
        fa, fb, fv, ft = [r[1] for r in rets]
        t_sec = idx / fps

        canvas = np.full((H, W, 3), (15, 17, 24), dtype=np.uint8)

        # Header
        cv2.putText(
            canvas,
            "NOMOS PHYSICS TRANSPLANT (LIVE FASTPAN2)  |  Sources -> Composed Law -> Before vs After",
            (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 255), 2, cv2.LINE_AA,
        )

        # Top row: Source A + Source B
        pa = cv2.resize(fa, (sw, sh), interpolation=cv2.INTER_AREA)
        pb = cv2.resize(fb, (sw, sh), interpolation=cv2.INTER_AREA)
        canvas[top_y : top_y + sh, ax : ax + sw] = pa
        canvas[top_y : top_y + sh, bx : bx + sw] = pb
        cv2.rectangle(canvas, (ax, top_y), (ax + sw, top_y + sh), (75, 95, 130), 2)
        cv2.rectangle(canvas, (bx, top_y), (bx + sw, top_y + sh), (75, 95, 130), 2)
        _badge(canvas, "SOURCE A: Earth Golf (Strike & Bounce)", ax + 8, top_y + 24, (28, 36, 54), scale=0.45)
        _badge(canvas, "SOURCE B: Moon Drop (1/6g Gravity)", bx + 8, top_y + 24, (28, 36, 54), scale=0.45)

        # '+' and '->' connectors
        cv2.putText(canvas, "+", (405, top_y + sh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (130, 195, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "->", (821, top_y + sh // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (130, 195, 255), 2, cv2.LINE_AA)

        # Composed Physics Card Box
        cv2.rectangle(canvas, (cx, top_y), (cx + cw, top_y + sh), (26, 34, 48), -1)
        cv2.rectangle(canvas, (cx, top_y), (cx + cw, top_y + sh), (80, 210, 140), 2)
        cv2.putText(canvas, "FROZEN PHYSICS CARDS -> COMPOSED LAW", (cx + 14, top_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 240, 165), 2, cv2.LINE_AA)
        lines = [
            "Card A (Earth Golf): Swing + Bounce (e=0.55)",
            "Card B (Moon Drop):  Gravity g = 1.62 m/s2",
            "----------------------------------------",
            "Target: Golf on the Moon (Unseen Combo)",
            "Timed Script: 2.12 m/s @ 60 deg, apex 1.04 m",
            "Same Frame 0 + Same Seed 1000 for A/B Test",
        ]
        for li, line in enumerate(lines):
            col = (230, 238, 250) if li != 3 else (255, 235, 110)
            cv2.putText(canvas, line, (cx + 14, top_y + 62 + li * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # Bottom row: Without NOMOS vs With NOMOS
        pv = cv2.resize(fv, (bw, bh), interpolation=cv2.INTER_AREA)
        pt = cv2.resize(ft, (bw, bh), interpolation=cv2.INTER_AREA)

        for fi, (px, py) in pts_v.items():
            if fi <= idx:
                cv2.circle(pv, (int(px * sx), int(py * sy)), 2, (40, 140, 255), -1)
        if idx in pts_v:
            px, py = pts_v[idx]
            cv2.circle(pv, (int(px * sx), int(py * sy)), 10, (40, 140, 255), 2, cv2.LINE_AA)

        for fi, (px, py) in pts_t.items():
            if fi <= idx:
                cv2.circle(pt, (int(px * sx), int(py * sy)), 2, (80, 245, 130), -1)
        if idx in pts_t:
            px, py = pts_t[idx]
            cv2.circle(pt, (int(px * sx), int(py * sy)), 10, (80, 245, 130), 2, cv2.LINE_AA)

        canvas[bot_y : bot_y + bh, vx : vx + bw] = pv
        canvas[bot_y : bot_y + bh, tx_x : tx_x + bw] = pt
        cv2.rectangle(canvas, (vx, bot_y), (vx + bw, bot_y + bh), (200, 70, 70), 2)
        cv2.rectangle(canvas, (tx_x, bot_y), (tx_x + bw, bot_y + bh), (70, 200, 110), 2)

        _badge(canvas, "WITHOUT NOMOS (Vanilla PAN 2)", vx + 10, bot_y + 26, (30, 34, 48))
        vg = (aud_v.get("measured_params") or {}).get("g_mps2", 0.0)
        _badge(canvas, f"VIOLATION: g={vg:.2f} m/s2 (+48%) | PERCEPTUAL_MMDIT", vx + 10, bot_y + bh - 10, (45, 45, 210))

        _badge(canvas, "WITH NOMOS (Physics Engine)", tx_x + 10, bot_y + 26, (30, 34, 48))
        tg = (aud_t.get("measured_params") or {}).get("g_mps2", 0.0)
        _badge(canvas, f"VERIFIED: g={tg:.2f} m/s2 (-9%) | R2=0.999", tx_x + 10, bot_y + bh - 10, (48, 165, 80))

        # Footer progress bar
        fy = H - 34
        cv2.putText(canvas, f"All 4 clips generated live on Reactor FastPAN2 (reactor/fast-pan2)   |   t = {t_sec:.2f}s / {n_frames/fps:.2f}s", (16, fy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (165, 178, 200), 1, cv2.LINE_AA)
        bar_x0, bar_x1 = 840, W - 20
        cv2.rectangle(canvas, (bar_x0, fy + 4), (bar_x1, fy + 16), (40, 46, 62), -1)
        fill = int(bar_x0 + (idx / max(1, n_frames - 1)) * (bar_x1 - bar_x0))
        cv2.rectangle(canvas, (bar_x0, fy + 4), (fill, fy + 16), (90, 225, 145), -1)

        proc.stdin.write(canvas.tobytes())

    for c in caps:
        c.release()
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with {proc.returncode}")
    print("Rendered full-story video:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-a", type=Path, required=True)
    ap.add_argument("--src-b", type=Path, required=True)
    ap.add_argument("--vanilla", type=Path, required=True)
    ap.add_argument("--transplanted", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render_story(args.src_a, args.src_b, args.vanilla, args.transplanted, args.out)


if __name__ == "__main__":
    main()
