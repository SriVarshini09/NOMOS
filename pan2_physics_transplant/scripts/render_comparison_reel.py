"""Render an ultra-legible 1280x720 H.264 split-screen MP4 comparing WITHOUT vs WITH NOMOS Physics Engine,
including tracked ball trajectories, expected-law cyan ghost ball, and a live synced physics curve.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import imageio_ffmpeg
import numpy as np


def _load_run(run_dir: Path):
    audit = json.loads((run_dir / "audit.json").read_text())
    pts = {int(round(p[0] * (audit.get("fps") or 24.0))): (float(p[1]), float(p[2])) for p in audit.get("tracked_xy", [])}
    return audit, pts


def _fit_flight_curve(pts: dict[int, tuple[float, float]], fps: float):
    """Fit quadratic y(t) and linear x(t) on the main flight segment for ghost-ball & curve plotting."""
    if len(pts) < 6:
        return None
    frames = sorted(pts.keys())
    ts = np.array([f / fps for f in frames], dtype=np.float64)
    xs = np.array([pts[f][0] for f in frames], dtype=np.float64)
    ys = np.array([pts[f][1] for f in frames], dtype=np.float64)
    # Use initial launch state from first 8 points
    k = min(10, len(ts))
    t0 = ts[0]
    dt = ts[:k] - t0
    cx = np.polyfit(dt, xs[:k], 1)
    cy = np.polyfit(dt, ys[:k], 2)
    return {
        "f0": frames[0],
        "f1": frames[-1],
        "t0": t0,
        "x0": float(cx[1]),
        "vx0": float(cx[0]),
        "y0": float(cy[2]),
        "vy0": float(cy[1]),
        "g_px": float(2.0 * cy[0]),
        "ts": ts,
        "xs": xs,
        "ys": ys,
    }


def _draw_badge(img: np.ndarray, text: str, x: int, y: int, bg_bgr: tuple[int, int, int], fg_bgr=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 18, y + 6), bg_bgr, -1)
    cv2.putText(img, text, (x + 9, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.56, fg_bgr, 2, cv2.LINE_AA)


def render_pair(
    vanilla_dir: Path,
    transplanted_dir: Path,
    out_path: Path,
    title: str,
    expected_label: str,
    user_prompt: str = "",
    slow_factor: float = 1.0,
) -> Path:
    v_audit, v_pts = _load_run(vanilla_dir)
    t_audit, t_pts = _load_run(transplanted_dir)

    cap_v = cv2.VideoCapture(str(vanilla_dir / "output.mp4"))
    cap_t = cv2.VideoCapture(str(transplanted_dir / "output.mp4"))
    fps = float(v_audit.get("fps") or 24.0)
    n_v = int(cap_v.get(cv2.CAP_PROP_FRAME_COUNT))
    n_t = int(cap_t.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(n_v, n_t)
    orig_w = int(v_audit.get("width") or 1248)
    orig_h = int(v_audit.get("height") or 704)

    # Output 1280x720: Top header 64px, two 620x350 panels (20px gap + 10px margins), bottom chart 266px
    W, H = 1280, 720
    pw, ph = 620, 350
    sx, sy = pw / orig_w, ph / orig_h
    top_y = 72
    lx, rx = 12, 648

    law_type = t_audit.get("law_type", "gravity")
    primary = t_audit.get("primary_param", "g_mps2")
    exp_val = (t_audit.get("expected_params") or {}).get(primary)
    ppm = float(t_audit.get("px_per_meter") or v_audit.get("px_per_meter") or 160.0)

    v_fit = _fit_flight_curve(v_pts, fps)
    t_fit = _fit_flight_curve(t_pts, fps)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_fps = fps / max(1.0, slow_factor)
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", f"{out_fps:.3f}", "-i", "-",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def _status_color(status: str):
        if status == "VERIFIED":
            return (52, 168, 83)
        if status == "VIOLATION":
            return (50, 50, 220)
        return (40, 145, 225)

    def _fmt_meas(audit):
        m = (audit.get("measured_params") or {}).get(primary)
        r2 = audit.get("fit_r2")
        if m is None:
            return f"{audit.get('status')} (no fit)"
        unit = "m/s2"
        sym = "g" if primary == "g_mps2" else "decel"
        if exp_val and exp_val != 0:
            signed_err = 100.0 * (m - exp_val) / abs(exp_val)
            err_s = f" ({signed_err:+.0f}%)"
        else:
            err_s = ""
        r2_s = f" | R2={r2:.3f}" if r2 is not None else ""
        return f"{sym}={m:.2f} {unit}{err_s}{r2_s}"

    for idx in range(n_frames):
        ok_v, fr_v = cap_v.read()
        ok_t, fr_t = cap_t.read()
        if not ok_v or not ok_t:
            break

        canvas = np.full((H, W, 3), (18, 20, 28), dtype=np.uint8)
        t_sec = idx / fps

        # Header
        cv2.putText(canvas, f"NOMOS PLUGIN  |  {title}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 248, 255), 2, cv2.LINE_AA)
        sub_txt = (
            f'SAME USER PROMPT: "{user_prompt}"   |   Target: {expected_label}   |   t = {t_sec:.2f}s'
            if user_prompt
            else f"Shared Frame 0 + Seed {t_audit.get('seed')}  |  Target: {expected_label}  |  t = {t_sec:.2f}s"
        )
        cv2.putText(canvas, sub_txt, (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 232, 130), 1, cv2.LINE_AA)

        # Resize panels
        pv = cv2.resize(fr_v, (pw, ph), interpolation=cv2.INTER_AREA)
        pt = cv2.resize(fr_t, (pw, ph), interpolation=cv2.INTER_AREA)

        # Draw tracked trajectory + ghost ball on Vanilla (left)
        for fi, (tx, ty) in v_pts.items():
            if fi <= idx:
                cv2.circle(pv, (int(tx * sx), int(ty * sy)), 2, (40, 140, 255), -1)
        if idx in v_pts:
            tx, ty = v_pts[idx]
            cv2.circle(pv, (int(tx * sx), int(ty * sy)), 10, (40, 140, 255), 2, cv2.LINE_AA)
        # Cyan ghost ball on Vanilla showing expected law from measured launch
        if law_type == "gravity" and v_fit and exp_val and idx >= v_fit["f0"]:
            dt = t_sec - v_fit["t0"]
            gx = v_fit["x0"] + v_fit["vx0"] * dt
            gy = v_fit["y0"] + v_fit["vy0"] * dt + 0.5 * (exp_val * ppm) * (dt ** 2)
            if 0 <= gx < orig_w and 0 <= gy < orig_h:
                cv2.circle(pv, (int(gx * sx), int(gy * sy)), 10, (255, 245, 0), 2, cv2.LINE_AA)

        # Draw tracked trajectory on Transplanted (right)
        for fi, (tx, ty) in t_pts.items():
            if fi <= idx:
                cv2.circle(pt, (int(tx * sx), int(ty * sy)), 2, (80, 245, 130), -1)
        if idx in t_pts:
            tx, ty = t_pts[idx]
            cv2.circle(pt, (int(tx * sx), int(ty * sy)), 10, (80, 245, 130), 2, cv2.LINE_AA)

        # Place panels + borders
        canvas[top_y : top_y + ph, lx : lx + pw] = pv
        canvas[top_y : top_y + ph, rx : rx + pw] = pt
        cv2.rectangle(canvas, (lx, top_y), (lx + pw, top_y + ph), (65, 72, 95), 2)
        cv2.rectangle(canvas, (rx, top_y), (rx + pw, top_y + ph), (65, 72, 95), 2)

        # Panel labels & status pills
        _draw_badge(canvas, "WITHOUT NOMOS (Direct -> PAN 2)", lx + 10, top_y + 28, (30, 34, 48))
        _draw_badge(canvas, f"{v_audit.get('status')}: {_fmt_meas(v_audit)}", lx + 10, top_y + ph - 12, _status_color(v_audit.get("status", "")))

        _draw_badge(canvas, "WITH NOMOS PLUGIN (Cards -> Solver -> PAN 2)", rx + 10, top_y + 28, (30, 34, 48))
        _draw_badge(canvas, f"{t_audit.get('status')}: {_fmt_meas(t_audit)}", rx + 10, top_y + ph - 12, _status_color(t_audit.get("status", "")))

        # Bottom live synced Physics Curve
        bx0, by0, bx1, by1 = 60, 462, W - 40, H - 36
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (26, 30, 42), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (70, 78, 100), 1)
        T_max = max(5.0, n_frames / fps)
        all_xs = [p[0] for p in list(v_pts.values()) + list(t_pts.values())]
        all_ys = [p[1] for p in list(v_pts.values()) + list(t_pts.values())]
        horiz_slide = (
            law_type != "gravity"
            and len(all_xs) >= 2
            and (max(all_xs) - min(all_xs)) > 1.8 * max(1.0, (max(all_ys) - min(all_ys)))
        )
        chart_title = (
            "LIVE MEASURED BALL HEIGHT vs TIME  (Orange = Without NOMOS | Green = With NOMOS | Cyan = Expected Law)"
            if law_type == "gravity"
            else (
                "LIVE MEASURED SLIDE DISTANCE vs TIME  (Orange = Without NOMOS | Green = With NOMOS)"
                if horiz_slide
                else "LIVE MEASURED OBJECT Y-POSITION vs TIME  (Orange = Without NOMOS | Green = With NOMOS)"
            )
        )
        cv2.putText(canvas, chart_title, (bx0, by0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 220, 238), 1, cv2.LINE_AA)
        x_origin = min(all_xs) if all_xs else 0.0
        y_ground = max(all_ys) if all_ys else float(orig_h - 60)

        def _val_m(pt):
            return (pt[0] - x_origin) / ppm if horiz_slide else (y_ground - pt[1]) / ppm

        h_max = max(1.5, max([_val_m(p) for p in list(v_pts.values()) + list(t_pts.values())] + [1.5]) * 1.15)

        def _px_pt(t_val: float, h_val: float):
            px = int(bx0 + (t_val / T_max) * (bx1 - bx0))
            py = int(by1 - (max(0.0, min(h_max, h_val)) / h_max) * (by1 - by0 - 16) - 8)
            return px, py

        # Grid & axes labels
        for sec in range(0, 6):
            gx, _ = _px_pt(float(sec), 0.0)
            cv2.line(canvas, (gx, by0), (gx, by1), (42, 47, 62), 1)
            cv2.putText(canvas, f"{sec}s", (gx - 8, by1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 160, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{h_max:.1f}m", (12, by0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 160, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, "0.0m", (16, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 160, 180), 1, cv2.LINE_AA)

        # Plot expected cyan parabola anchored to Transplanted launch
        if law_type == "gravity" and t_fit and exp_val:
            prev = None
            for k in range(0, 90):
                dt = k * 0.05
                tt = t_fit["t0"] + dt
                if tt > T_max:
                    break
                yy = t_fit["y0"] + t_fit["vy0"] * dt + 0.5 * (exp_val * ppm) * (dt ** 2)
                hh = (y_ground - yy) / ppm
                if hh < -0.05:
                    break
                p = _px_pt(tt, max(0.0, hh))
                if prev and k % 2 == 0:
                    cv2.line(canvas, prev, p, (255, 240, 0), 2, cv2.LINE_AA)
                prev = p

        # Plot Vanilla points (orange) & Transplanted points (green) up to current time
        for pts_dict, col in [(v_pts, (40, 140, 255)), (t_pts, (80, 245, 130))]:
            prev = None
            for fi in sorted(pts_dict.keys()):
                if fi > idx:
                    break
                hh = _val_m(pts_dict[fi])
                p = _px_pt(fi / fps, hh)
                if prev:
                    cv2.line(canvas, prev, p, col, 2, cv2.LINE_AA)
                prev = p
            if idx in pts_dict:
                p = _px_pt(t_sec, (y_ground - pts_dict[idx][1]) / ppm)
                cv2.circle(canvas, p, 6, col, -1, cv2.LINE_AA)

        # Playhead line
        cx_now, _ = _px_pt(t_sec, 0.0)
        cv2.line(canvas, (cx_now, by0), (cx_now, by1), (220, 225, 240), 1)

        proc.stdin.write(canvas.tobytes())

    cap_v.release()
    cap_t.release()
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit {proc.returncode}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vanilla", type=Path, required=True)
    ap.add_argument("--transplanted", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--user-prompt", default="")
    ap.add_argument("--slow", type=float, default=1.0)
    args = ap.parse_args()
    out = render_pair(args.vanilla, args.transplanted, args.out, args.title, args.expected, args.user_prompt, args.slow)
    print("Rendered comparison reel:", out)


if __name__ == "__main__":
    main()
