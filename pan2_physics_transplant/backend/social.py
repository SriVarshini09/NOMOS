"""One-click 20 s social clip (1280x720, 24 fps, H.264) for posting on X.

Timeline (480 frames):
  0-3 s    title + two Physics Cards slide in and compose into the target law
  3-13 s   split screen at 0.5x: vanilla PAN 2 (expected ghost arc + red tracked path) vs
           physics transplant (teal verified arc), measured-vs-expected and status badges
  13-20 s  Mystery Dome probe reveal (probe clip at 1x + "LAW IDENTIFIED" panel), or, without
           a mystery bundle, the split screen at 1x plus an end card.
Every frame carries a footer; mock-backend data is always tagged "SYNTHETIC (mock renderer)".
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import config
from .schemas import CompareBundle, MysteryBundle, PhysicsCard, RolloutAudit
from .video_io import read_frames, write_mp4

W, H, FPS = 1280, 720, 24
TOTAL_FRAMES = 480                      # exactly 20.0 s
INTRO_N = 3 * FPS                       # 0-3 s
SPLIT_N = 10 * FPS                      # 3-13 s (0.5x)
TAIL_N = TOTAL_FRAMES - INTRO_N - SPLIT_N   # 13-20 s
PROBE_N = 5 * FPS                       # mystery probe at 1x
PANEL_W, PANEL_H = 630, 355

# BGR colours
BG = (18, 13, 11)                       # #0b0d12
WHITE = (245, 245, 245)
MUTED = (165, 160, 155)
DIM = (110, 105, 100)
CYAN = (255, 230, 40)
RED = (60, 60, 240)
TEAL = (170, 230, 40)
GREEN = (90, 200, 60)
AMBER = (30, 180, 255)
GRAY = (140, 140, 140)
CARD_BG = (40, 32, 28)
CARD_EDGE = (90, 80, 72)

DUPLEX = cv2.FONT_HERSHEY_DUPLEX
SIMPLEX = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

STEPS = ("Load cached runs", "Render frames", "Encode MP4 (ffmpeg)")

PARAM_FMT = {
    "g_mps2": ("g", "{:.2f} m/s^2"),
    "restitution_e": ("e", "{:.2f}"),
    "launch_speed_mps": ("v", "{:.2f} m/s"),
    "launch_angle_deg": ("angle", "{:.1f} deg"),
    "roll_decel_mps2": ("roll", "{:.2f} m/s^2"),
    "decel_mps2": ("decel", "{:.2f} m/s^2"),
}
CARD_PARAM_ORDER = {
    "strike_bounce": ["launch_speed_mps", "launch_angle_deg", "restitution_e", "g_mps2"],
    "gravity": ["g_mps2", "restitution_e"],
    "friction": ["decel_mps2"],
}


# ------------------------------------------------------------------ text utils
def _ascii(text: str) -> str:
    """cv2 Hershey fonts are ASCII only. Keep '·' (drawn as a dot by _put)."""
    rep = {"→": "->", "²": "^2", "³": "^3", "—": "-", "–": "-", "°": " deg", "×": "x",
           "≈": "~", "±": "+/-", "’": "'", "‘": "'", "“": '"', "”": '"', "R²": "R^2"}
    for k, v in rep.items():
        text = text.replace(k, v)
    return "".join(c for c in text if c == "·" or ord(c) < 128)


def _seg_width(text: str, font, scale, thick) -> int:
    return cv2.getTextSize(text, font, scale, thick)[0][0]


def _text_size(text: str, scale: float, thick: int = 1, font=DUPLEX) -> tuple[int, int]:
    text = _ascii(text)
    parts = text.split("·")
    dot_w = max(6, int(18 * scale))
    w = sum(_seg_width(p, font, scale, thick) for p in parts) + dot_w * (len(parts) - 1)
    h = cv2.getTextSize("Ag", font, scale, thick)[0][1]
    return w, h


def _put(img, text, org, scale=0.7, color=WHITE, thick=1, font=DUPLEX, anchor="left", shadow=False):
    """Draw text; 'anchor' is left|center|right for org x. '·' is drawn as a small dot."""
    text = _ascii(text)
    w, h = _text_size(text, scale, thick, font)
    x, y = int(org[0]), int(org[1])
    if anchor == "center":
        x -= w // 2
    elif anchor == "right":
        x -= w
    dot_w = max(6, int(18 * scale))
    parts = text.split("·")
    for i, p in enumerate(parts):
        if p:
            if shadow:
                cv2.putText(img, p, (x + 1, y + 2), font, scale, (0, 0, 0), thick + 3, AA)
            cv2.putText(img, p, (x, y), font, scale, color, thick, AA)
            x += _seg_width(p, font, scale, thick)
        if i < len(parts) - 1:
            r = max(2, int(round(3 * scale)))
            cy = y - h // 2 + 1
            if shadow:
                cv2.circle(img, (x + dot_w // 2, cy), r + 1, (0, 0, 0), -1, AA)
            cv2.circle(img, (x + dot_w // 2, cy), r, color, -1, AA)
            x += dot_w
    return w


def _fit_scale(text, max_w, scale, thick=1, font=DUPLEX) -> float:
    w, _ = _text_size(text, scale, thick, font)
    return scale if w <= max_w else scale * max_w / max(w, 1)


def _blend_rect(img, x0, y0, x1, y1, color, alpha):
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(img.shape[1], int(x1)), min(img.shape[0], int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi.astype(np.float32) * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def _rounded(img, x0, y0, x1, y1, r, color, alpha=1.0, edge=None, edge_thick=2):
    """Filled rounded rectangle (optionally translucent) with an optional outline."""
    x0, y0, x1, y1, r = int(x0), int(y0), int(x1), int(y1), int(r)
    pad = edge_thick + 2
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
    if bx1 <= bx0 or by1 <= by0:
        return
    roi = img[by0:by1, bx0:bx1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    ox0, oy0, ox1, oy1 = x0 - bx0, y0 - by0, x1 - bx0, y1 - by0
    cv2.rectangle(mask, (ox0 + r, oy0), (ox1 - r, oy1), 255, -1)
    cv2.rectangle(mask, (ox0, oy0 + r), (ox1, oy1 - r), 255, -1)
    for cx, cy in ((ox0 + r, oy0 + r), (ox1 - r, oy0 + r), (ox0 + r, oy1 - r), (ox1 - r, oy1 - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, AA)
    a = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    roi[:] = (roi.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
    if edge is not None:
        e = edge
        cv2.line(roi, (ox0 + r, oy0), (ox1 - r, oy0), e, edge_thick, AA)
        cv2.line(roi, (ox0 + r, oy1), (ox1 - r, oy1), e, edge_thick, AA)
        cv2.line(roi, (ox0, oy0 + r), (ox0, oy1 - r), e, edge_thick, AA)
        cv2.line(roi, (ox1, oy0 + r), (ox1, oy1 - r), e, edge_thick, AA)
        cv2.ellipse(roi, (ox0 + r, oy0 + r), (r, r), 180, 0, 90, e, edge_thick, AA)
        cv2.ellipse(roi, (ox1 - r, oy0 + r), (r, r), 270, 0, 90, e, edge_thick, AA)
        cv2.ellipse(roi, (ox0 + r, oy1 - r), (r, r), 90, 0, 90, e, edge_thick, AA)
        cv2.ellipse(roi, (ox1 - r, oy1 - r), (r, r), 0, 0, 90, e, edge_thick, AA)


def _badge(img, text, cx, cy, color, scale=0.72):
    tw, th = _text_size(text, scale, 2)
    x0, x1 = cx - tw // 2 - 16, cx + tw // 2 + 16
    y0, y1 = cy - th // 2 - 11, cy + th // 2 + 11
    _rounded(img, x0, y0, x1, y1, 10, color, 0.92)
    _put(img, text, (cx, cy + th // 2), scale, WHITE, 2, anchor="center")
    return x0, y0, x1, y1


def _ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def _ease_in_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 3 * t * t - 2 * t * t * t


def _ramp(t, t0, t1) -> float:
    return min(max((t - t0) / max(t1 - t0, 1e-6), 0.0), 1.0)


# -------------------------------------------------------------- data helpers
def _fmt_param(key: str, val: float, sep: str = " ") -> str:
    name, fmt = PARAM_FMT.get(key, (key, "{:.2f}"))
    return f"{name}{sep}{fmt.format(val)}"


def _short_param(key: str) -> str:
    return {"g_mps2": "g", "decel_mps2": "decel", "restitution_e": "e"}.get(key, key)


def _unit(key: str) -> str:
    return PARAM_FMT.get(key, ("", "{:.2f}"))[1].replace("{:.2f}", "").replace("{:.1f}", "").strip()


def _card_lines(card: Optional[PhysicsCard], max_lines: int = 3) -> list[str]:
    if card is None:
        return ["(no card)"]
    order = CARD_PARAM_ORDER.get(card.law_type, [])
    keys = [k for k in order if k in card.params] + [k for k in card.params if k not in order]
    if card.law_type == "strike_bounce":   # source-world g is what gets replaced: show it last
        keys = [k for k in keys if k != "g_mps2"] + (["g_mps2"] if "g_mps2" in keys else [])
    return [_fmt_param(k, card.params[k]) for k in keys[:max_lines]]


def _status_badge(a: RolloutAudit) -> tuple[str, tuple]:
    if a.status == "VIOLATION":
        return ("EARTH-PRIOR DRIFT" if a.earth_prior_drift else "VIOLATION"), RED
    if a.status == "VERIFIED":
        return "VERIFIED", GREEN
    return "INCONCLUSIVE", GRAY


def _measured_line(a: RolloutAudit) -> str:
    p = a.primary_param
    name = _short_param(p)
    unit = _unit(p)
    meas = a.measured_params.get(p)
    exp = a.expected_params.get(p)
    m = f"{meas:.2f} {unit}".strip() if meas is not None else "n/a"
    s = f"Measured {name} = {m}"
    if exp is not None:
        s += f" · expected {exp:.2f}"
    return s


def _clip_path(run_id: Optional[str]) -> Path:
    return Path(config.RUNS_DIR) / str(run_id) / "output.mp4"


def _load_bundle(scenario_id: str):
    path = Path(config.BUNDLES_DIR) / scenario_id / "latest.json"
    if not path.exists():
        raise ValueError(f"No cached bundle for scenario '{scenario_id}' ({path}). Run the compare first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") == "mystery":
            return MysteryBundle.model_validate(data)
        return CompareBundle.model_validate(data)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Cached bundle for '{scenario_id}' is unreadable: {exc}") from exc


def _load_clip(audit: Optional[RolloutAudit], what: str) -> list[np.ndarray]:
    if audit is None:
        raise ValueError(f"Bundle has no {what} rollout; re-run the comparison.")
    p = _clip_path(audit.run_id)
    if not p.exists():
        raise ValueError(f"Missing {what} clip: {p}")
    frames, _ = read_frames(p)
    if not frames:
        raise ValueError(f"Could not read {what} clip: {p}")
    return frames


def _scenario_text(scenario_id: str, bundle) -> tuple[str, str]:
    """(tagline, target title)."""
    tagline, title = "", ""
    try:
        from .scenarios import get_scenario

        sc = get_scenario(scenario_id)
        tagline, title = sc.tagline, sc.target.title
    except Exception:  # noqa: BLE001
        pass
    if isinstance(bundle, MysteryBundle):
        a, b = bundle.strike_card, bundle.probe_card
    else:
        a, b = bundle.card_a, bundle.card_b
    if not title:
        title = scenario_id.replace("_", " ").title()
    if not tagline:
        tagline = f"{a.name if a else 'Card A'} + {b.name if b else 'Card B'} -> {title}"
    return _ascii(tagline), _ascii(title)


# ---------------------------------------------------------------- video panel
class _Panel:
    """A clip resized to fit a box, with audit coordinates mapped into the box."""

    def __init__(self, frames: list[np.ndarray], audit: RolloutAudit, box_w: int, box_h: int):
        fh, fw = frames[0].shape[:2]
        s = min(box_w / fw, box_h / fh)
        self.cw, self.ch = int(round(fw * s)), int(round(fh * s))
        self.ox, self.oy = (box_w - self.cw) // 2, (box_h - self.ch) // 2
        self.box_w, self.box_h = box_w, box_h
        self.frames = [cv2.resize(f, (self.cw, self.ch), interpolation=cv2.INTER_AREA) for f in frames]
        self.src_fps = float(audit.fps or 24.0)
        self.audit = audit
        aw, ah = (audit.width or fw), (audit.height or fh)
        self.sx, self.sy = self.cw / aw, self.ch / ah
        self.tracked = np.array([p[:3] for p in audit.tracked_xy if len(p) >= 3], np.float64).reshape(-1, 3)
        self.expected = np.array([p[:3] for p in audit.expected_xy if len(p) >= 3], np.float64).reshape(-1, 3)

    @property
    def duration(self) -> float:
        return len(self.frames) / self.src_fps

    def frame_at(self, t: float) -> np.ndarray:
        """Box-sized frame at source time t (linear blend of neighbouring frames)."""
        fi = min(max(t * self.src_fps, 0.0), len(self.frames) - 1)
        i0 = int(math.floor(fi))
        i1 = min(i0 + 1, len(self.frames) - 1)
        w = fi - i0
        if w < 0.05 or i0 == i1:
            img = self.frames[i0]
        elif w > 0.95:
            img = self.frames[i1]
        else:
            img = cv2.addWeighted(self.frames[i0], 1 - w, self.frames[i1], w, 0)
        if self.cw == self.box_w and self.ch == self.box_h:
            return img.copy()
        out = np.zeros((self.box_h, self.box_w, 3), np.uint8)
        out[self.oy:self.oy + self.ch, self.ox:self.ox + self.cw] = img
        return out

    def map(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x * self.sx, self.oy + y * self.sy

    def pts(self, arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return np.zeros((0, 2), np.int32)
        xy = np.stack([self.ox + arr[:, 1] * self.sx, self.oy + arr[:, 2] * self.sy], 1)
        return np.round(xy * 16).astype(np.int32)   # shift=4 sub-pixel

    @staticmethod
    def interp(arr: np.ndarray, t: float, clamp: bool = False) -> Optional[tuple[float, float]]:
        if len(arr) == 0:
            return None
        ts = arr[:, 0]
        if not clamp and (t < ts[0] or t > ts[-1]):
            return None
        t = min(max(t, ts[0]), ts[-1])
        return float(np.interp(t, ts, arr[:, 1])), float(np.interp(t, ts, arr[:, 2]))

    def tracked_until(self, t: float) -> list[np.ndarray]:
        """Tracked polyline segments up to time t (split at detection gaps)."""
        if len(self.tracked) == 0:
            return []
        sel = self.tracked[self.tracked[:, 0] <= t + 1e-6]
        if len(sel) == 0:
            return []
        gaps = np.where(np.diff(sel[:, 0]) > 3.5 / self.src_fps)[0]
        segs = np.split(sel, gaps + 1)
        return [s for s in segs if len(s) >= 1]


def _glow_polyline(img, segs_px: list[np.ndarray], color, core=2, glow=9):
    if not segs_px:
        return
    over = img.copy()
    for s in segs_px:
        if len(s) >= 2:
            cv2.polylines(over, [s.reshape(-1, 1, 2)], False, color, glow, AA, shift=4)
    cv2.addWeighted(over, 0.35, img, 0.65, 0, dst=img)
    for s in segs_px:
        if len(s) >= 2:
            cv2.polylines(img, [s.reshape(-1, 1, 2)], False, color, core, AA, shift=4)
            cv2.polylines(img, [s.reshape(-1, 1, 2)], False, WHITE, 1, AA, shift=4)


def _dashed_polyline(img, pts16: np.ndarray, color, thick=2, dash=9.0, gap=6.0):
    """Dashed polyline; pts16 are shift-4 fixed-point points."""
    if len(pts16) < 2:
        return
    p = pts16.astype(np.float64) / 16.0
    on, left = True, dash
    for a, b in zip(p[:-1], p[1:]):
        seg = b - a
        L = float(np.hypot(*seg))
        pos = 0.0
        while L > 1e-6 and pos < L:
            step = min(left, L - pos)
            if on:
                q0 = a + seg * (pos / L)
                q1 = a + seg * ((pos + step) / L)
                cv2.line(img, tuple(np.round(q0 * 16).astype(int)), tuple(np.round(q1 * 16).astype(int)),
                         color, thick, AA, shift=4)
            pos += step
            left -= step
            if left <= 1e-6:
                on = not on
                left = dash if on else gap


def _label_spot(panel: "_Panel", vx: float, vy: float, r: int, tw: int, th: int) -> tuple[int, int]:
    """Place a label near (vx, vy) where it covers the fewest path points (tracked + expected)."""
    pts = []
    for arr in (panel.tracked, panel.expected):
        if len(arr):
            pts.append(np.stack([panel.ox + arr[:, 1] * panel.sx, panel.oy + arr[:, 2] * panel.sy], 1))
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    cands = [(vx - tw / 2, vy + r + 12 + th), (vx - tw / 2, vy - r - 14), (vx + r + 12, vy + th / 2),
             (vx - r - 12 - tw, vy + th / 2), (vx - tw / 2, vy + r + 44 + th), (vx - tw / 2, vy - r - 46)]
    best, best_cost = None, None
    for i, (lx, ly) in enumerate(cands):
        lx = min(max(lx, 8), panel.box_w - tw - 8)
        ly = min(max(ly, th + 12), panel.box_h - 10)
        x0, y0, x1, y1 = lx - 8, ly - th - 10, lx + tw + 8, ly + 10
        inside = int(np.sum((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)))
        ring = (vx + r >= x0 and vx - r <= x1 and vy + r >= y0 and vy - r <= y1)
        cost = inside + (1000 if ring else 0) + i * 0.5
        if best_cost is None or cost < best_cost:
            best, best_cost = (int(lx), int(ly)), cost
    return best


def _render_panel(panel: _Panel, t: float, kind: str) -> np.ndarray:
    """kind: 'vanilla' (ghost + red path + first violation) or 'transplant' (teal verified arc)."""
    img = panel.frame_at(t)
    a = panel.audit
    exp_px = panel.pts(panel.expected)
    if kind == "vanilla":
        _dashed_polyline(img, exp_px, CYAN, 2)
        ghost = panel.interp(panel.expected, t)
        if ghost is not None:
            gx, gy = panel.map(*ghost)
            over = img.copy()
            cv2.circle(over, (int(gx), int(gy)), 8, CYAN, -1, AA)
            cv2.addWeighted(over, 0.45, img, 0.55, 0, dst=img)
            cv2.circle(img, (int(gx), int(gy)), 8, CYAN, 1, AA)
        segs = [panel.pts(s) for s in panel.tracked_until(t)]
        _glow_polyline(img, segs, RED)
        cur = panel.interp(panel.tracked, t)
        if cur is not None and segs:
            cx, cy = panel.map(*cur)
            cv2.circle(img, (int(cx), int(cy)), 5, RED, -1, AA)
            cv2.circle(img, (int(cx), int(cy)), 5, WHITE, 1, AA)
            if ghost is not None and a.first_violation_s is not None and t >= a.first_violation_s:
                gx, gy = panel.map(*ghost)
                _dashed_polyline(img, np.round(np.array([[cx, cy], [gx, gy]]) * 16).astype(np.int32),
                                 (200, 200, 255), 1, 4, 4)
        fv = a.first_violation_s
        if fv is not None and t >= fv:
            p = panel.interp(panel.tracked, fv, clamp=True)
            if p is not None:
                vx, vy = panel.map(*p)
                dt = t - fv
                pulse = 0.5 + 0.5 * math.cos(dt * 2 * math.pi * 1.5)
                r = int(13 + 5 * pulse) if dt < 2.0 else 14
                cv2.circle(img, (int(vx), int(vy)), r, RED, 3 if pulse > 0.4 or dt >= 2.0 else 2, AA)
                cv2.circle(img, (int(vx), int(vy)), r + 3, WHITE, 1, AA)
                label = f"first violation t={fv:.2f} s"
                tw, th = _text_size(label, 0.5, 1)
                lx, ly = _label_spot(panel, vx, vy, r, tw, th)
                _blend_rect(img, lx - 5, ly - th - 6, lx + tw + 5, ly + 6, (0, 0, 0), 0.6)
                _put(img, label, (lx, ly), 0.5, (150, 150, 255), 1)
    else:
        _dashed_polyline(img, exp_px, CYAN, 1, 6, 6)
        segs = [panel.pts(s) for s in panel.tracked_until(t)]
        _glow_polyline(img, segs, TEAL)
        cur = panel.interp(panel.tracked, t)
        if cur is not None and segs:
            cx, cy = panel.map(*cur)
            cv2.circle(img, (int(cx), int(cy)), 5, TEAL, -1, AA)
            cv2.circle(img, (int(cx), int(cy)), 5, WHITE, 1, AA)
    # clip-time stamp
    stamp = f"t = {t:.2f} s"
    tw, th = _text_size(stamp, 0.5, 1)
    _blend_rect(img, panel.box_w - tw - 18, 8, panel.box_w - 6, 14 + th + 8, (0, 0, 0), 0.55)
    _put(img, stamp, (panel.box_w - 12, 14 + th), 0.5, WHITE, 1, anchor="right")
    return img


# ------------------------------------------------------------------- scenes
def _canvas() -> np.ndarray:
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    return img


def _footer(img, mock: bool):
    _put(img, "PAN 2 Build Day · Physics Transplant Console", (18, H - 14), 0.48, MUTED, 1)
    if mock:
        _badge(img, "SYNTHETIC (mock renderer)", W - 140, H - 20, AMBER, 0.48)


def _draw_card(img, x, y, w, h, card: Optional[PhysicsCard], tag: str, alpha: float = 1.0):
    _rounded(img, x, y, x + w, y + h, 16, CARD_BG, 0.96 * alpha, edge=CARD_EDGE)
    _put(img, f"PHYSICS CARD {tag}", (x + 20, y + 32), 0.5, AMBER, 1)
    world = (card.source_world.upper() if card else "")
    if world:
        _put(img, f"from {world}", (x + w - 20, y + 32), 0.5, MUTED, 1, anchor="right")
    name = card.name if card else "(missing)"
    sc = _fit_scale(name, w - 40, 0.9, 2)
    _put(img, name, (x + 20, y + 72), sc, WHITE, 2)
    cv2.line(img, (x + 20, y + 88), (x + w - 20, y + 88), CARD_EDGE, 1, AA)
    for i, line in enumerate(_card_lines(card)):
        _put(img, line, (x + 24, y + 120 + i * 30), 0.66, (230, 220, 200), 1)


def _intro_frame(k: int, bundle, tagline: str, title: str, mock: bool) -> np.ndarray:
    t = k / FPS
    img = _canvas()
    a_title = _ease_out(_ramp(t, 0.0, 0.45))
    if a_title > 0:
        layer = _canvas()
        _put(layer, "PHYSICS TRANSPLANT", (W // 2, 92), 1.9, WHITE, 3, anchor="center")
        sc = _fit_scale(tagline, W - 120, 0.85, 1)
        _put(layer, tagline, (W // 2, 140), sc, CYAN, 1, anchor="center")
        cv2.addWeighted(layer, a_title, img, 1 - a_title, 0, dst=img)

    if isinstance(bundle, MysteryBundle):
        ca, cb = bundle.strike_card, bundle.probe_card
    else:
        ca, cb = bundle.card_a, bundle.card_b
    cw, ch = 400, 200
    cy = 190
    xa_end, xb_end = W // 2 - 40 - cw, W // 2 + 40
    pa = _ease_out(_ramp(t, 0.35, 1.25))
    pb = _ease_out(_ramp(t, 0.45, 1.35))
    xa = int(-cw - 20 + (xa_end + cw + 20) * pa)
    xb = int(W + 20 + (xb_end - W - 20) * pb)
    if pa > 0:
        _draw_card(img, xa, cy, cw, ch, ca, "A")
    if pb > 0:
        _draw_card(img, xb, cy, cw, ch, cb, "B")
    plus = _ease_out(_ramp(t, 1.25, 1.5))
    if plus > 0:
        col = tuple(int(c * plus) for c in WHITE)
        _put(img, "+", (W // 2, cy + ch // 2 + 18), 1.6, col, 3, anchor="center")

    # arrow + composed law
    arr = _ease_in_out(_ramp(t, 1.45, 1.8))
    if arr > 0:
        y0, y1 = cy + ch + 12, cy + ch + 12 + int(58 * arr)
        if arr > 0.5:
            cv2.arrowedLine(img, (W // 2, y0), (W // 2, y1), CYAN, 3, AA, tipLength=0.3)
        else:
            cv2.line(img, (W // 2, y0), (W // 2, y1), CYAN, 3, AA)
    box = _ease_out(_ramp(t, 1.7, 2.25))
    if box > 0:
        exp = bundle.composed.expected_params if bundle.composed else {}
        if not exp and bundle.transplanted is not None:
            exp = bundle.transplanted.expected_params
        prim = (bundle.composed.primary_param if bundle.composed else None) or next(iter(exp), None)
        law = title
        if prim and prim in exp:
            law = f"{title} · {_fmt_param(prim, exp[prim], ' = ')}"
        bw = int(min(max(_text_size(law, 0.95, 2)[0] + 80, 560), W - 80) * (0.85 + 0.15 * box))
        bh = int(108 * (0.85 + 0.15 * box))
        bx, by = W // 2 - bw // 2, 482 + int(12 * (1 - box))
        layer = img.copy()
        _rounded(layer, bx, by, bx + bw, by + bh, 18, (60, 48, 14), 0.97, edge=CYAN, edge_thick=2)
        _put(layer, "COMPOSED LAW", (W // 2, by + 36), 0.62, CYAN, 1, anchor="center")
        sc = _fit_scale(law, bw - 50, 0.95, 2)
        _put(layer, law, (W // 2, by + 82), sc, WHITE, 2, anchor="center")
        cv2.addWeighted(layer, box, img, 1 - box, 0, dst=img)
    hint = _ease_out(_ramp(t, 2.4, 2.8))
    if hint > 0:
        col = tuple(int(c * hint) for c in MUTED)
        _put(img, "Same scene, same seed: does PAN 2 obey it?", (W // 2, 640), 0.62, col, 1, anchor="center")
    _footer(img, mock)
    return img


LEFT_X, RIGHT_X, PANEL_Y = 6, W - 6 - PANEL_W, 118


def _split_frame(van: _Panel, tra: _Panel, t: float, speed_label: str, title: str, mock: bool) -> np.ndarray:
    img = _canvas()
    head = f"{title} · matched seed {van.audit.seed} · {speed_label}"
    _put(img, head, (W // 2, 46), _fit_scale(head, W - 60, 0.9, 2), WHITE, 2, anchor="center")
    exp_note = ""
    va = van.audit
    if va.primary_param in va.expected_params:
        exp_note = f"Expected law: {_fmt_param(va.primary_param, va.expected_params[va.primary_param], ' = ')}"
    if exp_note:
        _put(img, exp_note, (W // 2, 80), 0.6, CYAN, 1, anchor="center")
    for panel, x, label, kind, col in ((van, LEFT_X, "VANILLA PAN 2", "vanilla", RED),
                                       (tra, RIGHT_X, "PHYSICS TRANSPLANT", "transplant", TEAL)):
        cv2.rectangle(img, (x - 2, PANEL_Y - 2), (x + PANEL_W + 1, PANEL_Y + PANEL_H + 1), col, 2, AA)
        img[PANEL_Y:PANEL_Y + PANEL_H, x:x + PANEL_W] = _render_panel(panel, t, kind)
        # label tab on top-left of the panel
        tw, th = _text_size(label, 0.62, 2)
        _rounded(img, x + 10, PANEL_Y + 10, x + 10 + tw + 24, PANEL_Y + 10 + th + 18, 8, col, 0.9)
        _put(img, label, (x + 22, PANEL_Y + 19 + th), 0.62, WHITE, 2)
        a = panel.audit
        cxm = x + PANEL_W // 2
        line = _measured_line(a)
        _put(img, line, (cxm, PANEL_Y + PANEL_H + 40), _fit_scale(line, PANEL_W - 20, 0.72, 1), WHITE, 1,
             anchor="center")
        btxt, bcol = _status_badge(a)
        if a.physics_error_pct is not None and a.status != "INCONCLUSIVE":
            btxt += f"  ({a.physics_error_pct:+.0f}%)" if a.status == "VIOLATION" else f"  ({abs(a.physics_error_pct):.1f}% err)"
        _badge(img, btxt, cxm, PANEL_Y + PANEL_H + 84, bcol, 0.7)
        if kind == "vanilla" and a.fault_source not in ("NONE", "TRACKING"):
            fault = {"PERCEPTUAL_MMDIT": "fault: renderer ignored the plan (MMDiT)",
                     "CONCEPTUAL_LLM": "fault: planner chose the wrong physics (LLM)"}.get(a.fault_source, "")
            if fault:
                _put(img, fault, (cxm, PANEL_Y + PANEL_H + 130), 0.5, MUTED, 1, anchor="center")
    # legend
    ly = 630
    x = 300
    _dashed_polyline(img, np.array([[x * 16, ly * 16], [(x + 40) * 16, ly * 16]], np.int32), CYAN, 2)
    x += 50
    x += _put(img, "expected law (ghost)", (x, ly + 6), 0.5, MUTED, 1) + 30
    cv2.line(img, (x, ly), (x + 40, ly), RED, 3, AA)
    x += 50
    x += _put(img, "PAN 2 tracked", (x, ly + 6), 0.5, MUTED, 1) + 30
    cv2.line(img, (x, ly), (x + 40, ly), TEAL, 3, AA)
    x += 50
    _put(img, "verified arc", (x, ly + 6), 0.5, MUTED, 1)
    _footer(img, mock)
    return img


def _probe_frame(panel: _Panel, t: float, mbundle: MysteryBundle, mock: bool) -> np.ndarray:
    img = _canvas()
    head = "MYSTERY DOME - AMBIGUOUS, PROBE REQUIRED"
    _put(img, head, (W // 2, 50), _fit_scale(head, W - 80, 1.1, 2), AMBER, 2, anchor="center")
    sub = "No sky, no horizon, no Physics Card for this world. Drop something first."
    _put(img, sub, (W // 2, 84), 0.6, MUTED, 1, anchor="center")
    x0, y0 = (W - panel.box_w) // 2, 102
    frame = panel.frame_at(t)
    segs = [panel.pts(s) for s in panel.tracked_until(t)]
    _glow_polyline(frame, segs, AMBER, 2, 11)
    cur = panel.interp(panel.tracked, t)
    if cur is not None and segs:
        cx, cy = panel.map(*cur)
        cv2.circle(frame, (int(cx), int(cy)), 7, AMBER, -1, AA)
        cv2.circle(frame, (int(cx), int(cy)), 7, WHITE, 1, AA)
    cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + panel.box_w + 1, y0 + panel.box_h + 1), AMBER, 2, AA)
    img[y0:y0 + panel.box_h, x0:x0 + panel.box_w] = frame
    tw, th = _text_size("DROP PROBE · 1x", 0.62, 2)
    _rounded(img, x0 + 10, y0 + 10, x0 + 34 + tw, y0 + 28 + th, 8, AMBER, 0.9)
    _put(img, "DROP PROBE · 1x", (x0 + 22, y0 + 19 + th), 0.62, (20, 20, 20), 2)
    stamp = f"t = {t:.2f} s"
    tw, th = _text_size(stamp, 0.55, 1)
    _blend_rect(img, x0 + panel.box_w - tw - 24, y0 + 10, x0 + panel.box_w - 10, y0 + 24 + th, (0, 0, 0), 0.55)
    _put(img, stamp, (x0 + panel.box_w - 16, y0 + 17 + th), 0.55, WHITE, 1, anchor="right")
    a = panel.audit
    g = a.measured_params.get(a.primary_param)
    # measured value appears once the drop has been tracked for a while
    tracked_end = 2.2
    if len(panel.tracked):
        moving = np.where(np.abs(np.diff(panel.tracked[:, 2])) > 0.6)[0]
        if len(moving):
            tracked_end = float(panel.tracked[min(moving[-1] + 1, len(panel.tracked) - 1), 0])
            tracked_end = min(tracked_end, 3.2)
    if g is not None and t >= tracked_end:
        txt = f"Tracker fit: {_fmt_param(a.primary_param, g, ' = ')}  (R^2 {a.fit_r2 or 0:.3f})"
        _put(img, txt, (W // 2, y0 + panel.box_h + 40), 0.72, WHITE, 1, anchor="center")
    _footer(img, mock)
    return img


def _reveal_frame(k: int, bg: np.ndarray, mbundle: MysteryBundle, mock: bool) -> np.ndarray:
    t = k / FPS
    img = bg.copy()
    pc = mbundle.probe_card
    a = _ease_out(_ramp(t, 0.0, 0.35))
    bw, bh = 820, 262
    bx, by = (W - bw) // 2, 150 + int(20 * (1 - a))
    layer = img.copy()
    _rounded(layer, bx, by, bx + bw, by + bh, 22, (30, 40, 20), 0.96, edge=GREEN, edge_thick=3)
    _put(layer, "LAW IDENTIFIED", (W // 2, by + 70), 1.3, GREEN, 3, anchor="center")
    if pc is not None and "g_mps2" in pc.params:
        law = _fmt_param("g_mps2", pc.params["g_mps2"], " = ")
    elif pc is not None and pc.params:
        k0 = next(iter(pc.params))
        law = _fmt_param(k0, pc.params[k0], " = ")
    else:
        law = "(no probe card)"
    _put(layer, law, (W // 2, by + 160), 1.9, WHITE, 3, anchor="center")
    if pc is not None:
        info = f"{pc.name} · frozen from the drop probe · R^2 {pc.confidence_r2:.3f}"
        _put(layer, info, (W // 2, by + 220), _fit_scale(info, bw - 60, 0.62, 1), MUTED, 1, anchor="center")
    cv2.addWeighted(layer, a, img, 1 - a, 0, dst=img)
    b = _ease_out(_ramp(t, 0.6, 1.0))
    if b > 0:
        tr = mbundle.transplanted
        st = tr.status if tr is not None else "not run"
        col = GREEN if st == "VERIFIED" else (RED if st == "VIOLATION" else GRAY)
        line = f"Chained shot -> {st}"
        layer = img.copy()
        _put(layer, line, (W // 2, 505), 1.15, col, 2, anchor="center")
        if tr is not None and tr.primary_param in tr.measured_params:
            m = _measured_line(tr)
            _put(layer, m, (W // 2, 550), 0.65, WHITE, 1, anchor="center")
        cv2.addWeighted(layer, b, img, 1 - b, 0, dst=img)
    _footer(img, mock)
    return img


def _end_frame(k: int, bundle, mock: bool) -> np.ndarray:
    t = k / FPS
    img = _canvas()
    a = _ease_out(_ramp(t, 0.0, 0.4))
    layer = img.copy()
    _put(layer, "PHYSICS TRANSPLANT", (W // 2, 150), 1.6, WHITE, 3, anchor="center")
    _put(layer, f"Vanilla vs Physics Transplant · matched seed {bundle.seed}", (W // 2, 250), 0.95, CYAN, 2,
         anchor="center")
    yy = 335
    for audit, name, ncol in ((bundle.vanilla, "VANILLA PAN 2", RED), (bundle.transplanted, "PHYSICS TRANSPLANT", TEAL)):
        if audit is None:
            continue
        btxt, bcol = _status_badge(audit)
        line = _measured_line(audit)
        nw = _text_size(name, 0.66, 2)[0]
        lw = _text_size(line, 0.66, 1)[0]
        bw = _text_size(btxt, 0.62, 2)[0] + 32
        x = W // 2 - (nw + 24 + lw + 28 + bw) // 2
        _put(layer, name, (x, yy + 9), 0.66, ncol, 2)
        _put(layer, line, (x + nw + 24, yy + 9), 0.66, WHITE, 1)
        _badge(layer, btxt, x + nw + 24 + lw + 28 + bw // 2, yy, bcol, 0.62)
        yy += 64
    note = _ascii(bundle.pair_note or "")
    if note:
        _put(layer, note, (W // 2, 500), _fit_scale(note, W - 120, 0.75, 1), MUTED, 1, anchor="center")
    cv2.addWeighted(layer, a, img, 1 - a, 0, dst=img)
    _footer(img, mock)
    return img


def _dim_blur(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    big = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(big, 0.2, np.full_like(big, BG), 0.8, 0)


# --------------------------------------------------------------------- API
def export_social_clip(scenario_id: str = "lunar_golf", include_mystery: bool = True,
                       out_path: str | None = None,
                       progress: Optional[Callable[[str, str, str], None]] = None) -> dict:
    """Render the 20 s X/Twitter clip from cached bundles. See module docstring for the timeline."""

    def prog(step: str, status: str, detail: str = "") -> None:
        if progress is not None:
            try:
                progress(step, status, detail)
            except Exception:  # noqa: BLE001
                pass

    prog(STEPS[0], "running", f"bundle {scenario_id}")
    try:
        bundle = _load_bundle(scenario_id)
        van_frames = _load_clip(bundle.vanilla, "vanilla")
        tra_frames = _load_clip(bundle.transplanted, "transplanted")
        mbundle: Optional[MysteryBundle] = None
        probe_frames: list[np.ndarray] = []
        if include_mystery:
            if isinstance(bundle, MysteryBundle):
                mbundle = bundle
            else:
                mpath = Path(config.BUNDLES_DIR) / "mystery_dome" / "latest.json"
                if mpath.exists():
                    try:
                        mb = _load_bundle("mystery_dome")
                        mbundle = mb if isinstance(mb, MysteryBundle) else None
                    except ValueError:
                        mbundle = None
            if mbundle is not None and mbundle.probe is not None:
                try:
                    probe_frames = _load_clip(mbundle.probe, "mystery probe")
                except ValueError:
                    probe_frames = []
            if not probe_frames:
                mbundle = None
    except ValueError as exc:
        prog(STEPS[0], "error", str(exc))
        raise
    tagline, title = _scenario_text(scenario_id, bundle)
    mock_main = bundle.backend == "mock"
    mock_tail = mock_main or (mbundle is not None and mbundle.backend == "mock")
    prog(STEPS[0], "done", f"vanilla {len(van_frames)} + transplanted {len(tra_frames)} frames"
         + (f" + probe {len(probe_frames)}" if probe_frames else ""))

    prog(STEPS[1], "running", f"{TOTAL_FRAMES} frames @ {W}x{H}")
    van = _Panel(van_frames, bundle.vanilla, PANEL_W, PANEL_H)
    tra = _Panel(tra_frames, bundle.transplanted, PANEL_W, PANEL_H)
    del van_frames, tra_frames
    count = {"n": 0}

    def gen():
        nonlocal probe_frames
        for k in range(INTRO_N):
            yield (_intro_frame(k, bundle, tagline, title, mock_main))
        clip_len = min(van.duration, tra.duration)
        for k in range(SPLIT_N):
            t = min((k / FPS) * 0.5, clip_len - 1e-3)
            yield (_split_frame(van, tra, t, "0.5x slow motion", title, mock_main))
        if mbundle is not None:
            ph, pw = probe_frames[0].shape[:2]
            probe = _Panel(probe_frames, mbundle.probe, 912, int(round(912 * ph / pw)))
            del probe_frames
            for k in range(PROBE_N):
                t = min(k / FPS, probe.duration - 1e-3)
                yield (_probe_frame(probe, t, mbundle, mock_tail))
            bg = _dim_blur(probe.frame_at(probe.duration - 1e-3))
            bg_full = np.empty((H, W, 3), np.uint8)
            bg_full[:] = BG
            bg_full[:] = cv2.resize(bg, (W, H))
            for k in range(TAIL_N - PROBE_N):
                yield (_reveal_frame(k, bg_full, mbundle, mock_tail))
        else:
            n1 = TAIL_N - 2 * FPS
            for k in range(n1):
                t = min(k / FPS, clip_len - 1e-3)
                yield (_split_frame(van, tra, t, "1x real time", title, mock_main))
            for k in range(TAIL_N - n1):
                yield (_end_frame(k, bundle, mock_main))

    if out_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = Path(config.DATA_DIR) / "exports" / f"x_clip_{scenario_id}_{stamp}.mp4"
    else:
        out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prog(STEPS[2], "running", f"streaming frames into ffmpeg -> {out.name}")

    def counted():
        for f in gen():
            count["n"] += 1
            yield f

    try:
        codec = write_mp4(counted(), out, fps=FPS)  # rendered + encoded one frame at a time
    except Exception as exc:  # noqa: BLE001
        prog(STEPS[2], "error", str(exc))
        prog(STEPS[1], "error", "aborted")
        raise
    if count["n"] != TOTAL_FRAMES:
        raise RuntimeError(f"rendered {count['n']} frames, expected {TOTAL_FRAMES}")
    prog(STEPS[1], "done", f"{count['n']} frames")
    if not out.exists():
        prog(STEPS[2], "error", "encoder produced no file")
        raise RuntimeError(f"MP4 encode failed: {out}")
    prog(STEPS[2], "done", f"{codec}, {out.stat().st_size / 1e6:.1f} MB")
    return {
        "path": str(out.resolve()),
        "url": f"/exports/{out.name}",
        "duration_s": TOTAL_FRAMES / FPS,
        "width": W,
        "height": H,
        "frames": TOTAL_FRAMES,
    }
