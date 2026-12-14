"""Deterministic OpenCV verifier: track the neon ball, calibrate pixels -> meters, fit the law.

No VLM, no guessing. Every number this module reports is measured from pixels:
  track_ball   -> per-frame HSV blob detection (x, y, r) or None
  calibrate    -> px_per_meter from a flagstick, a drop height, or a fixed hint
  extract_card -> PhysicsCard (frozen law parameters) + probe RolloutAudit
  audit_rollout-> VERIFIED / VIOLATION / INCONCLUSIVE vs expected parameters
  attribute_fault -> CONCEPTUAL_LLM vs PERCEPTUAL_MMDIT from PAN 2's caption

Scene-specific knowledge enters ONLY through CalibrationSpec (method, ref_m, hint, view).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import config
from .prompt_hints import caption_regime, expected_regime
from .scene_constants import (
    BALL_HSV_HI,
    BALL_HSV_LO,
    EARTH_G,
    MIN_DETECTION_RATIO,
    MIN_DETECTIONS,
    MIN_FIT_R2,
    VERIFY_TOLERANCE_PCT,
)
from .schemas import CalibrationSpec, PhysicsCard, RolloutAudit, SourceSpec, VideoResult

MIN_FLIGHT_FRAMES = 6
MIN_HOP_FRAMES = 5
MIN_ROLL_FRAMES = 8
MIN_SLIDE_FRAMES = 8
_FLAG_V_MIN, _FLAG_S_MAX = 215, 40
_FLAG_MIN_H, _FLAG_MIN_ASPECT = 60, 8.0

_PARAM_INFO = {  # display name, unit
    "g_mps2": ("g", "m/s²"),
    "decel_mps2": ("deceleration", "m/s²"),
    "restitution_e": ("restitution e", ""),
    "launch_speed_mps": ("launch speed", "m/s"),
    "launch_angle_deg": ("launch angle", "°"),
    "roll_decel_mps2": ("roll deceleration", "m/s²"),
}

# Card params by law (exact keys, CONTRACT.md)
_CARD_KEYS = {
    ("gravity", "side"): ["g_mps2", "restitution_e"],
    ("strike_bounce", "side"): ["launch_speed_mps", "launch_angle_deg", "g_mps2", "restitution_e", "roll_decel_mps2"],
    ("strike_bounce", "top"): ["restitution_e"],
    ("friction", "top"): ["decel_mps2"],
    ("gravity", "top"): ["g_mps2"],
    ("friction", "side"): ["roll_decel_mps2", "decel_mps2"],
}


# =============================================================== tracking
@dataclass
class Track:
    fps: float
    n_frames: int
    width: int
    height: int
    points: list[Optional[tuple[float, float, float]]] = field(default_factory=list)
    # per-frame median background shift (px, full resolution) from sparse optical flow; [0] = 0
    camera_shift: list[float] = field(default_factory=list)
    method: str = "color"          # "color" (ball colour band) or "motion" (background subtraction)
    competitors: int = 0           # other ball-like objects moving at the same time (a second ball, a glitch)
    first_seen: Optional[int] = None

    def first_detection(self) -> Optional[int]:
        for i, p in enumerate(self.points):
            if p is not None:
                return i
        return None

    def camera_motion_px(self) -> float:
        """Median frame-to-frame background shift over the clip (0 for a locked tripod camera)."""
        vals = [s for s in self.camera_shift[1:] if s is not None]
        return float(np.median(vals)) if vals else 0.0

    def detected_indices(self, i0: int = 0, i1: Optional[int] = None) -> list[int]:
        i1 = len(self.points) if i1 is None else min(i1, len(self.points))
        return [i for i in range(max(0, i0), i1) if self.points[i] is not None]

    def detection_ratio(self, i0: int = 0, i1: Optional[int] = None) -> float:
        i1 = self.n_frames if i1 is None else min(i1, self.n_frames)
        n = i1 - max(0, i0)
        return len(self.detected_indices(i0, i1)) / n if n > 0 else 0.0

    def median_radius(self) -> float:
        rs = [p[2] for p in self.points if p is not None]
        return float(np.median(rs)) if rs else 0.0


def _hsv_mask(hsv: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """inRange that also handles hue wrap-around (lo H > hi H means e.g. red: 172..179 + 0..6)."""
    if int(lo[0]) <= int(hi[0]):
        return cv2.inRange(hsv, lo, hi)
    a = cv2.inRange(hsv, np.array([lo[0], lo[1], lo[2]], np.uint8), np.array([179, hi[1], hi[2]], np.uint8))
    b = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), np.array([hi[0], hi[1], hi[2]], np.uint8))
    return cv2.bitwise_or(a, b)


def _read_frame_at(video_path: str, t_s: float) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
        target = max(0, int(round(t_s * fps)))
        frame = None
        for _ in range(target + 1):  # sequential read: exact frame, no keyframe-seek surprises
            ok, f = cap.read()
            if not ok:
                break
            frame = f
        return frame
    finally:
        cap.release()


def sample_ball_hsv(video_path: str, t_s: float, x: float, y: float, radius_px: int = 5
                    ) -> tuple[Optional[tuple[int, int, int]], Optional[tuple[int, int, int]], dict]:
    """Build a tracking HSV range from a user click on the ball at time t_s.

    Returns (hsv_lo, hsv_hi, info). info has the sampled median HSV and how much of the frame the
    range also matches (a range that lights up the background is useless and is rejected).
    """
    frame = _read_frame_at(video_path, t_s)
    if frame is None:
        return None, None, {"error": "could not read frame"}
    h, w = frame.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < w and 0 <= yi < h):
        return None, None, {"error": f"click ({xi}, {yi}) is outside the {w}x{h} frame"}
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:h, :w]
    disk = (xx - xi) ** 2 + (yy - yi) ** 2 <= radius_px ** 2
    px = hsv[disk].astype(np.int32)
    # circular median for hue (0..179)
    ang = px[:, 0] * (2 * np.pi / 180.0)
    hue = int(round((np.degrees(np.arctan2(np.median(np.sin(ang)), np.median(np.cos(ang)))) / 2.0) % 180))
    sat, val = int(np.median(px[:, 1])), int(np.median(px[:, 2]))
    info = {"sampled_hsv": [hue, sat, val]}
    if sat < 60 or val < 60:
        info["error"] = (f"clicked colour is too grey/dark to track (S={sat}, V={val}); "
                         "click the centre of the ball")
        return None, None, info
    dh = 9
    lo = ((hue - dh) % 180, max(50, sat - 80), max(50, val - 90))
    hi = ((hue + dh) % 180, 255, 255)
    cover = float(np.count_nonzero(_hsv_mask(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)))) / (h * w)
    info["frame_coverage"] = round(cover, 5)
    if cover > 0.03:
        info["error"] = (f"that colour covers {cover:.1%} of the frame — it would track the background, "
                         "not the ball")
        return None, None, info
    return lo, hi, info


# Tracker default colour band. Wider than the mock's BALL_HSV_LO..HI: real PAN 2 renders the
# "neon-orange" ball as red-orange (H ~0-12, i.e. it wraps through red at 180), and with the narrow
# band only a few pixels of the gold astronaut visor (H ~19, V ~130) survive. The wrap is handled by
# _hsv_mask (lo H > hi H). Verified on the first live FastPAN2 Moon Drop clip, 2026-12-13.
TRACK_HSV_LO = (172, 90, 90)   # S/V floor 90: a realistically lit ball has a shaded side (seen live, S~105 V~115)
TRACK_HSV_HI = (22, 255, 255)


def _detect_candidates(frame: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_r: float,
                       kernel: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Round blobs in the ball colour band: (x, y, radius, area)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = _hsv_mask(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_area = math.pi * min_r * min_r * 0.5
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        per = cv2.arcLength(c, True)
        if per <= 0:
            continue
        circ = 4.0 * math.pi * area / (per * per)
        (_, _), rad = cv2.minEnclosingCircle(c)
        fill = area / (math.pi * rad * rad) if rad > 0 else 0.0
        if circ < 0.5 or fill < 0.4:
            continue
        m = cv2.moments(c)
        if m["m00"] <= 0:
            continue
        cands.append((m["m10"] / m["m00"], m["m01"] / m["m00"], float(rad), area))
    return cands


SIZE_RATIO_MIN, SIZE_RATIO_MAX = 0.4, 2.5  # area vs the last detected ball


def _pick(cands: list, prev: Optional[tuple[float, float, float]], prev_area: Optional[float] = None
          ) -> Optional[tuple[float, float, float]]:
    """Choose the ball among this frame's candidates.

    Once the ball has been seen, only candidates of a similar size qualify. Live clips showed why: when the ball
    blurred out for a frame at impact, the nearest remaining blob was a red flag fragment a quarter its size,
    and nearest-neighbour tracking then stayed on the flag. A missed frame is better than a borrowed object.
    """
    if prev_area:
        cands = [c for c in cands if SIZE_RATIO_MIN * prev_area <= c[3] <= SIZE_RATIO_MAX * prev_area]
    if not cands:
        return None
    if prev is not None and len(cands) > 1:
        amax = max(c[3] for c in cands)
        big = [c for c in cands if c[3] >= 0.25 * amax]
        best = min(big, key=lambda c: math.hypot(c[0] - prev[0], c[1] - prev[1]))
    else:
        best = max(cands, key=lambda c: c[3])
    return (float(best[0]), float(best[1]), float(best[2]), float(best[3]))


STATIC_BLOB_FRAC = 0.85  # a blob at the same spot in >= 85 % of frames is scenery, not the ball


def _drop_static_blobs(cands: list[list]) -> list[list]:
    """Remove ball-coloured scenery (seen live: a round gold astronaut visor bigger than the ball).

    A candidate is static if some candidate sits within max(3 px, 0.25 r) of it in >= STATIC_BLOB_FRAC of the
    frames. Static ones are removed only when a moving candidate is seen in >= MIN_DETECTIONS frames, so a
    clip whose ball truly never moves still reports "ball never moves".
    """
    n = len(cands)
    if n == 0:
        return cands

    def is_static(c) -> bool:
        tol = max(3.0, 0.25 * c[2])
        hits = sum(1 for fr in cands if any(math.hypot(o[0] - c[0], o[1] - c[1]) <= tol for o in fr))
        return hits >= STATIC_BLOB_FRAC * n

    flags = [[is_static(c) for c in fr] for fr in cands]
    moving_frames = sum(1 for fl in flags if not all(fl) and fl)
    if moving_frames < MIN_DETECTIONS or not any(any(fl) for fl in flags):
        return cands
    return [[c for c, st in zip(fr, fl) if not st] for fr, fl in zip(cands, flags)]


def track_ball(video_path: str, hsv_lo=TRACK_HSV_LO, hsv_hi=TRACK_HSV_HI, min_radius_px: float = 4.0,
               mode: str = "auto") -> Track:
    """Ball track. points[i] = (x_px, y_px, radius_px) or None.

    mode "color": the ball colour band (fast, exact for a distinctive ball).
    mode "motion": background subtraction on the locked-off camera — works for a natural ball (white golf ball on
    gray dust or grass) that no colour band can separate from the scene.
    mode "auto": colour when it yields a clean track, otherwise motion (whichever tracks more of the clip).
    """
    track = _color_track(video_path, hsv_lo, hsv_hi, min_radius_px)
    if mode == "color":
        return track
    motion = _motion_track(video_path, min_radius_px=MOTION_MIN_RADIUS_PX, camera_shift=track.camera_shift)
    if mode == "motion":
        return motion
    # auto: the ball is the object that TRAVELS. A colour track can be clean and still be the wrong object (a
    # swaying gold visor when the ball is a white golf ball), so it must cover most of the motion track's path.
    clean = track.n_frames and len(track.detected_indices()) >= MIN_DETECTIONS and \
        track.detection_ratio() >= MIN_DETECTION_RATIO
    if len(motion.detected_indices()) < MIN_DETECTIONS:
        return track
    if clean and _travel(track) >= 0.6 * _travel(motion):
        return track
    return motion


def _travel(track: Track) -> float:
    pts = [p for p in track.points if p is not None]
    if len(pts) < 2:
        return 0.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _color_track(video_path: str, hsv_lo=TRACK_HSV_LO, hsv_hi=TRACK_HSV_HI, min_radius_px: float = 4.0) -> Track:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return Track(fps=24.0, n_frames=0, width=0, height=0, points=[])
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
    lo = np.array(hsv_lo, dtype=np.uint8)
    hi = np.array(hsv_hi, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cands: list[list] = []
    grays: list[np.ndarray] = []
    w = h = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        cands.append(_detect_candidates(frame, lo, hi, min_radius_px, kernel))
        grays.append(cv2.cvtColor(cv2.resize(frame, (w // _FLOW_SCALE, h // _FLOW_SCALE),
                                             interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    cap.release()
    cands = _drop_static_blobs(cands)
    points: list[Optional[tuple[float, float, float]]] = []
    shifts: list[float] = []
    prev = None
    prev_area = None
    for i, fr in enumerate(cands):
        hit = _pick(fr, prev, prev_area)
        p = hit[:3] if hit is not None else None
        shifts.append(0.0 if i == 0 else _background_shift(grays[i - 1], grays[i], (prev, p)))
        points.append(p)
        if hit is not None:
            prev, prev_area = p, hit[3]
    tr = Track(fps=fps, n_frames=len(points), width=w, height=h, points=points, camera_shift=shifts)
    tr.competitors = _count_competitors(_tracklets([[(*c, 1) for c in fr] for fr in cands]), points)
    tr.first_seen = tr.first_detection()
    return tr


# ------------------------------------------------------- motion tracking (natural balls)
MOTION_MIN_RADIUS_PX = 2.5    # a golf ball 25 px/m away is ~5 px across
_BG_STEP = 3                  # background = per-pixel median of every 3rd frame


def _median_background(video_path: str) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % _BG_STEP == 0:
            frames.append(f)
        i += 1
    cap.release()
    if not frames:
        return None
    stack = np.stack(frames)                              # (n, h, w, 3) uint8
    bg = np.empty(stack.shape[1:], np.uint8)
    for r0 in range(0, stack.shape[1], 64):               # row chunks keep the float median small
        bg[r0:r0 + 64] = np.median(stack[:, r0:r0 + 64], axis=0).astype(np.uint8)
    return bg


def _motion_candidates(frame: np.ndarray, bg: np.ndarray, min_r: float, kernel) -> list[tuple]:
    """Round blobs that differ from the static background: (x, y, r, area, polarity +1 brighter / -1 darker)."""
    diff = frame.astype(np.int16) - bg.astype(np.int16)
    signed = diff.sum(axis=2)
    mag = np.abs(diff).max(axis=2).astype(np.uint8)
    sigma = float(np.median(mag[::4, ::4])) * 1.4826
    thr = max(22.0, 5.0 * sigma)
    out = []
    h, w = mag.shape
    for pol in (1, -1):
        mask = ((mag > thr) & ((signed > 0) if pol > 0 else (signed < 0))).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(c)
            if area < math.pi * min_r * min_r * 0.5 or area > 0.01 * w * h:
                continue
            per = cv2.arcLength(c, True)
            (_, _), rad = cv2.minEnclosingCircle(c)
            if per <= 0 or rad <= 0:
                continue
            if 4.0 * math.pi * area / (per * per) < 0.5 or area / (math.pi * rad * rad) < 0.4:
                continue
            m = cv2.moments(c)
            if m["m00"] <= 0:
                continue
            out.append((m["m10"] / m["m00"], m["m01"] / m["m00"], math.sqrt(area / math.pi), area, pol))
    return out


def _tracklets(cands: list[list[tuple]], max_gap: int = 3) -> list[dict]:
    """Link per-frame candidates (x, y, r, area, polarity) into tracklets with constant-velocity prediction."""
    tracks: list[dict] = []
    for i, fr in enumerate(cands):
        active = [t for t in tracks if i - t["last"] <= max_gap]
        pairs = []
        for ci, c in enumerate(fr):
            for ti, t in enumerate(active):
                if t["pol"] != c[4]:
                    continue
                lx, ly, lr, la = t["pts"][t["last"]]
                gap = i - t["last"]
                vx, vy = t["v"]
                px, py = lx + vx * gap, ly + vy * gap
                # an established tracklet predicts well; a new one has no velocity yet, so allow a fast first step
                gate = (max(24.0, 4.0 * lr) if len(t["pts"]) > 1 else max(110.0, 15.0 * lr)) * gap
                d = math.hypot(c[0] - px, c[1] - py)
                if d <= gate and SIZE_RATIO_MIN * la <= c[3] <= SIZE_RATIO_MAX * la:
                    pairs.append((d, ci, ti))
        used_c, used_t = set(), set()
        for d, ci, ti in sorted(pairs):
            if ci in used_c or ti in used_t:
                continue
            used_c.add(ci)
            used_t.add(ti)
            t, c = active[ti], fr[ci]
            lx, ly = t["pts"][t["last"]][:2]
            gap = i - t["last"]
            t["v"] = ((c[0] - lx) / gap, (c[1] - ly) / gap)
            t["pts"][i] = c[:4]
            t["last"] = i
        for ci, c in enumerate(fr):
            if ci not in used_c:
                tracks.append({"pts": {i: c[:4]}, "last": i, "v": (0.0, 0.0), "pol": c[4]})
    for t in tracks:
        xs = [p[0] for p in t["pts"].values()]
        ys = [p[1] for p in t["pts"].values()]
        t["span"] = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        t["n"] = len(t["pts"])
        t["area"] = float(np.median([p[3] for p in t["pts"].values()]))
    return tracks


def _count_competitors(tracks: list[dict], chosen_points: list) -> int:
    """Other tracklets that move like a ball while the chosen one does (e.g. PAN 2 conjured a second ball)."""
    chosen = {i: p for i, p in enumerate(chosen_points) if p is not None}
    if len(chosen) < MIN_DETECTIONS:
        return 0
    cx = [p[0] for p in chosen.values()]
    cy = [p[1] for p in chosen.values()]
    span = math.hypot(max(cx) - min(cx), max(cy) - min(cy))
    r = float(np.median([p[2] for p in chosen.values()]))
    n = 0
    for t in tracks:
        if t["n"] < MIN_DETECTIONS or t["span"] < max(0.4 * span, 6.0 * r):
            continue
        if not (SIZE_RATIO_MIN * math.pi * r * r <= t["area"] <= SIZE_RATIO_MAX * math.pi * r * r):
            continue          # a waving flag or a boot is not a second ball
        same = [i for i in t["pts"] if i in chosen and math.hypot(t["pts"][i][0] - chosen[i][0],
                                                                  t["pts"][i][1] - chosen[i][1]) < 3.0 * r]
        if len(same) >= 0.5 * t["n"]:
            continue          # that IS the chosen ball
        overlap = [i for i in t["pts"] if i in chosen]
        if len(overlap) >= 0.3 * min(t["n"], len(chosen)):
            n += 1
    return n


def _chain(best: dict, others: list[dict], max_gap: int = 4) -> dict:
    """Join the tracklets just before / after the ball's main tracklet: the ball resting before the strike, and
    its hops and roll after landing (sudden velocity changes break constant-velocity linking)."""
    pts = dict(best["pts"])
    r = math.sqrt(best["area"] / math.pi)
    pool = [t for t in others if t["pol"] == best["pol"]
            and SIZE_RATIO_MIN * best["area"] <= t["area"] <= SIZE_RATIO_MAX * best["area"]]
    changed = True
    while changed:
        changed = False
        i0, i1 = min(pts), max(pts)
        for t in pool:
            if any(i in pts for i in t["pts"]):
                continue
            j0, j1 = min(t["pts"]), max(t["pts"])
            if 0 < i0 - j1 <= max_gap:
                a, b, gap = t["pts"][j1], pts[i0], i0 - j1
            elif 0 < j0 - i1 <= max_gap:
                a, b, gap = pts[i1], t["pts"][j0], j0 - i1
            else:
                continue
            if math.hypot(a[0] - b[0], a[1] - b[1]) <= max(60.0, 8.0 * r) * gap:
                pts.update(t["pts"])
                changed = True
                break
    return pts


def _motion_track(video_path: str, min_radius_px: float = MOTION_MIN_RADIUS_PX,
                  camera_shift: Optional[list] = None) -> Track:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return Track(fps=24.0, n_frames=0, width=0, height=0, points=[], method="motion")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
    cap.release()
    bg = _median_background(video_path)
    if bg is None:
        return Track(fps=fps, n_frames=0, width=0, height=0, points=[], method="motion")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cands = []
    cap = cv2.VideoCapture(str(video_path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cands.append(_motion_candidates(f, bg, min_radius_px, kernel))
    cap.release()
    h, w = bg.shape[:2]
    tracks = [t for t in _tracklets(cands) if t["n"] >= 3]
    points: list = [None] * len(cands)
    if tracks:
        # the ball is the object that travels: longest path, ties broken by how often it is seen
        best = max(tracks, key=lambda t: (t["span"] * math.sqrt(t["n"])))
        pts = _chain(best, [t for t in _tracklets(cands) if t is not best])
        for i, p in pts.items():
            points[i] = (float(p[0]), float(p[1]), float(p[2]))
    shifts = list(camera_shift) if camera_shift and len(camera_shift) == len(cands) else [0.0] * len(cands)
    tr = Track(fps=fps, n_frames=len(cands), width=w, height=h, points=points, camera_shift=shifts, method="motion")
    tr.competitors = _count_competitors(tracks, points)
    tr.first_seen = tr.first_detection()
    return tr


# ------------------------------------------------------- camera motion
_FLOW_SCALE = 2                  # optical flow on a half-resolution grayscale copy
CAMERA_MOTION_MAX_PX = 1.0       # median background shift per frame (full-res px) allowed
_FLOW_MAX_FEATURES = 150


def _background_shift(prev_gray: np.ndarray, gray: np.ndarray,
                      balls: tuple[Optional[tuple], Optional[tuple]]) -> float:
    """Median displacement (full-res px) of sparse background features between two frames.

    Lucas-Kanade on Shi-Tomasi corners, with a mask that removes the ball (previous and current
    detection). Moving actors are a minority of features, so the median measures the camera.
    """
    mask = np.full(prev_gray.shape, 255, np.uint8)
    for b in balls:
        if b is not None:
            cv2.circle(mask, (int(b[0] / _FLOW_SCALE), int(b[1] / _FLOW_SCALE)),
                       int((3 * b[2] + 10) / _FLOW_SCALE), 0, -1)
    pts = cv2.goodFeaturesToTrack(prev_gray, _FLOW_MAX_FEATURES, 0.01, 8, mask=mask, blockSize=7)
    if pts is None or len(pts) < 8:
        return 0.0  # textureless frame: no evidence of motion
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(15, 15), maxLevel=2)
    if nxt is None:
        return 0.0
    good = st.reshape(-1) == 1
    if good.sum() < 8:
        return 0.0
    d = np.linalg.norm((nxt - pts).reshape(-1, 2)[good], axis=1)
    return float(np.median(d)) * _FLOW_SCALE


def _read_first_frame(video_path: str) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


# =============================================================== helpers
def _fit(t, y, deg: int) -> tuple[np.ndarray, float]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.polyfit(t, y, deg)
    pred = np.polyval(c, t)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return c, r2


def _intersect(c_a: np.ndarray, c_b: np.ndarray, t_lo: float, t_hi: float, t_guess: float) -> Optional[float]:
    """Time where two fitted polynomials meet inside [t_lo, t_hi] (closest to t_guess)."""
    d = np.polysub(c_a, c_b)
    d = np.trim_zeros(d, "f") if np.any(d) else d
    if len(d) < 2:
        return None
    roots = [r.real for r in np.roots(d) if abs(r.imag) < 1e-9 and t_lo <= r.real <= t_hi]
    if not roots:
        return None
    return min(roots, key=lambda r: abs(r - t_guess))


def _window_indices(track: Track, window: Optional[tuple[float, float]]) -> tuple[int, int]:
    if not window:
        return 0, track.n_frames
    i0 = max(0, int(math.floor(window[0] * track.fps)))
    i1 = min(track.n_frames, int(math.ceil(window[1] * track.fps)) + 1)
    return i0, max(i0, i1)


def _windowed(track: Track, i0: int, i1: int) -> Track:
    pts = [p if i0 <= i < i1 else None for i, p in enumerate(track.points)]
    return Track(fps=track.fps, n_frames=track.n_frames, width=track.width, height=track.height, points=pts)


class _Seg:
    """Pixel-space segmentation of one clip (no meters yet)."""

    def __init__(self, track: Track):
        self.track = track
        self.fps = track.fps
        idx = track.detected_indices()
        self.F = np.array(idx, dtype=int)
        self.t = self.F / self.fps if len(idx) else np.zeros(0)
        self.P = np.array([[track.points[i][0], track.points[i][1]] for i in idx], dtype=float).reshape(-1, 2)
        self.r = track.median_radius()
        self.reason = ""
        self.rest: Optional[np.ndarray] = None
        self.n_rest = 0
        self.sigma = 0.3
        self.tol = 1.0
        self.k_start: Optional[int] = None
        self.k0: Optional[int] = None  # first flight / moving sample (index into F)
        self.launch: Optional[dict] = None
        self.t_c: Optional[float] = None  # contact time (ground / rail)
        self.y_c: Optional[float] = None  # ball-center y at contact


def _motion_start(seg: _Seg) -> None:
    P, n = seg.P, len(seg.P)
    thr = max(2.0, 0.3 * seg.r)

    def first_move(rest):
        d = np.hypot(P[:, 0] - rest[0], P[:, 1] - rest[1])
        for k in range(n - 2):
            if d[k] > thr and d[k + 1] > thr and d[k + 2] > thr:
                return k, d
        return None, d

    if n < 3:
        seg.reason = "too few detections"
        return
    k, d = first_move(P[0])
    if k is None:
        seg.reason = "ball never moves"
        seg.rest, seg.n_rest = np.median(P, axis=0), n
        return
    if k > 0:
        rest = np.median(P[:k], axis=0)
        k2, d2 = first_move(rest)
        if k2 is not None and k2 > 0:
            k, d = k2, d2
            seg.rest = rest
        else:
            seg.rest = np.median(P[:k], axis=0)
            d = np.hypot(P[:, 0] - seg.rest[0], P[:, 1] - seg.rest[1])
        seg.n_rest = k
        if k >= 3:
            dev = P[:k] - seg.rest
            seg.sigma = float(max(0.05, np.sqrt(np.mean(np.sum(dev ** 2, axis=1)) / 2.0)))
    seg.tol = max(1.0, 3.0 * seg.sigma)
    seg.k_start = k
    seg.k0 = k
    if k > 0 and d[k - 1] > max(0.5 * thr, 3.0 * seg.sigma):
        seg.k0 = k - 1  # that frame is already in flight


def _stop_index(P: np.ndarray, k_from: int, tol_stop: float) -> int:
    """Last index of the moving part: first k after which the ball stays put (or the last sample)."""
    n = len(P)
    if n - k_from < 4:
        return n - 1
    p_end = np.median(P[-3:], axis=0)
    if math.hypot(*(P[-1] - P[-4])) > tol_stop:
        return n - 1
    d = np.hypot(P[:, 0] - p_end[0], P[:, 1] - p_end[1])
    for k in range(k_from, n):
        if np.all(d[k:] <= tol_stop):
            return k
    return n - 1


# =============================================================== side view
def _find_contact(Y: np.ndarray, F: np.ndarray, k_from: int, tol: float, min_descent: float) -> Optional[int]:
    """First sample after k_from where the ball was descending into it and then stops descending / rebounds."""
    for k in range(k_from + 1, len(Y)):
        vin = (Y[k] - Y[k - 1]) / max(1, F[k] - F[k - 1])
        if vin <= tol:
            continue
        if Y[k] - Y[k_from:k + 1].min() < min_descent:
            continue
        nxt = Y[k + 1:k + 3]
        if len(nxt) == 0:
            return None  # clip ends while still descending
        if np.all(nxt <= Y[k] + tol):
            return k
    return None


def _segment_side(track: Track) -> _Seg:
    seg = _Seg(track)
    seg.contacts: list[int] = []
    seg.c1 = seg.c2 = None
    seg.flight = np.zeros(0, dtype=int)
    seg.hop = np.zeros(0, dtype=int)
    seg.pre_fit = seg.hop_fit = seg.x_fit = None
    seg.pre_r2 = seg.hop_r2 = seg.x_r2 = 0.0
    seg.t_c = seg.y_c = None
    _motion_start(seg)
    if seg.k0 is None:
        return seg
    F, t, Y, X = seg.F, seg.t, seg.P[:, 1], seg.P[:, 0]
    min_desc = max(3.0, seg.r)
    seg.c1 = _find_contact(Y, F, seg.k_start, seg.tol, min_desc)
    end = seg.c1 if seg.c1 is not None else len(F)
    seg.flight = np.arange(seg.k0, end)
    if len(seg.flight) < MIN_FLIGHT_FRAMES:
        seg.reason = f"not enough flight frames ({len(seg.flight)} < {MIN_FLIGHT_FRAMES})"
        return seg
    fl = seg.flight
    seg.pre_fit, seg.pre_r2 = _fit(t[fl], Y[fl], 2)
    seg.x_fit, seg.x_r2 = _fit(t[fl], X[fl], 1)
    vx = float(seg.x_fit[0])

    # ---- launch time + state
    t0 = float(t[seg.k0])
    tL = t0
    if seg.rest is not None and seg.n_rest > 0:
        lo_t = t0 - 3.0 / seg.fps
        cand = None
        if abs(vx) > 0.5 * seg.fps:  # horizontal motion: x(t) crosses the rest x
            cand = (seg.rest[0] - seg.x_fit[1]) / vx
        else:
            c = seg.pre_fit.copy()
            c[-1] -= seg.rest[1]
            roots = [r.real for r in np.roots(c) if abs(r.imag) < 1e-9 and lo_t <= r.real <= t0 + 0.5 / seg.fps]
            if roots:
                cand = max(roots)
            elif seg.pre_fit[0] != 0:
                cand = -seg.pre_fit[1] / (2 * seg.pre_fit[0])  # vertex (released from rest)
        if cand is not None and lo_t <= cand <= t0 + 0.5 / seg.fps:
            tL = float(cand)
    seg.launch = dict(
        t=tL, x=float(np.polyval(seg.x_fit, tL)), y=float(np.polyval(seg.pre_fit, tL)),
        vx=vx, vy=float(2 * seg.pre_fit[0] * tL + seg.pre_fit[1]))

    if seg.c1 is None:
        return seg
    c1 = seg.c1
    # ---- later contacts
    seg.contacts = [c1]
    k = c1
    while True:
        nk = _find_contact(Y, F, k, seg.tol, min_desc)
        if nk is None:
            break
        seg.contacts.append(nk)
        k = nk
    seg.c2 = seg.contacts[1] if len(seg.contacts) > 1 else None
    if seg.c2 is not None:
        hop = list(range(c1 + 1, seg.c2))
    else:
        hop = []
        for j in range(c1 + 1, len(Y)):
            airborne = Y[j] < Y[c1] - seg.tol
            if airborne or (j == c1 + 1):
                if airborne:
                    hop.append(j)
                continue
            break
    seg.hop = np.array(hop, dtype=int)
    if len(seg.hop) >= MIN_HOP_FRAMES:
        seg.hop_fit, seg.hop_r2 = _fit(t[seg.hop], Y[seg.hop], 2)
    # ---- contact time / contact height (ball center at ground contact)
    t_last, t_c1 = float(t[fl[-1]]), float(t[c1])
    if seg.hop_fit is not None:
        t_first_hop = float(t[seg.hop[0]])
        tc = _intersect(seg.pre_fit, seg.hop_fit, t_last - 0.5 / seg.fps, t_first_hop + 0.5 / seg.fps, t_c1)
        if tc is not None:
            yc = float(np.polyval(seg.pre_fit, tc))
            if yc >= Y[c1] - 2 * seg.tol:
                seg.t_c, seg.y_c = tc, yc
    if seg.y_c is None:
        post = Y[c1 + 1:c1 + 4]
        if len(post) >= 2 and np.all(np.abs(post - Y[c1]) <= seg.tol):
            seg.y_c = float(np.median(np.concatenate([[Y[c1]], post])))  # stopped dead on the ground
        else:
            seg.y_c = float(Y[c1])
        c = seg.pre_fit.copy()
        c[-1] -= seg.y_c
        roots = [r.real for r in np.roots(c) if abs(r.imag) < 1e-9 and t_last <= r.real <= t_c1 + 1.0 / seg.fps]
        seg.t_c = float(min(roots)) if roots else t_c1
    return seg


def _side_params(seg: _Seg, ppm: float, law_type: str, m: "_Measurement") -> None:
    if seg.pre_fit is None:
        m.fail("g_mps2", seg.reason or "no flight segment")
        return
    n_fl = len(seg.flight)
    m.n_used = n_fl
    g_px = 2.0 * float(seg.pre_fit[0])
    m.put("g_mps2", g_px / ppm, seg.pre_r2)
    L = seg.launch
    speed = math.hypot(L["vx"], L["vy"]) / ppm
    angle = math.degrees(math.atan2(-L["vy"], abs(L["vx"])))
    r2_launch = min(seg.pre_r2, seg.x_r2) if abs(L["vx"]) > 0.5 * seg.fps else seg.pre_r2
    m.put("launch_speed_mps", speed, r2_launch)
    m.put("launch_angle_deg", angle, r2_launch)

    # ---- restitution
    if seg.c1 is None:
        m.fail("restitution_e", "no ground contact visible")
    else:
        h_before = (seg.y_c - seg.rest[1]) if seg.rest is not None else 0.0
        use_heights = law_type == "gravity" and seg.rest is not None and h_before > max(10.0, 2 * seg.r)
        if seg.hop_fit is None:
            m.fail("restitution_e", f"rebound hop too short ({len(seg.hop)} < {MIN_HOP_FRAMES} frames)")
        elif use_heights:
            a = float(seg.hop_fit[0])
            t_lo, t_hi = float(seg.t[seg.hop[0]]), float(seg.t[seg.hop[-1]])
            tv = -seg.hop_fit[1] / (2 * a) if a > 0 else None
            if tv is not None and t_lo - 1.0 / seg.fps <= tv <= t_hi + 1.0 / seg.fps:
                y_apex = float(np.polyval(seg.hop_fit, tv))
            else:
                y_apex = float(seg.P[seg.hop, 1].min())
            h_after = max(0.0, seg.y_c - y_apex)
            m.put("restitution_e", math.sqrt(h_after / h_before), min(seg.pre_r2, seg.hop_r2))
        else:
            vb = float(np.polyval(np.polyder(seg.pre_fit), seg.t_c))
            va = float(np.polyval(np.polyder(seg.hop_fit), seg.t_c))
            if vb > 0:
                m.put("restitution_e", abs(va) / vb, min(seg.pre_r2, seg.hop_r2))
            else:
                m.fail("restitution_e", "ball not descending at contact")

    # ---- final roll
    if seg.c1 is not None and abs(L["vx"]) > 0.5 * seg.fps:
        Y, X = seg.P[:, 1], seg.P[:, 0]
        last = seg.contacts[-1]
        tol_g = max(2.0, 0.3 * seg.r)
        run = []
        for j in range(len(Y) - 1, last, -1):
            if abs(Y[j] - seg.y_c) <= tol_g:
                run.append(j)
            else:
                break
        run = sorted(run)[3:]  # skip sub-threshold micro-hops right after the last bounce
        if len(run) >= MIN_ROLL_FRAMES:
            k_end = _stop_index(seg.P, run[0], max(1.5, 0.15 * seg.r))
            run = [j for j in run if j <= k_end]
        if len(run) >= MIN_ROLL_FRAMES:
            c, r2 = _fit(seg.t[run], X[run], 2)
            sgn = 1.0 if X[run[-1]] >= X[run[0]] else -1.0
            decel = -2.0 * float(c[0]) * sgn / ppm
            if r2 >= MIN_FIT_R2 and decel > 0:
                m.put("roll_decel_mps2", decel, r2)
            else:
                m.fail("roll_decel_mps2", "roll fit poor")
        else:
            m.fail("roll_decel_mps2", f"rolling segment too short ({len(run)} < {MIN_ROLL_FRAMES})")


def _expected_side(seg: _Seg, ppm: float, g_mps2: float, track: Track) -> list[list[float]]:
    if seg.launch is None:
        return []
    L = seg.launch
    gpx = g_mps2 * ppm
    if seg.y_c is not None:
        y_ground = seg.y_c
    elif seg.rest is not None and abs(L["vx"]) > 0.5 * seg.fps:
        y_ground = float(seg.rest[1])
    else:
        y_ground = float(track.height)
    out = [[round(L["t"], 4), round(L["x"], 2), round(L["y"], 2)]]
    i0 = int(math.floor(L["t"] * track.fps)) + 1
    for i in range(i0, track.n_frames):
        tau = i / track.fps - L["t"]
        x = L["x"] + L["vx"] * tau
        y = L["y"] + L["vy"] * tau + 0.5 * gpx * tau * tau
        if y >= y_ground and (L["vy"] + gpx * tau) > 0:
            # landing point (exact time) and stop: the expected law says nothing about the bounce surface
            a, b, c = 0.5 * gpx, L["vy"], L["y"] - y_ground
            disc = b * b - 4 * a * c
            if a > 0 and disc >= 0:
                tl = (-b + math.sqrt(disc)) / (2 * a)
                out.append([round(L["t"] + tl, 4), round(L["x"] + L["vx"] * tl, 2), round(y_ground, 2)])
            break
        if x < -0.25 * track.width or x > 1.25 * track.width or y < -0.5 * track.height:
            break
        out.append([round(i / track.fps, 4), round(x, 2), round(y, 2)])
    return out


# =============================================================== top view
def _segment_top(track: Track) -> _Seg:
    seg = _Seg(track)
    seg.segments: list[tuple[int, int]] = []
    seg.bounce = None
    seg.k_end = None
    _motion_start(seg)
    if seg.k0 is None:
        return seg
    P, t = seg.P, seg.t
    seg.k_end = _stop_index(P, seg.k0, max(1.5, 0.15 * seg.r))
    k0, k1 = seg.k0, seg.k_end
    # ---- sharp direction changes split the motion into straight segments
    splits = []
    run: list[tuple[int, float]] = []
    for k in range(k0 + 3, k1 - 2):
        d1, d2 = P[k] - P[k - 3], P[k + 3] - P[k]
        n1, n2 = np.hypot(*d1), np.hypot(*d2)
        ang = 0.0
        if n1 > 3 and n2 > 3:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(d1 @ d2) / (n1 * n2)))))
        if ang > 25:
            run.append((k, ang))
        elif run:
            splits.append(max(run, key=lambda a: a[1])[0])
            run = []
    if run:
        splits.append(max(run, key=lambda a: a[1])[0])
    bounds = [k0] + splits + [k1]
    for a, b in zip(bounds[:-1], bounds[1:]):
        a2 = a if a == k0 else a + 2
        b2 = b if b == k1 else b - 2
        if b2 - a2 + 1 >= 3:
            seg.segments.append((a2, b2))
    # ---- rail bounce: y local minimum with vy flip (moving up, then down)
    Y = P[:, 1]
    for s in splits:
        lo, hi = max(k0, s - 2), min(k1, s + 2)
        kb = lo + int(np.argmin(Y[lo:hi + 1]))
        if kb - 2 >= k0 and kb + 2 <= len(Y) - 1 and Y[kb - 2] - Y[kb] > 2 * seg.tol and Y[kb + 2] - Y[kb] > 2 * seg.tol:
            seg.bounce = kb
            seg.bounce_split = s
            break
    # ---- launch state from the first straight segment
    if seg.segments:
        a, b = seg.segments[0]
        ks = np.arange(a, b + 1)
        pts = P[ks]
        u = _principal_dir(pts)
        origin = seg.rest if seg.rest is not None else pts[0]
        s = (pts - origin) @ u
        deg = 2 if len(ks) >= 5 else 1
        c, _ = _fit(t[ks], s, deg)
        if deg == 1:
            c = np.array([0.0, c[0], c[1]])
        tL = float(t[ks[0]])
        if seg.rest is not None and seg.n_rest > 0:
            r = _intersect(c, np.zeros(1), tL - 3.0 / seg.fps, tL + 0.5 / seg.fps, tL)
            if r is not None:
                tL = r
        v0 = float(2 * c[0] * tL + c[1])
        p0 = origin + u * float(np.polyval(c, tL))
        seg.launch = dict(t=tL, x=float(p0[0]), y=float(p0[1]), vx=float(u[0] * v0), vy=float(u[1] * v0))
    return seg


def _principal_dir(pts: np.ndarray) -> np.ndarray:
    cen = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(cen, full_matrices=False)
    u = vt[0]
    if float((pts[-1] - pts[0]) @ u) < 0:
        u = -u
    return u


def _top_params(seg: _Seg, ppm: float, m: "_Measurement") -> None:
    if seg.k0 is None:
        m.fail("decel_mps2", seg.reason or "no motion")
        m.fail("restitution_e", seg.reason or "no motion")
        return
    P, t = seg.P, seg.t
    # ---- friction: pre-bounce straight segment (or the longest one)
    segs = seg.segments
    chosen = None
    if segs:
        chosen = segs[0] if (segs[0][1] - segs[0][0] + 1) >= MIN_SLIDE_FRAMES else max(segs, key=lambda s: s[1] - s[0])
    if chosen is None or chosen[1] - chosen[0] + 1 < MIN_FLIGHT_FRAMES:
        n = 0 if chosen is None else chosen[1] - chosen[0] + 1
        m.fail("decel_mps2", f"not enough sliding frames ({n} < {MIN_FLIGHT_FRAMES})")
    else:
        ks = np.arange(chosen[0], chosen[1] + 1)
        pts = P[ks]
        u = _principal_dir(pts)
        s = (pts - pts[0]) @ u
        # Start free-glide friction fit after any initial push acceleration (peak speed)
        if len(ks) >= MIN_SLIDE_FRAMES + 4:
            ds = np.gradient(s, t[ks])
            pk = int(np.argmax(ds[: len(ds) // 2]))
            if len(ks) - pk >= MIN_SLIDE_FRAMES:
                ks = ks[pk:]
                s = s[pk:] - s[pk]
        c, r2 = _fit(t[ks], s, 2)
        m.put("decel_mps2", -2.0 * float(c[0]) / ppm, r2)
        m.n_used = len(ks)
    # ---- rail bounce restitution
    if seg.bounce is None:
        m.fail("restitution_e", "no rail bounce (vy sign flip) visible")
        return
    kb = seg.bounce
    Y = P[:, 1]
    k0, k1 = seg.k0, seg.k_end

    def side(rng):
        return [k for k in rng if k0 <= k <= k1]

    pre = side(range(kb - 13, kb - 1))  # excludes kb-1 and kb
    post = side(range(kb + 2, kb + 14))
    if len(pre) < 5:
        pre = side(range(kb - 12, kb))
    if len(post) < 5:
        post = side(range(kb + 1, kb + 13))
    if len(pre) < 5 or len(post) < 5:
        m.fail("restitution_e", f"too few frames around the rail bounce ({len(pre)}/{len(post)})")
        return
    cb, r2b = _fit(t[pre], Y[pre], 2)
    ca, r2a = _fit(t[post], Y[post], 2)
    tc = _intersect(cb, ca, float(t[pre[-1]]), float(t[post[0]]), float(t[kb]))
    if tc is None:
        tc = float(t[kb])
    vb = float(np.polyval(np.polyder(cb), tc))
    va = float(np.polyval(np.polyder(ca), tc))
    if vb >= 0 or va <= 0:
        m.fail("restitution_e", "no clean vy reversal at the rail")
        return
    m.put("restitution_e", abs(va) / abs(vb), min(r2b, r2a))
    seg.t_c, seg.y_c = tc, float(np.polyval(cb, tc))
    m.extra["rail_frames"] = (len(pre), len(post))


def _expected_top(seg: _Seg, ppm: float, decel_mps2: float, e: float, track: Track) -> list[list[float]]:
    if seg.launch is None:
        return []
    L = seg.launch
    a = max(0.0, decel_mps2 * ppm)
    x, y, vx, vy = L["x"], L["y"], L["vx"], L["vy"]
    y_line = seg.y_c if getattr(seg, "bounce", None) is not None else None
    out = [[round(L["t"], 4), round(x, 2), round(y, 2)]]
    i0 = int(math.floor(L["t"] * track.fps)) + 1
    t_cur = L["t"]
    sub = 20
    for i in range(i0, track.n_frames):
        t_target = i / track.fps
        dt = (t_target - t_cur) / sub
        for _ in range(sub):
            sp = math.hypot(vx, vy)
            if sp > 0:
                ns = max(0.0, sp - a * dt)
                avg = 0.5 * (sp + ns)
                x += vx / sp * avg * dt
                y += vy / sp * avg * dt
                vx, vy = vx / sp * ns, vy / sp * ns
                if y_line is not None and vy < 0 and y < y_line:
                    y = y_line + (y_line - y) * e
                    vy = -e * vy
        t_cur = t_target
        if x < -0.25 * track.width or x > 1.25 * track.width or y < -0.25 * track.height or y > 1.25 * track.height:
            break
        out.append([round(t_target, 4), round(x, 2), round(y, 2)])
    return out


# =============================================================== calibration
def _flagstick_ppm(frame: Optional[np.ndarray], ref_m: Optional[float]) -> tuple[Optional[float], str]:
    if frame is None:
        return None, "could not read frame 0"
    if not ref_m or ref_m <= 0:
        return None, "flagstick calibration needs ref_m"
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] > _FLAG_V_MIN) & (hsv[:, :, 1] < _FLAG_S_MAX)).astype(np.uint8) * 255
    vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vert)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < _FLAG_MIN_H:
            continue
        sub = mask[y:y + h, x:x + w]
        mean_w = float(np.count_nonzero(sub)) / h
        if h / max(mean_w, 1.0) < _FLAG_MIN_ASPECT:
            continue
        best = max(best, h)
    if best <= 0:
        return None, "flagstick not found"
    return best / ref_m, "flagstick"


def _calibrate(video_path: str, track: Track, spec: CalibrationSpec, seg: Optional[_Seg] = None
               ) -> tuple[Optional[float], str]:
    hint = spec.px_per_meter_hint if (spec.px_per_meter_hint and spec.px_per_meter_hint > 0) else None
    if spec.method == "fixed":
        return (hint, spec.label or "fixed") if hint else (None, "fixed calibration without px_per_meter_hint")
    if spec.method == "ball_size":
        return _ball_size_ppm(track, spec.ball_diameter_m or 0.0)
    if spec.method == "flagstick":
        ppm, why = _flagstick_ppm(_read_first_frame(video_path), spec.ref_m)
    elif spec.method == "drop_height":
        ppm, why = _drop_height_ppm(seg if seg is not None else _segment_side(track), spec.ref_m)
    else:
        ppm, why = None, f"unknown calibration method {spec.method!r}"
    if ppm is not None:
        return ppm, spec.method
    if spec.ball_diameter_m:
        ppm2, how = _ball_size_ppm(track, spec.ball_diameter_m)
        if ppm2 is not None:
            return ppm2, how  # e.g. "ball size (25 cm = 63 px)"
        why = f"{why}; {how}"
    if spec.allow_hint_fallback and hint:
        return hint, f"fixed (fallback: {why})"
    return None, why


BALL_SIZE_MIN_R_PX = 8.0  # below this, +-1 px of edge error is > 12 % of the scale


def _ball_size_ppm(track: Track, diameter_m: float) -> tuple[Optional[float], str]:
    """px_per_meter from the ball's own apparent size (median detected radius over the clip).

    The median is dominated by the frames where the ball is slow or resting, so motion blur barely moves it.
    """
    if diameter_m <= 0:
        return None, "ball-size calibration needs a positive diameter"
    radii = [p[2] for p in track.points if p is not None]
    if len(radii) < MIN_DETECTIONS:
        return None, f"ball-size calibration: ball seen in only {len(radii)} frames"
    r = float(np.median(radii))
    if r < BALL_SIZE_MIN_R_PX:
        return None, f"ball too small to use as a scale (radius {r:.1f} px < {BALL_SIZE_MIN_R_PX:.0f} px)"
    d_px = 2.0 * r
    return d_px / diameter_m, f"ball size ({diameter_m * 100:.0f} cm = {d_px:.0f} px)"


def _drop_height_ppm(seg: _Seg, ref_m: Optional[float]) -> tuple[Optional[float], str]:
    if not ref_m or ref_m <= 0:
        return None, "drop_height calibration needs ref_m"
    if seg.rest is None or seg.n_rest < 3:
        return None, f"drop not found (needs >= 3 stationary frames before release, got {seg.n_rest})"
    if getattr(seg, "c1", None) is None or seg.y_c is None:
        return None, "drop not found (no clear ground contact)"
    h = seg.y_c - float(seg.rest[1])
    if h < 10:
        return None, f"drop height too small ({h:.1f} px)"
    # A drop must leave the hand at ~zero speed. A toss (seen live: PAN 2 flicked the probe ball up and
    # sideways) still has rest frames and a contact, but rest-to-ground is no longer the stated drop height.
    if seg.launch is not None and seg.pre_fit is not None and seg.pre_fit[0] > 0:
        v0 = math.hypot(seg.launch["vx"], seg.launch["vy"])
        v_imp = math.sqrt(2.0 * 2.0 * float(seg.pre_fit[0]) * h)
        if v0 > DROP_MAX_LAUNCH_FRAC * v_imp:
            return None, (f"ball was thrown, not dropped (launch speed {v0 / v_imp:.0%} of impact speed)")
    return h / ref_m, "drop_height"


DROP_MAX_LAUNCH_FRAC = 0.15


def calibrate(video_path: str, track: Track, spec: CalibrationSpec) -> tuple[Optional[float], str]:
    """(px_per_meter, method_used) or (None, failure reason)."""
    seg = _segment_side(track) if spec.method == "drop_height" else None
    return _calibrate(video_path, track, spec, seg)


# =============================================================== measurement
class _Measurement:
    def __init__(self):
        self.params: dict[str, float] = {}
        self.r2: dict[str, float] = {}
        self.reasons: dict[str, str] = {}
        self.ppm: Optional[float] = None
        self.method = ""
        self.calib_reason = ""
        self.seg: Optional[_Seg] = None
        self.n_used = 0
        self.extra: dict = {}

    def put(self, key: str, value: float, r2: float) -> None:
        if value is None or not math.isfinite(value):
            self.fail(key, "non-finite fit")
            return
        self.params[key] = float(value)
        self.r2[key] = float(r2)

    def fail(self, key: str, why: str) -> None:
        self.reasons.setdefault(key, why)


def _measure(video_path: str, track: Track, cal: CalibrationSpec, law_type: str) -> _Measurement:
    m = _Measurement()
    seg = _segment_top(track) if cal.view == "top" else _segment_side(track)
    m.seg = seg
    ppm, how = _calibrate(video_path, track, cal, seg if cal.view != "top" else None)
    if ppm is None:
        m.calib_reason = how
        return m
    m.ppm, m.method = float(ppm), how
    if cal.view == "top":
        _top_params(seg, ppm, m)
    else:
        _side_params(seg, ppm, law_type, m)
    return m


# =============================================================== attribution
def _regime_law(law_type: str, primary_param: str) -> str:
    if primary_param in ("decel_mps2", "roll_decel_mps2"):
        return "friction"
    if primary_param == "g_mps2":
        return "gravity"
    return law_type


def attribute_fault(caption: str, law_type: str, primary_param: str, expected: dict, measured: dict,
                    rewrite_status: str = "ok") -> str:
    """CONCEPTUAL_LLM if PAN 2's plan (caption) did not imply the expected regime, else PERCEPTUAL_MMDIT.

    With rewrite_status == 'fallback_raw' the caption is the raw prompt; the rule is unchanged.
    """
    if primary_param not in (expected or {}):
        return "NONE"
    law = _regime_law(law_type, primary_param)
    want = expected_regime(float(expected[primary_param]), law)
    got = caption_regime(caption or "", law)
    return "PERCEPTUAL_MMDIT" if got == want else "CONCEPTUAL_LLM"


# =============================================================== audits
def _fmt(key: str, v: float) -> str:
    name, unit = _PARAM_INFO.get(key, (key, ""))
    num = f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"
    return f"{num} {unit}".strip()


def _audit(video: VideoResult, track: Track, m: Optional[_Measurement], expected: dict, law_type: str,
           primary: str, cal: CalibrationSpec, label: str, window: Optional[tuple[float, float]],
           tolerance_pct: float, keys: list[str]) -> RolloutAudit:
    i0, i1 = _window_indices(track, window)
    ratio = track.detection_ratio(i0, i1) if track.n_frames else 0.0
    n_det = len(track.detected_indices(i0, i1))
    fps = track.fps or video.fps
    tracked = [[round(i / fps, 4), round(p[0], 2), round(p[1], 2)]
               for i, p in enumerate(track.points) if p is not None]
    base = dict(
        run_id=video.run_id, label=label or video.label, backend=video.backend, seed=video.seed,
        clip_url=config.run_url(video.run_id, "output.mp4"),
        last_frame_url=config.run_url(video.run_id, "last_frame.png"),
        prompt=video.prompt, llm_caption=video.caption, rewrite_status=video.rewrite_status,
        law_type=law_type, primary_param=primary,
        expected_params={k: float(v) for k, v in (expected or {}).items()},
        detection_ratio=round(ratio, 4), fps=fps, n_frames=track.n_frames,
        width=track.width or video.width, height=track.height or video.height,
        tracked_xy=tracked, created_at=config.now_iso())

    def inconclusive(why: str, measured: Optional[dict] = None, r2=None, ppm=None, method="") -> RolloutAudit:
        return RolloutAudit(**base, measured_params=measured or {}, physics_error_pct=None, status="INCONCLUSIVE",
                            fault_source="TRACKING", violation_reason=f"Inconclusive (tracking): {why}",
                            fit_r2=r2, px_per_meter=ppm, calibration_method=method)

    if track.n_frames == 0:
        return inconclusive("could not read video")
    cam = track.camera_motion_px()
    if cam > CAMERA_MOTION_MAX_PX:
        # A moving camera turns pixel motion into fake physics: refuse to measure.
        return RolloutAudit(**base, measured_params={"camera_shift_px": round(cam, 3)}, physics_error_pct=None,
                            status="INCONCLUSIVE", fault_source="TRACKING",
                            violation_reason="camera motion detected")
    if n_det < MIN_DETECTIONS:
        return inconclusive(f"ball detected in {n_det} frames (< {MIN_DETECTIONS})")
    if ratio < MIN_DETECTION_RATIO:
        return inconclusive(f"detection ratio {ratio:.2f} < {MIN_DETECTION_RATIO:.2f}")
    if m is None or m.ppm is None:
        return inconclusive(f"calibration failed — {m.calib_reason if m else 'n/a'}")
    measured = {k: round(m.params[k], 4) for k in keys if k in m.params}
    if primary in m.params and primary not in measured:
        measured[primary] = round(m.params[primary], 4)
    ppm = round(m.ppm, 3)
    if primary not in m.params:
        return inconclusive(m.reasons.get(primary, f"{primary} not measurable"), measured, None, ppm, m.method)
    r2 = round(m.r2[primary], 5)
    if r2 < MIN_FIT_R2:
        return inconclusive(f"fit R² {r2:.3f} < {MIN_FIT_R2}", measured, r2, ppm, m.method)

    value = m.params[primary]
    seg = m.seg
    # ---- expected path (drawn by the UI for every conclusive audit)
    if cal.view == "top":
        dec = expected.get("decel_mps2", m.params.get("decel_mps2", 0.0)) if expected else m.params.get("decel_mps2", 0.0)
        e = (expected or {}).get("restitution_e", m.params.get("restitution_e", 1.0))
        exp_xy = _expected_top(seg, m.ppm, float(dec), float(e), track)
    else:
        g = (expected or {}).get("g_mps2", m.params.get("g_mps2", EARTH_G))
        exp_xy = _expected_side(seg, m.ppm, float(g), track)

    out = dict(base, measured_params=measured, fit_r2=r2, px_per_meter=ppm, calibration_method=m.method,
               expected_xy=exp_xy)
    if not expected or primary not in expected or not expected[primary]:
        name = _PARAM_INFO.get(primary, (primary, ""))[0]
        return RolloutAudit(**out, status="VERIFIED", fault_source="NONE", physics_error_pct=None,
                            violation_reason=f"Measured {name} = {_fmt(primary, value)} (no reference value to score against)")
    exp_v = float(expected[primary])
    signed = (value - exp_v) / abs(exp_v) * 100.0
    err = abs(signed)
    name = _PARAM_INFO.get(primary, (primary, ""))[0]
    if err <= tolerance_pct:
        return RolloutAudit(**out, status="VERIFIED", fault_source="NONE", physics_error_pct=round(err, 2),
                            violation_reason="")

    fault = attribute_fault(video.caption, law_type, primary, expected, measured, video.rewrite_status)
    drift = False
    if primary == "g_mps2" and value > 0 and exp_v > 0:
        drift = abs(math.log(value / EARTH_G)) < abs(math.log(value / exp_v))
    # ---- first violation frame
    fv_frame = fv_s = None
    if exp_xy:
        thr = max(3.0 * track.median_radius(), 0.15 * m.ppm)
        t_launch = exp_xy[0][0]
        for tt, ex, ey in exp_xy[1:]:
            i = int(round(tt * fps))
            if abs(i / fps - tt) > 1e-3 or i <= t_launch * fps or i >= len(track.points):
                continue
            p = track.points[i]
            if p is None:
                continue
            if math.hypot(p[0] - ex, p[1] - ey) > thr:
                fv_frame, fv_s = i, round(i / fps, 3)
                break
    reason = (f"Measured {name} = {_fmt(primary, value)} vs expected {_fmt(primary, exp_v)} ({signed:+.0f}%)")
    if drift:
        reason += " — Earth-prior drift"
    if fv_s is not None:
        reason += f"{'' if drift else ' —'} from t={fv_s:.2f} s"
    law = _regime_law(law_type, primary)
    cap_reg = caption_regime(video.caption or "", law)
    want_reg = expected_regime(exp_v, law)
    src = "PAN 2 rewrite fell back to the raw prompt; " if video.rewrite_status == "fallback_raw" else ""
    if fault == "PERCEPTUAL_MMDIT":
        reason += f". {src}Caption implies the expected '{want_reg}' regime — the renderer did not follow the plan (PERCEPTUAL_MMDIT)."
    else:
        reason += (f". {src}Caption implies '{cap_reg}' instead of the expected '{want_reg}' regime — "
                   f"the plan was wrong (CONCEPTUAL_LLM).")
    return RolloutAudit(**out, status="VIOLATION", fault_source=fault, earth_prior_drift=drift,
                        physics_error_pct=round(err, 2), first_violation_frame=fv_frame,
                        first_violation_s=fv_s, violation_reason=reason)


# ------------------------------------------------------- training-grade quality gate
TRAIN_MIN_R2 = 0.98
TRAIN_MIN_DETECTION = 0.80
TRAIN_MAX_CAMERA_PX = 0.5
TRAIN_POP_IN_FRAMES = 6            # the ball must be in shot from the first quarter second...
TRAIN_EDGE_MARGIN_PX = 24          # ...unless it enters across the frame edge
TRAIN_MAX_DEPTH_RATIO = 1.4        # ball radius p90/p10: larger = it flies toward / away from the camera
TRAIN_SCALE_AGREE = 1.35           # independent scale estimates must agree within 35%


KNOWN_SCALE_MARKERS = ("frame 0", "manual")   # scale given with the start photo, or clicked by a person


def _scale_confirmed(m: "_Measurement", track: Track, cal: CalibrationSpec) -> bool:
    """True when the px/m scale is known (start-photo sidecar, a person's 2-point click) or two independent
    estimates agree. A scale resting on one assumption (e.g. 'PAN 2 drew the ball 25 cm wide') is not."""
    if any(k in (m.method or "") for k in KNOWN_SCALE_MARKERS):
        return True
    rad = track.median_radius()
    if cal.ball_diameter_m and rad >= BALL_SIZE_MIN_R_PX and not m.method.startswith("ball size"):
        bs = 2.0 * rad / cal.ball_diameter_m
        return max(bs, m.ppm) / min(bs, m.ppm) <= TRAIN_SCALE_AGREE
    return False


def quality_issues(track: Track, m: Optional["_Measurement"], cal: CalibrationSpec,
                   i0: int = 0, i1: Optional[int] = None, audit: Optional[RolloutAudit] = None) -> list[str]:
    """Reasons this clip's measurement is NOT trustworthy enough to become a training label ([] = training grade).

    A wrong label is worse than no sample: a pair whose 'violation' is really a tracking artefact teaches the
    model the opposite of the truth. So every check here is conservative.
    """
    out: list[str] = []
    fps = track.fps or 24.0
    if track.competitors:
        out.append(f"{track.competitors} other moving ball(s) in the clip — the measurement could belong to either")
    fs = track.first_seen
    if fs is not None and fs > TRAIN_POP_IN_FRAMES:
        x, y, r = track.points[fs]
        edge = min(x, y, track.width - x, track.height - y)
        if edge > TRAIN_EDGE_MARGIN_PX + 2 * r:
            out.append(f"ball appears from nowhere at t={fs / fps:.2f} s (not in shot at the start)")
    det = [(i, track.points[i]) for i in track.detected_indices(i0, i1)]
    steps = [(math.hypot(b[0] - a[0], b[1] - a[1]) / (j - i), j) for (i, a), (j, b) in zip(det, det[1:]) if j - i <= 3]
    if steps:
        med = float(np.median([d for d, _ in steps]))
        r = track.median_radius()
        jumps = [j for d, j in steps if d > max(90.0, 6.0 * r) and d > 4.0 * max(med, 1.0)]
        if jumps:
            out.append(f"ball teleports at t={jumps[0] / fps:.2f} s (a jump no thrown ball makes)")
    radii = [p[2] for _, p in det]
    if radii and float(np.median(radii)) >= 6.0:
        lo, hi = np.percentile(radii, [10, 90])
        if lo > 0 and hi / lo > TRAIN_MAX_DEPTH_RATIO:
            out.append(f"ball size changes {hi / lo:.2f}× — it moves toward/away from the camera, "
                       f"so a side-view fit is biased")
    if track.camera_motion_px() > TRAIN_MAX_CAMERA_PX:
        out.append(f"camera drifts {track.camera_motion_px():.2f} px/frame")
    if track.n_frames and track.detection_ratio(i0, i1) < TRAIN_MIN_DETECTION:
        out.append(f"ball tracked in only {track.detection_ratio(i0, i1):.0%} of frames")
    if m is not None and m.ppm:
        r2 = max(m.r2.values()) if m.r2 else 0.0
        if m.r2 and r2 < TRAIN_MIN_R2:
            out.append(f"fit R² {r2:.3f} < {TRAIN_MIN_R2} (trajectory is not a clean arc)")
        rad = track.median_radius()
        if cal.ball_diameter_m and rad >= BALL_SIZE_MIN_R_PX and not m.method.startswith("ball size"):
            bs = 2.0 * rad / cal.ball_diameter_m
            if max(bs, m.ppm) / min(bs, m.ppm) > TRAIN_SCALE_AGREE:
                out.append(f"scale disagrees: {m.method} gives {m.ppm:.0f} px/m, the ball's size gives {bs:.0f} px/m")
        elif audit is not None and audit.backend == "reactor" and not _scale_confirmed(m, track, cal):
            # (the mock renderer draws its flagstick / ball at exact sizes by construction: its scale is known)
            # An unconfirmed scale can still carry a VIOLATION label if the miss is too big for any plausible
            # scale error (±35%) to explain; a VERIFIED label always needs a confirmed scale.
            pp = audit.primary_param
            meas, exp = audit.measured_params.get(pp), audit.expected_params.get(pp)
            robust = False
            if audit.status == "VIOLATION" and meas and exp and meas > 0 and exp > 0:
                band = math.log(TRAIN_SCALE_AGREE) + math.log(1.0 + VERIFY_TOLERANCE_PCT / 100.0)
                robust = abs(math.log(meas / exp)) > band
            if not robust:
                out.append(f"scale rests on one assumption ({m.method}) with no second check — "
                           f"{'the miss is within what a scale error could cause' if audit.status == 'VIOLATION' else 'cannot certify a pass'}")
    return out


def _keys_for(law_type: str, view: str, primary: str) -> list[str]:
    keys = list(_CARD_KEYS.get((law_type, view), []))
    if primary not in keys:
        keys.append(primary)
    return keys


def _graded(audit: RolloutAudit, track: Track, m, cal: CalibrationSpec, i0: int, i1) -> RolloutAudit:
    audit.track_method = track.method
    if audit.status == "INCONCLUSIVE":
        audit.training_grade = False
        audit.quality_issues = [audit.violation_reason or "measurement inconclusive"] + \
            quality_issues(track, None, cal, i0, i1)[:2]
    else:
        audit.quality_issues = quality_issues(track, m, cal, i0, i1, audit)
        audit.training_grade = not audit.quality_issues
    return audit


def _track_mode(mode: str, hsv_lo) -> str:
    return "color" if hsv_lo is not None else mode


def audit_rollout(video: VideoResult, expected_params: dict[str, float], law_type: str, primary_param: str,
                  calibration: CalibrationSpec, label: str = "", analysis_window_s: Optional[tuple[float, float]] = None,
                  tolerance_pct: float = VERIFY_TOLERANCE_PCT, hsv_lo=None, hsv_hi=None,
                  track_mode: str = "color") -> RolloutAudit:
    """Track -> calibrate -> fit -> compare measured[primary] vs expected.

    hsv_lo/hsv_hi override the default neon-orange range (set by the UI's click-the-ball picker).
    """
    track = track_ball(video.video_path, hsv_lo or TRACK_HSV_LO, hsv_hi or TRACK_HSV_HI,
                       mode=_track_mode(track_mode, hsv_lo))
    i0, i1 = _window_indices(track, analysis_window_s)
    tw = _windowed(track, i0, i1) if analysis_window_s else track
    m = _measure(video.video_path, tw, calibration, law_type) if track.n_frames else None
    audit = _audit(video, track, m, expected_params or {}, law_type, primary_param, calibration, label,
                   analysis_window_s, tolerance_pct, _keys_for(law_type, calibration.view, primary_param))
    return _graded(audit, track, m, calibration, i0, i1)


def extract_card(video: VideoResult, source: SourceSpec, card_id: str, scenario_id: str,
                 hsv_lo=None, hsv_hi=None, track_mode: str = "color") -> tuple[Optional[PhysicsCard], RolloutAudit]:
    """Measure a source clip's law. Returns (card or None if INCONCLUSIVE, probe audit)."""
    cal = source.calibration
    track = track_ball(video.video_path, hsv_lo or TRACK_HSV_LO, hsv_hi or TRACK_HSV_HI,
                       mode=_track_mode(track_mode, hsv_lo))
    window = source.analysis_window_s
    i0, i1 = _window_indices(track, window)
    tw = _windowed(track, i0, i1) if window else track
    m = _measure(video.video_path, tw, cal, source.law_type) if track.n_frames else None
    keys = _keys_for(source.law_type, cal.view, source.primary_param)
    audit = _audit(video, track, m, dict(source.reference_params), source.law_type, source.primary_param, cal,
                   source.label or video.label, window, VERIFY_TOLERANCE_PCT, keys)
    audit = _graded(audit, track, m, cal, i0, i1)
    if audit.status == "INCONCLUSIVE" or m is None:
        return None, audit
    params = {k: round(m.params[k], 4) for k in keys if k in m.params}
    r2 = audit.fit_r2 if audit.fit_r2 is not None else m.r2.get(source.primary_param, 0.0)
    card = PhysicsCard(
        id=card_id, name=source.card_name, source_world=source.world, law_type=source.law_type,
        params=params, confidence_r2=float(r2), px_per_meter=round(m.ppm, 3), frozen=True,
        scenario_id=scenario_id, source_key=source.key, source_run_id=video.run_id,
        calibration_method=m.method, notes=_card_notes(source.law_type, cal.view, params, m, r2),
        created_at=config.now_iso())
    return card, audit


def _card_notes(law_type: str, view: str, p: dict, m: _Measurement, r2: float) -> str:
    n = m.n_used
    e = f", e = {p['restitution_e']:.2f}" if "restitution_e" in p else ""
    if view == "top" and law_type == "friction":
        return f"decel = {p.get('decel_mps2', float('nan')):.3f} m/s² from {n} sliding frames, R²={r2:.3f}"
    if view == "top":
        nb, na = m.extra.get("rail_frames", (0, 0))
        return f"e = {p.get('restitution_e', float('nan')):.2f} from rail bounce ({nb}+{na} frames), R²={r2:.3f}"
    if law_type == "strike_bounce":
        roll = f", roll {p['roll_decel_mps2']:.2f} m/s²" if "roll_decel_mps2" in p else ""
        return (f"v = {p.get('launch_speed_mps', float('nan')):.2f} m/s @ {p.get('launch_angle_deg', float('nan')):.1f}°, "
                f"g = {p.get('g_mps2', float('nan')):.2f} m/s²{e}{roll} from {n} flight frames, R²={r2:.3f}")
    return f"g = {p.get('g_mps2', float('nan')):.2f} m/s²{e} from {n} flight frames, R²={r2:.3f}"
