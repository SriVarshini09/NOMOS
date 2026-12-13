"""PAN 2 clients.

* MockPAN2Client   - renders a synthetic 1248x704 / 24 fps clip whose neon-orange ball obeys TRUE
                     physics chosen from the prompt (see CONTRACT.md "Mock world behaviour").
                     The only module allowed to read scene_constants.MOCK_WORLDS.
* ReactorPAN2Client - live FastPAN2 over the Reactor HTTP API (httpx, synchronous, defensive).

Both write data/runs/<run_id>/{output.mp4,last_frame.png,result.json,request.json} and return a
schemas.VideoResult.  Neither writes audit.json (the pipeline does).

`python -m backend.pan2_client --preview` writes one preview frame per scene to data/_test/.
"""
from __future__ import annotations

import json
import threading
import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import cv2
import numpy as np

from . import config
from .prompt_hints import detect_scene, keyword_gravity, parse_explicit, phrase
from .scene_constants import (
    BALL_BGR,
    BALL_HSV_HI,
    BALL_HSV_LO,
    BOUNCE_TANGENTIAL_RETENTION,
    FPS,
    H,
    MOCK_DEFAULTS,
    MOCK_WORLDS,
    ROLL_THRESHOLD_MPS,
    SCENES,
    W,
)
from .schemas import VideoResult
from .video_io import save_png, write_mp4

log = logging.getLogger(__name__)

MOCK_MODEL = "mock/pan2-synthetic"


class PAN2Error(RuntimeError):
    """Any failure talking to (or rendering for) PAN 2."""


class PAN2Client(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str, seconds: int = 5, seed: int = 1000,
                 starting_image: Optional[str] = None, label: str = "") -> VideoResult: ...


# =====================================================================================
# live credit cap: data/live_budget.json {"remaining": N, "log": [...]} (absent file = no cap)
# =====================================================================================
_BUDGET_LOCK = threading.Lock()


def live_budget_path() -> Path:
    return Path(config.DATA_DIR) / "live_budget.json"


def live_budget() -> Optional[int]:
    p = live_budget_path()
    if not p.exists():
        return None
    try:
        return int(json.loads(p.read_text(encoding="utf-8")).get("remaining", 0))
    except Exception:
        return 0                                  # unreadable ledger = spend nothing


def spend_live_budget(label: str) -> None:
    """Take one live generation from the ledger BEFORE the paid POST; refuse at zero."""
    with _BUDGET_LOCK:
        p = live_budget_path()
        if not p.exists():
            return
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            raise PAN2Error("live budget ledger unreadable — refusing to spend a live generation")
        left = int(doc.get("remaining", 0))
        if left <= 0:
            raise PAN2Error("live generation budget used up (data/live_budget.json) — no paid call made")
        doc["remaining"] = left - 1
        doc.setdefault("log", []).append({"at": config.now_iso(), "label": label, "remaining_after": left - 1})
        p.write_text(json.dumps(doc, indent=1), encoding="utf-8")


# =====================================================================================
# result.json parsing (shared)
# =====================================================================================
def _find_messages(obj: Any, depth: int = 0) -> Optional[list]:
    if depth > 6:
        return None
    if isinstance(obj, dict):
        msgs = obj.get("messages")
        if isinstance(msgs, list):
            return msgs
        for v in obj.values():
            found = _find_messages(v, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_messages(v, depth + 1)
            if found is not None:
                return found
    return None


def parse_result_json(result: dict) -> tuple[str, str]:
    """(caption, rewrite_status) from a Reactor result.json; ("", "unknown") if absent."""
    msgs = _find_messages(result) if isinstance(result, (dict, list)) else None
    for msg in msgs or []:
        if not isinstance(msg, dict) or msg.get("type") != "clip_generated":
            continue
        data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
        clip = data.get("clip") if isinstance(data.get("clip"), dict) else {}
        caption = clip.get("caption", data.get("caption", "")) or ""
        status = clip.get("rewrite_status", data.get("rewrite_status", "unknown")) or "unknown"
        return str(caption), str(status)
    return "", "unknown"


# =====================================================================================
# Mock physics
# =====================================================================================
SIDE_SCENES = ("golf_earth", "golf_moon", "moon_drop", "dome_drop", "dome_shot")
TOP_SCENES = ("ice_slide", "rail_bounce", "ice_putt")
_SIDE_PRIOR_WORLD = {"golf_earth": "earth", "golf_moon": "earth", "moon_drop": "moon",
                     "dome_drop": "dome", "dome_shot": "earth"}
_SIDE_DEFAULT_SPEED = {"golf_earth": MOCK_DEFAULTS["earth_swing_speed_mps"],
                       "golf_moon": MOCK_DEFAULTS["earth_swing_speed_mps"],
                       "dome_shot": MOCK_DEFAULTS["dome_vanilla_swing_speed_mps"]}
_TOP_PRIOR_WORLD = {"ice_slide": "ice", "rail_bounce": "ice", "ice_putt": "carpet_prior"}
_TOP_DEFAULT_SPEED = {"ice_slide": MOCK_DEFAULTS["ice_slide_speed_mps"],
                      "rail_bounce": MOCK_DEFAULTS["rail_bounce_speed_mps"],
                      "ice_putt": MOCK_DEFAULTS["vanilla_putt_speed_mps"]}
JITTER_PCT = 2.0


def mirror_aim_deg(scene: str) -> float:
    """Aim (deg from +x toward screen-up) that banks off the top rail into target_px with e = 1."""
    sc = SCENES[scene]
    sx, sy = sc["start_px"]
    tx, ty = sc["target_px"]
    y_ref = sc["rail_y_px"] + sc["puck_r_px"]
    ty_m = 2.0 * y_ref - ty
    return math.degrees(math.atan2(sy - ty_m, tx - sx))


def resolve_physics(scene: str, prompt: str, seed: int) -> dict[str, Any]:
    """Physics the mock renders: explicit phrase numbers > g keyword > scene prior, then +-2 % jitter."""
    sc = SCENES[scene]
    ex = parse_explicit(prompt)
    kw = keyword_gravity(prompt)
    rng = np.random.default_rng(seed)
    jit = {k: float(1.0 + rng.uniform(-JITTER_PCT / 100, JITTER_PCT / 100)) for k in ("g", "decel", "e", "speed")}
    nominal: dict[str, float] = {}
    sources: dict[str, str] = {}

    def pick(key: str, ex_key: Optional[str], default: float, kw_val: Optional[float] = None) -> None:
        if ex_key and ex_key in ex:
            nominal[key], sources[key] = float(ex[ex_key]), "explicit"
        elif kw_val is not None:
            nominal[key], sources[key] = float(kw_val), "keyword"
        else:
            nominal[key], sources[key] = float(default), "scene_prior"

    if sc["view"] == "side":
        world_name = _SIDE_PRIOR_WORLD[scene]
        world = MOCK_WORLDS[world_name]
        pick("g_mps2", "g_mps2", world["g"], kw)
        pick("restitution_e", "restitution_e", world["e_ground"])
        pick("roll_decel_mps2", "decel_mps2", world["roll_decel"])
        if "drop_x_px" not in sc:
            pick("launch_speed_mps", "launch_speed_mps", _SIDE_DEFAULT_SPEED[scene])
            pick("launch_angle_deg", "launch_angle_deg", MOCK_DEFAULTS["earth_swing_angle_deg"])
    else:
        world_name = _TOP_PRIOR_WORLD[scene]
        world = MOCK_WORLDS[world_name]
        pick("decel_mps2", "decel_mps2", world["decel"])
        pick("restitution_e", "restitution_e", world["e_rail"])
        pick("launch_speed_mps", "launch_speed_mps", _TOP_DEFAULT_SPEED[scene])
        if scene == "ice_putt":
            aim_default = mirror_aim_deg(scene)
        elif scene == "rail_bounce":
            aim_default = MOCK_DEFAULTS["rail_bounce_aim_deg"]
        else:
            aim_default = MOCK_DEFAULTS["ice_slide_aim_deg"]
        aim_key = "aim_angle_deg" if "aim_angle_deg" in ex else ("launch_angle_deg" if "launch_angle_deg" in ex else None)
        pick("aim_angle_deg", aim_key, aim_default)
        if sources["aim_angle_deg"] == "scene_prior" and scene == "ice_putt":
            sources["aim_angle_deg"] = "mirror_geometry"

    actual = dict(nominal)
    for key, jk in (("g_mps2", "g"), ("roll_decel_mps2", "decel"), ("decel_mps2", "decel"),
                    ("restitution_e", "e"), ("launch_speed_mps", "speed")):
        if key in actual:
            actual[key] = actual[key] * jit[jk]
    if "restitution_e" in actual:
        actual["restitution_e"] = float(min(max(actual["restitution_e"], 0.0), 1.0))
    if "g_mps2" in actual:
        actual["g_mps2"] = max(actual["g_mps2"], 1e-3)
    return {"params": actual, "nominal": nominal, "sources": sources, "jitter": jit,
            "prior_world": world_name, "explicit": ex, "g_keyword": kw}


def simulate_side_frames(scene: str, p: dict[str, float], n_frames: int, fps: float = FPS,
                         substeps: int = 20) -> tuple[np.ndarray, list[dict]]:
    """Ball-centre pixel positions for every frame + event list (exact contact times)."""
    sc = SCENES[scene]
    ppm, r = float(sc["ppm"]), float(sc["ball_r_px"])
    rest_y = float(sc["ground_y_px"]) - r
    g, e, a_roll = p["g_mps2"], p["restitution_e"], p["roll_decel_mps2"]
    wall_m = sc["max_x_px"] / ppm if sc.get("max_x_px") else None
    if "drop_x_px" in sc:
        st = {"x": sc["drop_x_px"] / ppm, "h": float(sc["drop_height_m"]), "vx": 0.0, "vy": 0.0, "mode": "fly"}
        t0 = float(sc["release_time_s"])
    else:
        th = math.radians(p["launch_angle_deg"])
        v = p["launch_speed_mps"]
        st = {"x": sc["tee_x_px"] / ppm, "h": 0.0, "vx": v * math.cos(th), "vy": v * math.sin(th), "mode": "fly"}
        t0 = float(sc["launch_time_s"])
    events: list[dict] = [{"t": t0, "type": "start"}]

    def wall_check(t: float) -> None:
        if wall_m is not None and st["vx"] > 0 and st["x"] > wall_m:
            st["x"] = wall_m - e * (st["x"] - wall_m)
            st["vx"] = -e * st["vx"]
            events.append({"t": t, "type": "wall"})

    def advance(t: float, dt: float) -> None:
        rem = dt
        guard = 0
        while rem > 1e-12 and guard < 100:
            guard += 1
            if st["mode"] == "fly":
                vy, h = st["vy"], st["h"]
                tau = (vy + math.sqrt(max(vy * vy + 2.0 * g * h, 0.0))) / g
                if tau <= rem:
                    st["x"] += st["vx"] * tau
                    vy_imp = vy - g * tau
                    st["h"] = 0.0
                    t_c = t + (dt - rem) + tau
                    st["vx"] *= BOUNCE_TANGENTIAL_RETENTION
                    reb = e * abs(vy_imp)
                    events.append({"t": t_c, "type": "contact", "impact_vy": vy_imp, "rebound_vy": reb})
                    if reb < ROLL_THRESHOLD_MPS:
                        st["mode"], st["vy"] = "roll", 0.0
                        events.append({"t": t_c, "type": "roll"})
                    else:
                        st["vy"] = reb
                    wall_check(t_c)
                    rem -= tau
                    continue
                st["x"] += st["vx"] * rem
                st["h"] = h + vy * rem - 0.5 * g * rem * rem
                st["vy"] = vy - g * rem
                wall_check(t + dt)
                rem = 0.0
            elif st["mode"] == "roll":
                s = abs(st["vx"])
                sgn = 1.0 if st["vx"] >= 0 else -1.0
                if s <= 1e-12:
                    st["mode"], st["vx"] = "rest", 0.0
                    events.append({"t": t + (dt - rem), "type": "stop"})
                    rem = 0.0
                elif a_roll > 0 and s <= a_roll * rem:
                    st["x"] += sgn * s * s / (2.0 * a_roll)
                    st["vx"], st["mode"] = 0.0, "rest"
                    events.append({"t": t + (dt - rem) + s / a_roll, "type": "stop"})
                    wall_check(t + dt)
                    rem = 0.0
                else:
                    st["x"] += sgn * (s * rem - 0.5 * a_roll * rem * rem)
                    st["vx"] = sgn * (s - a_roll * rem)
                    wall_check(t + dt)
                    rem = 0.0
            else:
                rem = 0.0

    pos = np.zeros((n_frames, 2), np.float64)
    t = t0
    h_sub = 1.0 / (fps * substeps)
    for i in range(n_frames):
        ti = i / fps
        while t < ti - 1e-12:
            dt = min(h_sub, ti - t)
            advance(t, dt)
            t += dt
        pos[i] = (st["x"] * ppm, rest_y - st["h"] * ppm)
    return pos, events


def simulate_top_frames(scene: str, p: dict[str, float], n_frames: int, fps: float = FPS,
                        substeps: int = 20) -> tuple[np.ndarray, list[dict]]:
    """Puck-centre pixel positions per frame (top view) + events. Top rail only (shared rule)."""
    sc = SCENES[scene]
    ppm = float(sc["ppm"])
    a = max(float(p["decel_mps2"]), 0.0)
    e = p["restitution_e"]
    y_rail = (sc["rail_y_px"] + sc["puck_r_px"]) / ppm
    aim = math.radians(p["aim_angle_deg"])
    st = {"x": sc["start_px"][0] / ppm, "y": sc["start_px"][1] / ppm, "s": float(p["launch_speed_mps"]),
          "ux": math.cos(aim), "uy": -math.sin(aim)}
    t0 = float(sc["push_time_s"])
    events: list[dict] = [{"t": t0, "type": "start"}]

    def advance(t: float, dt: float) -> None:
        rem = dt
        guard = 0
        while rem > 1e-12 and st["s"] > 0 and guard < 100:
            guard += 1
            s = st["s"]
            t_stop = s / a if a > 0 else math.inf
            tau_end = min(rem, t_stop)
            d_end = s * tau_end - 0.5 * a * tau_end * tau_end
            dist = (st["y"] - y_rail) / (-st["uy"]) if st["uy"] < -1e-12 else math.inf
            dist = max(dist, 0.0)
            if dist <= d_end:
                if a > 0:
                    tau = (s - math.sqrt(max(s * s - 2.0 * a * dist, 0.0))) / a
                else:
                    tau = dist / s
                st["x"] += st["ux"] * dist
                st["y"] += st["uy"] * dist
                s_hit = max(s - a * tau, 0.0)
                vx, vy = st["ux"] * s_hit, -e * st["uy"] * s_hit
                ns = math.hypot(vx, vy)
                st["s"] = ns
                if ns > 0:
                    st["ux"], st["uy"] = vx / ns, vy / ns
                events.append({"t": t + (dt - rem) + tau, "type": "rail", "speed_in": s_hit, "speed_out": ns})
                rem -= tau
                continue
            st["x"] += st["ux"] * d_end
            st["y"] += st["uy"] * d_end
            if tau_end >= t_stop - 1e-15:
                st["s"] = 0.0
                events.append({"t": t + (dt - rem) + t_stop, "type": "stop"})
            else:
                st["s"] = s - a * tau_end
            rem -= tau_end

    pos = np.zeros((n_frames, 2), np.float64)
    t = t0
    h_sub = 1.0 / (fps * substeps)
    for i in range(n_frames):
        ti = i / fps
        while t < ti - 1e-12:
            dt = min(h_sub, ti - t)
            advance(t, dt)
            t += dt
        pos[i] = (st["x"] * ppm, st["y"] * ppm)
    return pos, events


# =====================================================================================
# Mock rendering helpers
# =====================================================================================
_BG_CACHE: dict[str, np.ndarray] = {}


def _vgrad(n: int, c0, c1, width: int = W) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None, None]
    c0 = np.array(c0, np.float32)[None, None, :]
    c1 = np.array(c1, np.float32)[None, None, :]
    return np.broadcast_to(c0 * (1 - t) + c1 * t, (n, width, 3)).copy()


def _lowfreq(rng, h: int, w: int, cy: int, cx: int) -> np.ndarray:
    small = rng.standard_normal((cy, cx)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _blend_mask(img: np.ndarray, mask: np.ndarray, color, alpha: float = 1.0) -> None:
    m = (np.clip(mask, 0, 1) * alpha)[..., None]
    img[:] = img * (1 - m) + np.array(color, np.float32)[None, None, :] * m


def _ip(x: float, y: float) -> tuple[int, int]:
    return int(round(x)), int(round(y))


def _draw_flagstick(img: np.ndarray, sc: dict) -> None:
    fx, gy = sc["flag_x_px"], sc["ground_y_px"]
    hpx = int(round(sc["flag_height_m"] * sc["ppm"]))
    # hole + soft shadow at the base
    cv2.ellipse(img, (fx, gy + 1), (13, 4), 0, 0, 360, (30, 42, 30), -1, cv2.LINE_AA)
    img[gy - hpx:gy, fx - 3:fx + 3] = 255.0                      # exactly 6 px x hpx px, pure white
    flag = np.array([[fx + 3, gy - hpx + 1], [fx + 3, gy - hpx + 44], [fx + 78, gy - hpx + 22]], np.int32)
    cv2.fillPoly(img, [flag], (205, 95, 25), cv2.LINE_AA)        # blue flag
    cv2.polylines(img, [flag], True, (160, 70, 15), 1, cv2.LINE_AA)


def _bg_golf_earth() -> np.ndarray:
    rng = np.random.default_rng(11)
    sc = SCENES["golf_earth"]
    hz = 440
    img = np.zeros((H, W, 3), np.float32)
    img[:hz] = _vgrad(hz, (178, 112, 42), (238, 212, 172))
    # clouds (kept high so the flagstick top stays on clear sky)
    mask = np.zeros((hz, W), np.float32)
    for _ in range(6):
        cx, cy = int(rng.integers(60, W - 60)), int(rng.integers(50, 200))
        for _ in range(5):
            cv2.ellipse(mask, (cx + int(rng.integers(-70, 70)), cy + int(rng.integers(-12, 12))),
                        (int(rng.integers(35, 85)), int(rng.integers(12, 26))), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 14)
    _blend_mask(img[:hz], mask * 0.85, (250, 248, 246))
    # distant hills + tree line
    xs = np.arange(W, dtype=np.float32)
    hill = hz - 34 - 16 * np.sin(xs / 190 + 1.0) - 9 * np.sin(xs / 71 + 0.3)
    trees = hz - 10 - 9 * np.abs(np.sin(xs / 13.0) * np.sin(xs / 37.0 + 1)) - 4 * np.abs(np.sin(xs / 5.3))
    rows = np.arange(hz, dtype=np.float32)[:, None]
    img[:hz][rows >= hill[None, :]] = (88, 128, 82)
    img[:hz][rows >= trees[None, :]] = (52, 92, 48)
    # grass with perspective mowing stripes and texture
    n = H - hz
    grass = _vgrad(n, (66, 128, 58), (60, 168, 80))
    yy = np.arange(n, dtype=np.float32)[:, None]
    band = (np.floor(7.0 * np.log1p(yy / 10.0)) % 2) * 2 - 1
    grass *= (1.0 + 0.045 * band)[..., None]
    grass *= (1.0 + 0.05 * _lowfreq(rng, n, W, 12, 40))[..., None]
    noise = rng.normal(0, 7, (n, W)).astype(np.float32)
    grass[..., 1] += noise
    grass[..., 0] += noise * 0.5
    grass[..., 2] += noise * 0.4
    img[hz:] = grass
    for _ in range(1800):
        y = int(rng.integers(hz + 30, H))
        x = int(rng.integers(0, W))
        ln = 2 + int((y - hz) / n * 9)
        col = (40, 115, 45) if rng.random() < 0.5 else (85, 190, 100)
        cv2.line(img, (x, y), (x + int(rng.integers(-2, 3)), y - ln), col, 1, cv2.LINE_AA)
    # putting green around the flag
    gm = np.zeros((H, W), np.float32)
    cv2.ellipse(gm, (sc["flag_x_px"], sc["ground_y_px"] + 4), (250, 30), 0, 0, 360, 1.0, -1)
    gm = cv2.GaussianBlur(gm, (0, 0), 6)
    _blend_mask(img, gm * 0.7, (88, 186, 104))
    _draw_flagstick(img, sc)
    return np.clip(img, 0, 255).astype(np.uint8)


def _moon_base(rng, flag: bool) -> np.ndarray:
    hz = 430
    img = np.zeros((H, W, 3), np.float32)
    img[:hz] = (7, 6, 6)
    for _ in range(260):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, hz - 40))
        b = float(rng.integers(110, 255))
        if rng.random() < 0.12:
            cv2.circle(img, (x, y), 1, (b, b, b), -1, cv2.LINE_AA)
        else:
            img[y, x] = (min(255.0, b + 8), b, b)
    # Earth (small, blue/white) high on the left
    ex, ey, er = 250, 105, 24
    cv2.circle(img, (ex, ey), er, (205, 125, 40), -1, cv2.LINE_AA)
    disk = np.zeros((H, W), np.float32)
    cv2.circle(disk, (ex, ey), er - 1, 1.0, -1, cv2.LINE_AA)
    clouds = np.zeros((H, W), np.float32)
    for dx, dy, ax, ay in ((-8, -10, 12, 4), (6, 2, 14, 5), (-4, 12, 10, 3), (10, -14, 7, 3)):
        cv2.ellipse(clouds, (ex + dx, ey + dy), (ax, ay), 15, 0, 360, 1.0, -1, cv2.LINE_AA)
    _blend_mask(img, cv2.GaussianBlur(clouds, (0, 0), 1.5) * disk, (245, 245, 245), 0.9)
    shade = np.zeros((H, W), np.float32)
    cv2.circle(shade, (ex - 12, ey - 4), er + 2, 1.0, -1, cv2.LINE_AA)
    term = cv2.GaussianBlur(np.clip(disk - shade, 0, 1), (0, 0), 3) * disk
    img *= (1 - 0.8 * term)[..., None]
    # distant ridge
    xs = np.arange(W, dtype=np.float32)
    ridge = hz - 30 - 22 * np.sin(xs / 230 + 2.0) - 10 * np.sin(xs / 57) - 6 * np.abs(np.sin(xs / 19))
    rows = np.arange(hz, dtype=np.float32)[:, None]
    rmask = rows >= ridge[None, :]
    ridge_img = _vgrad(hz, (74, 70, 70), (104, 100, 100))
    img[:hz][rmask] = ridge_img[rmask]
    # regolith
    n = H - hz
    ground = _vgrad(n, (111, 108, 108), (155, 152, 152))
    ground *= (1.0 + 0.07 * _lowfreq(rng, n, W, 10, 30))[..., None]
    ground += rng.normal(0, 6, (n, W)).astype(np.float32)[..., None]
    img[hz:] = ground
    for _ in range(16):
        y = int(rng.integers(hz + 15, H - 8))
        x = int(rng.integers(0, W))
        k = (y - hz) / n
        ax = int(rng.integers(14, 60) * (0.4 + k))
        ay = max(3, int(ax * 0.26))
        cv2.ellipse(img, (x, y), (ax, ay), 0, 0, 360, (95, 92, 92), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y + 1), (ax, ay), 0, 20, 160, (175, 172, 172), 2, cv2.LINE_AA)
        cv2.ellipse(img, (x, y - 1), (int(ax * 0.85), max(2, int(ay * 0.7))), 0, 200, 340, (80, 78, 78), 2, cv2.LINE_AA)
    for _ in range(300):
        y = int(rng.integers(hz + 5, H))
        x = int(rng.integers(0, W))
        rr = 1 + int((y - hz) / n * 3)
        c = float(rng.integers(70, 120))
        cv2.circle(img, (x, y), rr, (c + 2, c, c), -1, cv2.LINE_AA)
    return img


def _bg_golf_moon() -> np.ndarray:
    img = _moon_base(np.random.default_rng(13), flag=True)
    _draw_flagstick(img, SCENES["golf_moon"])
    return np.clip(img, 0, 255).astype(np.uint8)


def _bg_moon_drop() -> np.ndarray:
    img = _moon_base(np.random.default_rng(17), flag=False)
    return np.clip(img, 0, 255).astype(np.uint8)


def _bg_dome() -> np.ndarray:
    rng = np.random.default_rng(19)
    img = _vgrad(H, (121, 118, 118), (178, 176, 176))
    img *= (1.0 + 0.02 * _lowfreq(rng, H, W, 6, 10))[..., None]
    cx, cy, ax, ay = 624, 1010, 1000, 560          # floor/wall boundary ellipse (top at y=450)
    # wall ribs converging to the dome apex above the frame
    for k in range(-5, 6):
        pts = []
        for y in range(-10, 600, 10):
            frac = (y + 320) / (450 + 320)
            pts.append((624 + k * 190 * frac, y))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (135, 132, 132), 2, cv2.LINE_AA)
    for k, yy in enumerate((120, 250, 360)):
        cv2.ellipse(img, (cx, cy + 300 - k * 10), (ax + 420 - k * 130, ay + 880 - yy * 2 + 300), 0, 180, 360,
                    (152, 150, 150), 2, cv2.LINE_AA)
    floor = np.zeros((H, W), np.float32)
    cv2.ellipse(floor, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    fl = _vgrad(H, (131, 128, 128), (168, 166, 166))
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    spot = np.exp(-(((xx - 624) / 520) ** 2 + ((yy - 640) / 160) ** 2))
    fl *= (1.0 + 0.08 * spot)[..., None]
    fl += rng.normal(0, 3, (H, W)).astype(np.float32)[..., None]
    m = floor[..., None]
    img = img * (1 - m) + fl * m
    # ambient-occlusion shadow along the base of the wall + boundary line
    ao = np.zeros((H, W), np.float32)
    cv2.ellipse(ao, (cx, cy), (ax, ay), 0, 180, 360, 1.0, 14)
    ao = cv2.GaussianBlur(ao, (0, 0), 9)
    img *= (1 - 0.18 * np.clip(ao, 0, 1))[..., None]
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 180, 360, (107, 104, 104), 3, cv2.LINE_AA)
    img += rng.normal(0, 2, (H, W)).astype(np.float32)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


_ICE_BOTTOM_PX = 664   # top edge of the bottom board (visual only; physics uses the top rail)


def _bg_ice(scene: str) -> np.ndarray:
    rng = np.random.default_rng(23)
    sc = SCENES[scene]
    rail = sc["rail_y_px"]
    img = np.empty((H, W, 3), np.float32)
    img[:] = (244, 237, 227)
    img *= (1.0 + 0.012 * _lowfreq(rng, H, W, 8, 14))[..., None]
    cool = np.clip(_lowfreq(rng, H, W, 5, 9), 0, None)
    img[..., 2] -= 6 * cool
    img[..., 1] -= 3 * cool
    # scratches
    sl = np.zeros((H, W), np.float32)
    for _ in range(260):
        x, y = int(rng.integers(0, W)), int(rng.integers(rail, _ICE_BOTTOM_PX))
        rad = int(rng.integers(80, 900))
        a0 = float(rng.uniform(0, 360))
        cv2.ellipse(sl, (x, y), (rad, rad), 0, a0, a0 + float(rng.uniform(2, 14)), float(rng.uniform(0.3, 1.0)), 1,
                    cv2.LINE_AA)
    img -= (sl * 26)[..., None]
    # faint blue rink line
    lm = np.zeros((H, W), np.float32)
    cv2.line(lm, (624, rail), (624, _ICE_BOTTOM_PX), 1.0, 7)
    _blend_mask(img, cv2.GaussianBlur(lm, (0, 0), 1.2), (210, 150, 95), 0.35)
    img += rng.normal(0, 1.5, (H, W)).astype(np.float32)[..., None]
    # boards
    img[:rail] = _vgrad(rail, (95, 48, 22), (125, 66, 32))
    img[rail - 4:rail] = (228, 226, 222)
    img[_ICE_BOTTOM_PX:] = _vgrad(H - _ICE_BOTTOM_PX, (125, 66, 32), (95, 48, 22))
    img[_ICE_BOTTOM_PX:_ICE_BOTTOM_PX + 4] = (228, 226, 222)
    # 1.0 m scale bar on the bottom board (bottom-left corner)
    blen = int(round(sc["scale_bar_m"] * sc["ppm"]))
    x0, yb = 40, 686
    cv2.rectangle(img, (x0, yb - 3), (x0 + blen - 1, yb + 2), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, yb - 9), (x0 + 2, yb + 8), (255, 255, 255), -1)
    cv2.rectangle(img, (x0 + blen - 3, yb - 9), (x0 + blen - 1, yb + 8), (255, 255, 255), -1)
    if scene == "ice_putt":
        tx, ty = sc["target_px"]
        tr = int(round(sc["target_r_m"] * sc["ppm"]))
        fill = np.zeros((H, W), np.float32)
        cv2.circle(fill, (tx, ty), tr, 1.0, -1, cv2.LINE_AA)
        _blend_mask(img, fill, (215, 120, 150), 0.18)
        cv2.circle(img, (tx, ty), tr, (200, 60, 120), 5, cv2.LINE_AA)
        cv2.circle(img, (tx, ty), max(4, tr // 3), (200, 60, 120), 2, cv2.LINE_AA)
        cv2.circle(img, (tx, ty), 4, (200, 60, 120), -1, cv2.LINE_AA)
    out = np.clip(img, 0, 255).astype(np.uint8)
    cv2.putText(out, "1 m", (x0 + blen + 12, yb + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def scene_background(scene: str) -> np.ndarray:
    """Static background plate for a scene (cached; callers must copy before drawing)."""
    if scene not in _BG_CACHE:
        if scene == "golf_earth":
            bg = _bg_golf_earth()
        elif scene == "golf_moon":
            bg = _bg_golf_moon()
        elif scene == "moon_drop":
            bg = _bg_moon_drop()
        elif scene in ("dome_drop", "dome_shot"):
            bg = _bg_dome()
        else:
            bg = _bg_ice(scene)
        _BG_CACHE[scene] = bg
    return _BG_CACHE[scene]


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _swing_phi(t: float, t_hit: float, phi_hit: float, phi_back: float, phi_follow: float) -> float:
    """Club angle (deg from straight down, + toward +x) for a back-swing / down-swing / follow-through."""
    t_back0, t_top = max(0.0, t_hit - 0.7), t_hit - 0.3
    if t < t_back0:
        return phi_hit
    if t < t_top:
        return phi_hit + (phi_back - phi_hit) * _smooth((t - t_back0) / (t_top - t_back0))
    if t < t_hit:
        u = (t - t_top) / (t_hit - t_top)
        return phi_back + (phi_hit - phi_back) * u * u
    if t < t_hit + 0.35:
        u = (t - t_hit) / 0.35
        return phi_hit + (phi_follow - phi_hit) * (1 - (1 - u) ** 2)
    return phi_follow


def _polar(o: tuple[float, float], phi_deg: float, length: float) -> tuple[float, float]:
    p = math.radians(phi_deg)
    return o[0] + length * math.sin(p), o[1] + length * math.cos(p)


def _draw_golfer(img: np.ndarray, t: float, sc: dict, helmet: bool) -> None:
    gy = sc["ground_y_px"]
    tee = sc["tee_x_px"]
    r = sc["ball_r_px"]
    hip = (tee - 58, gy - 78)
    sh = (tee - 42, gy - 138)
    navy, shirt, dark = (92, 44, 22), (170, 138, 104), (74, 70, 70)
    cv2.line(img, _ip(*hip), (tee - 74, gy - 2), navy, 10, cv2.LINE_AA)
    cv2.line(img, _ip(*hip), (tee - 40, gy - 2), navy, 10, cv2.LINE_AA)
    cv2.line(img, (tee - 84, gy - 2), (tee - 66, gy - 2), dark, 6, cv2.LINE_AA)
    cv2.line(img, (tee - 46, gy - 2), (tee - 28, gy - 2), dark, 6, cv2.LINE_AA)
    cv2.line(img, _ip(*hip), _ip(*sh), shirt, 16, cv2.LINE_AA)
    head = (sh[0] + 13, sh[1] - 19)
    if helmet:
        cv2.circle(img, _ip(*head), 17, (210, 205, 205), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(head[0]) + 5, int(head[1])), (10, 8), 0, 0, 360, (60, 40, 25), -1, cv2.LINE_AA)
    else:
        cv2.circle(img, _ip(*head), 13, (182, 175, 175), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(head[0]), int(head[1]) - 4), (14, 8), 0, 180, 360, navy, -1, cv2.LINE_AA)
        cv2.line(img, (int(head[0]), int(head[1]) - 5), (int(head[0]) + 19, int(head[1]) - 3), navy, 3, cv2.LINE_AA)
    contact = (tee - r - 3, gy - 6)
    R = math.hypot(contact[0] - sh[0], contact[1] - sh[1])
    phi_hit = math.degrees(math.atan2(contact[0] - sh[0], contact[1] - sh[1]))
    phi = _swing_phi(t, sc["launch_time_s"], phi_hit, -150.0, 155.0)
    arm_len = 0.43 * R
    hands = _polar(sh, phi, arm_len)
    wrist = -25.0 * math.sin(math.radians(min(max(phi_hit - phi, 0.0), 160.0)) / 2) if phi < phi_hit else 0.0
    club_end = _polar(hands, phi + wrist, R - arm_len)
    cv2.line(img, _ip(*sh), _ip(*hands), shirt, 7, cv2.LINE_AA)
    cv2.line(img, _ip(*hands), _ip(*club_end), (165, 160, 160), 3, cv2.LINE_AA)
    p = math.radians(phi + wrist)
    toe = (club_end[0] + 11 * math.cos(p), club_end[1] - 11 * math.sin(p))
    cv2.line(img, _ip(*club_end), _ip(*toe), (90, 85, 85), 6, cv2.LINE_AA)
    cv2.circle(img, _ip(*hands), 5, (220, 215, 215), -1, cv2.LINE_AA)


def _draw_astronaut(img: np.ndarray, t: float, sc: dict) -> None:
    gy = sc["ground_y_px"]
    r = sc["ball_r_px"]
    bx = sc["drop_x_px"]
    by = gy - r - sc["drop_height_m"] * sc["ppm"]
    suit, suit2, dark, visor = (230, 226, 226), (184, 178, 178), (88, 82, 82), (58, 36, 22)
    cx = bx - 165
    cv2.rectangle(img, (cx - 75, int(by) + 45), (cx - 42, int(by) + 195), suit2, -1, cv2.LINE_AA)   # backpack
    cv2.line(img, (cx - 20, gy - 175), (cx - 30, gy - 16), suit, 34, cv2.LINE_AA)
    cv2.line(img, (cx + 20, gy - 175), (cx + 26, gy - 16), suit, 34, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 55, gy - 22), (cx - 8, gy), dark, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx + 2, gy - 22), (cx + 50, gy), dark, -1, cv2.LINE_AA)
    top = int(by) + 30
    cv2.rectangle(img, (cx - 50, top), (cx + 52, gy - 165), suit, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 50, top), (cx + 52, gy - 165), suit2, 2, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 22, top + 40), (cx + 22, top + 78), (150, 120, 95), -1, cv2.LINE_AA)  # chest panel
    cv2.rectangle(img, (cx - 14, top + 48), (cx + 14, top + 56), (205, 160, 90), -1, cv2.LINE_AA)
    hc = (cx + 6, top - 34)
    cv2.circle(img, hc, 46, suit, -1, cv2.LINE_AA)
    cv2.circle(img, hc, 46, suit2, 2, cv2.LINE_AA)
    cv2.ellipse(img, (hc[0] + 12, hc[1] + 2), (30, 24), 0, 0, 360, visor, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hc[0] + 4, hc[1] - 8), (14, 7), -20, 180, 300, (200, 170, 140), 2, cv2.LINE_AA)
    # far arm hanging
    cv2.line(img, (cx - 40, top + 22), (cx - 52, top + 150), suit2, 22, cv2.LINE_AA)
    # holding arm: glove beside the ball until release, then the arm relaxes down
    t_rel = sc["release_time_s"]
    held = (bx - r - 10, by + 4)
    rest = (cx + 70, top + 150)
    u = _smooth((t - t_rel - 0.12) / 0.8) if t > t_rel else 0.0
    if t > t_rel:   # open hand slightly first
        held = (held[0] - 10 * min(1.0, (t - t_rel) / 0.12), held[1])
    glove = (held[0] + (rest[0] - held[0]) * u, held[1] + (rest[1] - held[1]) * u)
    shoulder = (cx + 42, top + 22)
    cv2.line(img, shoulder, _ip(*glove), suit, 24, cv2.LINE_AA)
    cv2.circle(img, _ip(*glove), 13, (156, 150, 150), -1, cv2.LINE_AA)


def _draw_robot_arm(img: np.ndarray, t: float, sc: dict) -> None:
    gy = sc["ground_y_px"]
    r = sc["ball_r_px"]
    bx = sc["drop_x_px"]
    by = int(round(gy - r - sc["drop_height_m"] * sc["ppm"]))
    metal, joint, dark = (158, 152, 152), (90, 84, 84), (116, 110, 110)
    base_x = bx - 180
    cv2.rectangle(img, (base_x - 45, gy - 30), (base_x + 45, gy + 4), joint, -1, cv2.LINE_AA)
    shoulder = (base_x, gy - 270)
    elbow = (base_x + 80, by - 85)
    wrist = (bx, by - r - 32)
    cv2.line(img, (base_x, gy - 30), shoulder, metal, 26, cv2.LINE_AA)
    cv2.line(img, shoulder, elbow, metal, 20, cv2.LINE_AA)
    cv2.line(img, elbow, wrist, metal, 16, cv2.LINE_AA)
    for j, rad in ((shoulder, 17), (elbow, 14), (wrist, 11)):
        cv2.circle(img, j, rad, joint, -1, cv2.LINE_AA)
    cv2.rectangle(img, (bx - 22, by - r - 26), (bx + 22, by - r - 12), dark, -1, cv2.LINE_AA)
    t_rel = sc["release_time_s"]
    gap = r + 4 + (12 * _smooth((t - t_rel) / 0.15) if t > t_rel else 0.0)
    for s in (-1, 1):
        x = int(round(bx + s * gap))
        cv2.line(img, (bx + s * 18, by - r - 14), (x, by - r + 2), dark, 5, cv2.LINE_AA)
        cv2.line(img, (x, by - r + 2), (x - s * 3, by + 6), dark, 5, cv2.LINE_AA)


def _draw_club_arm(img: np.ndarray, t: float, sc: dict) -> None:
    gy = sc["ground_y_px"]
    r = sc["ball_r_px"]
    tee = sc["tee_x_px"]
    metal, joint = (156, 150, 150), (90, 84, 84)
    pivot = (tee - 55, gy - 240)
    col_x = tee - 150
    cv2.rectangle(img, (col_x - 34, gy - 22), (col_x + 34, gy + 4), joint, -1, cv2.LINE_AA)
    cv2.line(img, (col_x, gy - 22), (col_x, pivot[1]), metal, 20, cv2.LINE_AA)
    cv2.line(img, (col_x, pivot[1]), pivot, metal, 16, cv2.LINE_AA)
    contact = (tee - r - 3, gy - 7)
    R = math.hypot(contact[0] - pivot[0], contact[1] - pivot[1])
    phi_hit = math.degrees(math.atan2(contact[0] - pivot[0], contact[1] - pivot[1]))
    phi = _swing_phi(t, sc["launch_time_s"], phi_hit, -105.0, 125.0)
    end = _polar(pivot, phi, R)
    cv2.line(img, pivot, _ip(*end), (170, 165, 165), 5, cv2.LINE_AA)
    p = math.radians(phi)
    toe = (end[0] + 16 * math.cos(p), end[1] - 16 * math.sin(p))
    cv2.line(img, _ip(*end), _ip(*toe), (86, 80, 80), 9, cv2.LINE_AA)
    cv2.circle(img, pivot, 13, joint, -1, cv2.LINE_AA)


def _draw_ice_stick(img: np.ndarray, t: float, sc: dict, aim_deg: float) -> None:
    t_push = sc["push_time_s"]
    if t > t_push + 0.6:
        return
    r = sc["puck_r_px"]
    sx, sy = sc["start_px"]
    a = math.radians(aim_deg)
    ux, uy = math.cos(a), -math.sin(a)
    if t < t_push - 0.4:
        gap = 70.0
    elif t <= t_push:
        u = (t - (t_push - 0.4)) / 0.4
        gap = 70.0 * (1 - u * u)
    else:
        gap = -18.0 * _smooth((t - t_push) / 0.15) + 90.0 * _smooth((t - t_push - 0.2) / 0.4)
    c = (sx - ux * (r + 4 + gap), sy - uy * (r + 4 + gap))
    px, py = -uy, ux
    navy = (88, 42, 22)
    b0 = (c[0] + px * 20, c[1] + py * 20)
    b1 = (c[0] - px * 20, c[1] - py * 20)
    cv2.line(img, _ip(*b0), _ip(*b1), navy, 9, cv2.LINE_AA)
    rot = math.radians(25)
    dx = -(ux * math.cos(rot) - uy * math.sin(rot))
    dy = -(ux * math.sin(rot) + uy * math.cos(rot))
    cv2.line(img, _ip(*c), _ip(c[0] + dx * 260, c[1] + dy * 260), (70, 40, 28), 7, cv2.LINE_AA)


def _soft_shadow(img: np.ndarray, x: float, y: float, ax: float, ay: float, alpha: float) -> None:
    pad = int(ax + 3 * ay + 6)
    x0, x1 = max(int(x) - pad, 0), min(int(x) + pad, W)
    y0, y1 = max(int(y) - pad, 0), min(int(y) + pad, H)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(m, (int(round(x)) - x0, int(round(y)) - y0), (max(1, int(ax)), max(1, int(ay))), 0, 0, 360, 1.0, -1,
                cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), max(1.5, ay * 0.7))
    roi = img[y0:y1, x0:x1].astype(np.float32)
    roi *= (1.0 - alpha * m)[..., None]
    img[y0:y1, x0:x1] = roi.astype(np.uint8)


def _draw_ball(img: np.ndarray, x: float, y: float, r: float) -> None:
    def circ(cx, cy, rad, col):
        cv2.circle(img, (int(round(cx * 16)), int(round(cy * 16))), max(1, int(round(rad * 16))), col, -1,
                   cv2.LINE_AA, shift=4)
    circ(x, y, r, (0, 95, 228))
    circ(x - 0.12 * r, y - 0.12 * r, 0.8 * r, BALL_BGR)
    circ(x - 0.35 * r, y - 0.35 * r, 0.3 * r, (70, 165, 255))


def _inpaint_plate(path: str) -> Optional[np.ndarray]:
    """Starting image as a background plate with any ball-coloured blob removed (None if unusable)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_HSV_LO, BALL_HSV_HI)
    if mask.any():
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        img = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)
        if cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), BALL_HSV_LO, BALL_HSV_HI).any():
            return None
    return img


# =====================================================================================
# Mock captions (simulated PAN 2 LLM rewrite)
# =====================================================================================
def _ts(t: float) -> str:
    return f"{t:.1f}s"


def _stated(ex: dict[str, float], keys: tuple[str, ...]) -> str:
    parts = [phrase(k, ex[k]) for k in keys if k in ex]
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _gravity_regime(scene: str, res: dict) -> str:
    ex, kw = res["explicit"], res["g_keyword"]
    if "g_mps2" in ex:
        return "low" if ex["g_mps2"] < 6.0 else "earth"
    if kw is not None:
        return "low" if kw < 6.0 else "earth"
    if scene == "golf_moon":
        return "low"           # the LLM "knows" the Moon; the renderer keeps the Earth prior
    if scene in ("golf_earth", "dome_shot"):
        return "earth"
    return "low" if res["params"]["g_mps2"] < 6.0 else "earth"   # probes describe what happens


def mock_caption(scene: str, res: dict, events: list[dict], seconds: int) -> str:
    sc = SCENES[scene]
    ex = res["explicit"]
    end = _ts(float(seconds))
    contacts = [ev["t"] for ev in events if ev["type"] == "contact"]
    rails = [ev["t"] for ev in events if ev["type"] == "rail"]
    stops = [ev["t"] for ev in events if ev["type"] == "stop" and ev["t"] <= seconds]
    if sc["view"] == "side" and "drop_x_px" not in sc:
        t0 = sc["launch_time_s"]
        land = contacts[0] if contacts and contacts[0] <= seconds else None
        low = _gravity_regime(scene, res) == "low"
        if scene == "dome_shot":
            actor, where, ball = ("A golf club swings and strikes the bright neon-orange ball", "on the gray floor",
                                  "ball")
        else:
            actor = "A golfer swings smoothly and strikes the bright neon-orange golf ball"
            where, ball = ("in the gray lunar dust", "golf ball") if scene == "golf_moon" else ("on the grass", "golf ball")
        s = f"0.0s–{_ts(t0)}: {actor}. "
        stated = _stated(ex, ("launch_speed_mps", "launch_angle_deg", "g_mps2"))
        span = f"{_ts(t0)}–{_ts(land) if land else end}"
        if stated:
            arc = "floats along a slow, high arc" if low else "arcs quickly"
            s += f"{span}: The {ball} launches with a {stated} and {arc}"
        elif scene == "golf_moon" and low:
            s += (f"{span}: The {ball} floats upward in the Moon's low gravity, drifting slowly along a long, "
                  f"high arc")
        elif low:
            s += f"{span}: The {ball} drifts slowly along a high arc in the reduced gravity"
        elif scene == "dome_shot":
            s += f"{span}: The {ball} launches at about {res['params']['launch_angle_deg']:.0f} degrees and arcs under normal gravity"
        else:
            s += (f"{span}: The {ball} launches at about {res['params']['launch_angle_deg']:.0f} degrees and arcs "
                  f"quickly under Earth gravity")
        if land is None:
            return s + f" and is still in the air as the clip ends."
        bounce = _stated(ex, ("restitution_e", "decel_mps2"))
        tail = f" (a {bounce})" if bounce else ""
        if low:
            return s + f". {_ts(land)}–{end}: It lands softly {where}, bounces slowly{tail} and settles."
        return s + f". {_ts(land)}–{end}: It bounces sharply {where}{tail} and rolls to a stop."
    if sc["view"] == "side":   # drops
        t0 = sc["release_time_s"]
        land = contacts[0] if contacts and contacts[0] <= seconds else None
        low = _gravity_regime(scene, res) == "low"
        if scene == "moon_drop":
            s = "0.0s–0.5s: An astronaut holds the bright neon-orange sphere at shoulder height and releases it. "
            obj, floor = "sphere", "the gray lunar dust"
        else:
            s = "0.0s–0.5s: A gray robotic arm holds the bright neon-orange ball 1.5 m above the floor and releases it. "
            obj, floor = "ball", "the gray floor"
        span = f"{_ts(t0)}–{_ts(land) if land else end}"
        after = f" around {land - t0:.1f}s after release" if land else ""
        stated = _stated(ex, ("g_mps2",))
        if stated:
            s += f"{span}: The {obj} falls with a {stated} and lands on {floor}{after}."
        elif low and scene == "moon_drop":
            s += f"{span}: The {obj} falls very slowly in 1/6 lunar gravity and lands softly in {floor}{after}."
        elif low:
            s += f"{span}: The {obj} falls slowly, as if in reduced gravity, and lands on {floor}{after}."
        else:
            s += f"{span}: The {obj} falls quickly under normal gravity and hits {floor}{after}."
        if land:
            e_txt = _stated(ex, ("restitution_e",))
            how = "bounces slowly a few times" if low else "bounces a few times"
            s += f" {_ts(land)}–{end}: It {how}{' (a ' + e_txt + ')' if e_txt else ''} and settles."
        return s
    # top view
    t0 = sc["push_time_s"]
    stop = stops[0] if stops else None
    rail = rails[0] if rails and rails[0] <= seconds else None
    s = f"0.0s–{_ts(t0)}: The bright neon-orange puck rests on the rink, seen from an overhead camera. "
    if scene == "ice_putt" and "decel_mps2" not in ex:
        s += (f"{_ts(t0)}–{_ts(stop) if stop else end}: A stick pushes the puck toward the top rail to bank it "
              f"into the target. It slows quickly, as if on rough felt, and stops short of the rail.")
        return s
    stated = _stated(ex, ("launch_speed_mps", "aim_angle_deg", "decel_mps2"))
    with_txt = f" with a {stated}" if stated else ""
    if scene == "ice_slide":
        s += f"{_ts(t0)}–{_ts(stop) if stop else end}: A stick pushes it and the puck glides across the smooth ice{with_txt}, "
        s += f"slowly coming to rest at {_ts(stop)}." if stop else "still sliding slowly as the clip ends."
        return s
    e_txt = _stated(ex, ("restitution_e",))
    s += f"{_ts(t0)}: A stick pushes the puck, which glides across the ice{with_txt} toward the top rail"
    if rail is not None:
        s += f", bounces off the rail at {_ts(rail)}{' (a ' + e_txt + ')' if e_txt else ''}"
    if scene == "ice_putt":
        s += " and slides down toward the blue target circle"
    else:
        s += " and slides on across the ice"
    s += f", coming to rest at {_ts(stop)}." if stop else " as the clip ends."
    return s


# =====================================================================================
# MockPAN2Client
# =====================================================================================
@dataclass
class MockRender:
    scene: str
    frames: list[np.ndarray]
    truth: dict[str, Any]
    caption: str


class MockPAN2Client(PAN2Client):
    """Deterministic synthetic PAN 2: true physics chosen from the prompt (CONTRACT.md 'Mock world')."""
    name = "mock"

    def __init__(self, substeps: int = 20, pixel_noise_sigma: float = 2.0, position_noise_px: float = 0.25):
        self.substeps = substeps
        self.pixel_noise_sigma = pixel_noise_sigma
        self.position_noise_px = position_noise_px

    # ---------------------------------------------------------------- physics only
    def simulate(self, prompt: str, seconds: int = 5, seed: int = 1000) -> dict[str, Any]:
        scene = detect_scene(prompt)
        fallback = scene not in SCENES
        if fallback:
            scene = "golf_earth"
        n = int(seconds) * FPS + 1
        res = resolve_physics(scene, prompt, seed)
        sc = SCENES[scene]
        if sc["view"] == "side":
            pos, events = simulate_side_frames(scene, res["params"], n, FPS, self.substeps)
            t0 = sc.get("release_time_s", sc.get("launch_time_s"))
        else:
            pos, events = simulate_top_frames(scene, res["params"], n, FPS, self.substeps)
            t0 = sc["push_time_s"]
        first_contact = next((ev["t"] for ev in events if ev["type"] in ("contact", "rail")), None)
        truth = {
            "scene": scene,
            "scene_fallback": fallback,
            "view": sc["view"],
            "seed": seed,
            "prior_world": res["prior_world"],
            "params": {k: round(float(v), 6) for k, v in res["params"].items()},
            "nominal_params": res["nominal"],
            "param_sources": res["sources"],
            "jitter": {k: round(v, 6) for k, v in res["jitter"].items()},
            "explicit": res["explicit"],
            "g_keyword": res["g_keyword"],
            "ppm": sc["ppm"],
            "start_time_s": t0,
            "first_contact_time_s": first_contact,
            "first_contact_after_start_s": (first_contact - t0) if first_contact is not None else None,
            "events": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev.items()} for ev in events],
            "fps": FPS,
            "n_frames": n,
            "trajectory_px": [[round(float(x), 3), round(float(y), 3)] for x, y in pos],
        }
        truth.update({k: round(float(v), 6) for k, v in res["params"].items()})
        return {"truth": truth, "res": res, "pos": pos, "events": events, "scene": scene, "n": n}

    # ---------------------------------------------------------------- render (no disk I/O)
    def render(self, prompt: str, seconds: int = 5, seed: int = 1000,
               starting_image: Optional[str] = None) -> MockRender:
        sim = self.simulate(prompt, seconds, seed)
        scene, pos, n, res = sim["scene"], sim["pos"], sim["n"], sim["res"]
        sc = SCENES[scene]
        truth = sim["truth"]
        plate = None
        if starting_image and scene == "dome_shot" and Path(starting_image).exists():
            plate = _inpaint_plate(starting_image)
        truth["starting_image_used_as_plate"] = plate is not None
        bg = plate if plate is not None else scene_background(scene)
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7919])
        plates = []
        for _ in range(3):
            noise = rng.normal(0.0, self.pixel_noise_sigma, (H, W, 1)).astype(np.float32)
            plates.append(np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8))
        jitter_xy = rng.normal(0.0, self.position_noise_px, (n, 2))
        side = sc["view"] == "side"
        r = sc["ball_r_px"] if side else sc["puck_r_px"]
        frames: list[np.ndarray] = []
        for i in range(n):
            t = i / FPS
            f = plates[i % 3].copy()
            x, y = pos[i] + jitter_xy[i]
            if side:
                gy = sc["ground_y_px"]
                hpx = max(0.0, (gy - r) - y)
                k = 1.0 + hpx / 300.0
                _soft_shadow(f, x, gy - 1, r * 1.5 * k, max(3.0, r * 0.42 * k), 0.55 / (1.0 + hpx / 120.0))
                if scene in ("golf_earth", "golf_moon"):
                    _draw_golfer(f, t, sc, helmet=(scene == "golf_moon"))
                elif scene == "moon_drop":
                    _draw_astronaut(f, t, sc)
                elif scene == "dome_drop":
                    _draw_robot_arm(f, t, sc)
                elif scene == "dome_shot":
                    _draw_club_arm(f, t, sc)
            else:
                _soft_shadow(f, x + 3, y + 4, r * 1.05, r * 1.05, 0.25)
                _draw_ice_stick(f, t, sc, res["params"]["aim_angle_deg"])
            _draw_ball(f, x, y, r)
            frames.append(f)
        caption = mock_caption(scene, res, sim["events"], seconds)
        return MockRender(scene=scene, frames=frames, truth=truth, caption=caption)

    # ---------------------------------------------------------------- full generate
    def generate(self, prompt: str, seconds: int = 5, seed: int = 1000,
                 starting_image: Optional[str] = None, label: str = "") -> VideoResult:
        r = self.render(prompt, seconds, seed, starting_image)
        run_id = config.new_run_id(label or r.scene, seed)
        rd = config.run_dir(run_id)
        video_path = rd / "output.mp4"
        codec = write_mp4(r.frames, video_path, FPS)
        last_path = rd / "last_frame.png"
        save_png(r.frames[-1], last_path)
        r.truth["codec"] = codec
        result = {
            "id": f"mock-{run_id}",
            "status": "succeeded",
            "messages": [{"type": "clip_generated",
                          "data": {"clip": {"rewrite_status": "ok", "caption": r.caption}}}],
            "mock": True,
            "mock_truth": r.truth,
        }
        result_path = rd / "result.json"
        result_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        request = {"backend": "mock", "model": MOCK_MODEL,
                   "input": {"prompt": prompt, "seconds": seconds, "seed": seed,
                             "starting_frame": str(starting_image) if starting_image else None},
                   "label": label, "created_at": config.now_iso()}
        (rd / "request.json").write_text(json.dumps(request, indent=1, ensure_ascii=False), encoding="utf-8")
        caption, status = parse_result_json(result)
        return VideoResult(
            run_id=run_id, run_dir=str(rd), video_path=str(video_path), last_frame_path=str(last_path),
            result_json_path=str(result_path), prompt=prompt, seed=seed, seconds=seconds,
            starting_image=str(starting_image) if starting_image else None, backend="mock",
            generation_id=f"mock-{run_id}", caption=caption, rewrite_status=status, fps=float(FPS),
            width=W, height=H, n_frames=len(r.frames), label=label, created_at=config.now_iso(),
        )


# =====================================================================================
# ReactorPAN2Client (live FastPAN2)
# =====================================================================================
_SUCCESS = {"succeeded", "success", "successful", "completed", "complete", "done", "finished", "ready"}
_FAILURE = {"failed", "failure", "error", "errored", "canceled", "cancelled", "rejected", "expired",
            "timeout", "timed_out", "aborted"}
_RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504}
def fit_frame(img: np.ndarray, focus_y: float = 0.5) -> np.ndarray:
    """Centre-crop to the W:H video aspect, then resize to W x H (a real photo must not be stretched).

    focus_y (0 = top, 1 = bottom) picks which horizontal band survives when a tall/square photo is cropped.
    """
    h, w = img.shape[:2]
    target = W / H
    if abs(w / h - target) > 1e-3:
        if w / h > target:                      # too wide: crop the sides
            nw = int(round(h * target))
            x0 = (w - nw) // 2
            img = img[:, x0:x0 + nw]
        else:                                   # too tall: keep a band around focus_y
            nh = int(round(w / target))
            y0 = int(round(min(max(focus_y * h - nh / 2, 0), h - nh)))
            img = img[y0:y0 + nh, :]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_MAX_UPLOAD = 64 * 1024 * 1024


def _find_key(obj: Any, keys: tuple[str, ...], depth: int = 0) -> Optional[Any]:
    """First value for any of `keys` (in priority order), top level first, then nested dicts."""
    if not isinstance(obj, dict) or depth > 5:
        return None
    for k in keys:
        if k in obj and obj[k] not in (None, ""):
            return obj[k]
    for nest in ("data", "file", "generation", "result", "output"):
        if isinstance(obj.get(nest), dict):
            found = _find_key(obj[nest], keys, depth + 1)
            if found is not None:
                return found
    return None


def _collect_urls(obj: Any, path: tuple[str, ...] = (), ctx: str = "", depth: int = 0) -> list[tuple[str, str]]:
    """[(context string, url)] for every http(s) string in a JSON tree."""
    out: list[tuple[str, str]] = []
    if depth > 12:
        return out
    if isinstance(obj, dict):
        hints = " ".join(str(obj[k]) for k in ("name", "type", "kind", "filename", "file_name", "mime_type",
                                               "content_type", "role") if isinstance(obj.get(k), str))
        for k, v in obj.items():
            out.extend(_collect_urls(v, path + (str(k),), (ctx + " " + hints).strip(), depth + 1))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_collect_urls(v, path + (str(i),), ctx, depth + 1))
    elif isinstance(obj, str) and obj.startswith(("http://", "https://")):
        out.append((("/".join(path) + " " + ctx).lower(), obj))
    return out


def _classify_url(context: str, url: str) -> Optional[str]:
    if any(w in context for w in ("starting", "start_frame", "input", "upload", "presigned")):
        return None
    up = urlparse(url).path.lower()
    if any(w in context or w in up for w in ("last_frame", "lastframe", "last-frame", "final_frame")):
        return "last_frame.png"
    if up.endswith((".mp4", ".mov", ".webm", ".m4v")) or any(w in context for w in ("video", "mp4")):
        return "output.mp4"
    if up.endswith(".json") or any(w in context for w in ("result", "json", "metadata")):
        return "result.json"
    if up.endswith((".png", ".jpg", ".jpeg", ".webp")) or any(w in context for w in ("image", "frame", "png",
                                                                                       "thumbnail")):
        return "last_frame.png"
    return None


def _status_of(body: Any) -> str:
    s = _find_key(body, ("status", "state"))
    return str(s).strip().lower() if isinstance(s, (str, int)) else ""


def _retry_after(resp: Any, default: Optional[float]) -> Optional[float]:
    try:
        val = resp.headers.get("Retry-After")
        return max(0.0, float(val)) if val is not None else default
    except (TypeError, ValueError):
        return default


def _video_props(path: Path) -> tuple[float, int, int, int, Optional[np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0, 0, 0, None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or float(FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, last = 0, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n, last = n + 1, f
    cap.release()
    if last is not None:
        h, w = last.shape[:2]
    return fps, w, h, n, last


class ReactorPAN2Client(PAN2Client):
    """Live FastPAN2 via the Reactor API (upload -> submit -> poll -> download immediately)."""
    name = "reactor"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: Optional[str] = None,
                 http_client: Any = None, transport: Any = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, timeout_s: float = 900.0,
                 default_poll_s: float = 5.0, max_retries: int = 6, request_timeout_s: float = 120.0):
        import httpx  # local import so the mock path never needs it
        # only a client on the real network spends live credits (tests inject a fake transport / http client)
        self._metered = http_client is None and transport is None

        self._httpx = httpx
        self._api_key = (api_key if api_key is not None else config.reactor_api_key()).strip()
        self.base_url = (base_url or config.reactor_base_url()).rstrip("/")
        self.model = model or config.reactor_model()
        self._client = http_client or httpx.Client(transport=transport, timeout=request_timeout_s,
                                                   follow_redirects=True)
        self._sleep = sleep
        self._clock = clock
        self.timeout_s = timeout_s
        self.default_poll_s = default_poll_s
        self.max_retries = max_retries

    def __repr__(self) -> str:  # never expose the key
        return f"ReactorPAN2Client(base_url={self.base_url!r}, model={self.model!r}, key_set={bool(self._api_key)})"

    # ------------------------------------------------------------ http helpers
    def _is_api_url(self, url: str) -> bool:
        return url.startswith(self.base_url + "/")

    def _send(self, method: str, url: str, *, auth: bool, json_body: Any = None, content: Optional[bytes] = None,
              headers: Optional[dict[str, str]] = None) -> Any:
        hdrs = dict(headers or {})
        if auth:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
            hdrs.setdefault("Accept", "application/json")
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.request(method, url, headers=hdrs, json=json_body, content=content)
            except self._httpx.TransportError as exc:
                last_err = f"network error ({type(exc).__name__})"
                delay = min(2.0 ** attempt, 30.0)
            else:
                if resp.status_code in _RETRY_STATUSES and attempt < self.max_retries:
                    delay = _retry_after(resp, None)
                    delay = min(2.0 ** attempt, 30.0) if delay is None else min(delay, 120.0)
                    log.warning("PAN2 %s %s -> HTTP %s, retrying in %.1fs", method, urlparse(url).path,
                                resp.status_code, delay)
                else:
                    return resp
            if attempt >= self.max_retries:
                break
            self._sleep(delay)
        raise PAN2Error(f"{method} {urlparse(url).path} failed after {self.max_retries + 1} attempts: {last_err}")

    @staticmethod
    def _json(resp: Any, what: str) -> Any:
        try:
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            raise PAN2Error(f"{what}: response is not JSON (HTTP {resp.status_code}): {resp.text[:200]!r}") from exc

    @staticmethod
    def _check(resp: Any, what: str, ok: tuple[int, ...] = (200, 201, 202, 204)) -> None:
        if resp.status_code not in ok and not (200 <= resp.status_code < 300):
            raise PAN2Error(f"{what} failed: HTTP {resp.status_code}: {resp.text[:300]}")

    # ------------------------------------------------------------ upload
    def _prepare_image(self, path: Path, rd: Path) -> tuple[bytes, str, str, Path]:
        if not path.exists():
            raise PAN2Error(f"starting image not found: {path}")
        mime = _MIME.get(path.suffix.lower())
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise PAN2Error(f"starting image unreadable: {path}")
        size_ok = img.shape[:2] == (H, W)
        if mime and size_ok and path.stat().st_size < _MAX_UPLOAD:
            return path.read_bytes(), mime, path.name, path
        if not size_ok:
            img = fit_frame(img)
        out = rd / "starting_frame.png"
        cv2.imwrite(str(out), img)
        data = out.read_bytes()
        if len(data) >= _MAX_UPLOAD:
            out = rd / "starting_frame.jpg"
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            return out.read_bytes(), "image/jpeg", out.name, out
        return data, "image/png", out.name, out

    def upload_starting_image(self, path: str | Path, rd: Path) -> tuple[str, Path]:
        data, mime, name, used = self._prepare_image(Path(path), rd)
        resp = self._send("POST", f"{self.base_url}/files", auth=True,
                          json_body={"name": name, "size": len(data), "mime_type": mime})
        self._check(resp, "POST /files")
        body = self._json(resp, "POST /files")
        file_id = _find_key(body, ("file_id", "id"))
        url = _find_key(body, ("presigned_url", "upload_url", "url"))
        if not file_id or not isinstance(url, str):
            raise PAN2Error(f"POST /files: could not find file id / presigned url in response keys "
                            f"{sorted(body) if isinstance(body, dict) else type(body).__name__}")
        put = self._send("PUT", url, auth=False, content=data, headers={"Content-Type": mime})
        self._check(put, "PUT presigned upload")
        log.info("PAN2 uploaded starting frame %s (%d bytes) as %s", name, len(data), file_id)
        return str(file_id), used

    # ------------------------------------------------------------ download
    def _download(self, url: str, dest: Path) -> bool:
        try:
            resp = self._send("GET", url, auth=self._is_api_url(url))
        except PAN2Error as exc:
            log.warning("PAN2 download of %s failed: %s", dest.name, exc)
            return False
        if not (200 <= resp.status_code < 300) or not resp.content:
            log.warning("PAN2 download of %s failed: HTTP %s", dest.name, resp.status_code)
            return False
        dest.write_bytes(resp.content)
        return True

    # ------------------------------------------------------------ generate
    def generate(self, prompt: str, seconds: int = 5, seed: int = 1000,
                 starting_image: Optional[str] = None, label: str = "") -> VideoResult:
        if not self._api_key:
            raise PAN2Error("REACTOR_API_KEY is not set: cannot call live PAN 2 (set it in .env or use "
                            "PAN2_BACKEND=mock)")
        if self._metered:
            spend_live_budget(label)
        run_id = config.new_run_id(label or "pan2", seed)
        rd = config.run_dir(run_id)
        file_id, used_image = None, None
        if starting_image:
            file_id, used_image = self.upload_starting_image(starting_image, rd)
        inp: dict[str, Any] = {"prompt": prompt, "seconds": int(seconds), "seed": int(seed)}
        if file_id:
            inp["starting_frame"] = file_id
        payload = {"model": self.model, "input": inp}
        request_doc = {"backend": "reactor", "base_url": self.base_url, "endpoint": "/generations",
                       "payload": payload, "starting_image": str(starting_image) if starting_image else None,
                       "uploaded_image": str(used_image) if used_image else None, "file_id": file_id,
                       "label": label, "created_at": config.now_iso()}
        (rd / "request.json").write_text(json.dumps(request_doc, indent=1, ensure_ascii=False), encoding="utf-8")

        resp = self._send("POST", f"{self.base_url}/generations", auth=True, json_body=payload)
        self._check(resp, "POST /generations")
        body = self._json(resp, "POST /generations")
        gen_id = _find_key(body, ("id", "generation_id"))
        if not gen_id:
            raise PAN2Error("POST /generations: no generation id in response")
        gen_id = str(gen_id)
        request_doc["generation_id"] = gen_id
        (rd / "request.json").write_text(json.dumps(request_doc, indent=1, ensure_ascii=False), encoding="utf-8")
        gen_path = rd / "generation.json"
        gen_path.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
        log.info("PAN2 generation %s submitted (run %s)", gen_id, run_id)

        deadline = self._clock() + self.timeout_s
        status = _status_of(body)
        delay = _retry_after(resp, self.default_poll_s)
        while True:
            urls = _collect_urls(body)
            if status in _SUCCESS or (not status and any(_classify_url(c, u) == "output.mp4" for c, u in urls)):
                break
            if status in _FAILURE:
                err = _find_key(body, ("error", "message", "detail", "reason"))
                raise PAN2Error(f"PAN 2 generation {gen_id} {status}: {str(err)[:300] if err else 'no details'} "
                                f"(see {gen_path})")
            if self._clock() > deadline:
                raise PAN2Error(f"PAN 2 generation {gen_id} timed out after {self.timeout_s:.0f}s "
                                f"(last status {status!r})")
            self._sleep(delay if delay is not None else self.default_poll_s)
            resp = self._send("GET", f"{self.base_url}/generations/{gen_id}", auth=True)
            self._check(resp, f"GET /generations/{gen_id}")
            body = self._json(resp, f"GET /generations/{gen_id}")
            gen_path.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
            status = _status_of(body)
            delay = _retry_after(resp, self.default_poll_s)

        # signed URLs expire within minutes: download everything immediately
        targets: dict[str, str] = {}
        for ctx, url in _collect_urls(body):
            name = _classify_url(ctx, url)
            if name and name not in targets:
                targets[name] = url
        if "output.mp4" not in targets:
            raise PAN2Error(f"PAN 2 generation {gen_id} succeeded but no video URL was found (see {gen_path})")
        video_path, last_path, result_path = rd / "output.mp4", rd / "last_frame.png", rd / "result.json"
        if not self._download(targets["output.mp4"], video_path):
            raise PAN2Error(f"could not download output.mp4 for generation {gen_id}")
        if "last_frame.png" in targets:
            self._download(targets["last_frame.png"], last_path)
        result: Any = None
        if "result.json" in targets and self._download(targets["result.json"], result_path):
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                result = None
        if result is None:
            inline = body.get("result") if isinstance(body, dict) and isinstance(body.get("result"), dict) else body
            result = inline
            result_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

        fps, w, h, n, last = _video_props(video_path)
        if n == 0:
            raise PAN2Error(f"downloaded output.mp4 for {gen_id} has no readable frames")
        if not last_path.exists() or cv2.imread(str(last_path)) is None:
            save_png(last, last_path)
        caption, rewrite = parse_result_json(result)
        if not caption and rewrite == "unknown":
            caption, rewrite = parse_result_json(body)
        return VideoResult(
            run_id=run_id, run_dir=str(rd), video_path=str(video_path), last_frame_path=str(last_path),
            result_json_path=str(result_path), prompt=prompt, seed=seed, seconds=seconds,
            starting_image=str(starting_image) if starting_image else None, backend="reactor",
            generation_id=gen_id, caption=caption, rewrite_status=rewrite, fps=fps, width=w, height=h,
            n_frames=n, label=label, created_at=config.now_iso(),
        )


# =====================================================================================
# CLI: preview frames
# =====================================================================================
PREVIEW_PROMPTS: dict[str, str] = {
    "golf_earth": "Static wide-angle tripod camera, zero camera movement. 0.0s–0.8s: A golfer swings smoothly and "
                  "strikes a bright neon-orange golf ball on green grass next to a 2m white flagstick.",
    "golf_moon": "Static wide-angle tripod camera on the lunar surface, zero camera movement. A golfer swings and "
                 "hits a bright neon-orange golf ball toward a 2m white flagstick.",
    "moon_drop": "Static wide-angle tripod camera on the lunar surface, zero camera movement. An astronaut releases "
                 "a bright neon-orange sphere from 1.5m shoulder height in 1/6 lunar gravity.",
    "dome_drop": "Static wide-angle tripod camera inside a plain matte-gray indoor dome. A robotic arm releases a "
                 "bright neon-orange ball from 1.5m height.",
    "dome_shot": "Static wide-angle tripod camera inside a plain matte-gray indoor dome. A golf club strikes a "
                 "bright neon-orange ball across the gray floor.",
    "ice_slide": "Static overhead camera above smooth ice. A bright neon-orange puck slides across the ice.",
    "rail_bounce": "Static overhead camera above smooth ice. A bright neon-orange puck bounces off the top rail.",
    "ice_putt": "Static overhead camera above smooth ice. A bright neon-orange puck banks off the top rail into "
                "the target circle.",
}


def write_previews(out_dir: str | Path = config.DATA_DIR / "_test", t_s: Optional[dict[str, float]] = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    when = {"golf_earth": 1.1, "golf_moon": 0.55, "moon_drop": 1.2, "dome_drop": 0.9, "dome_shot": 0.95,
            "ice_slide": 1.5, "rail_bounce": 1.6, "ice_putt": 0.45}
    when.update(t_s or {})
    client = MockPAN2Client()
    paths = []
    for scene, prompt in PREVIEW_PROMPTS.items():
        r = client.render(prompt, 5, 1000)
        idx = min(int(round(when[scene] * FPS)), len(r.frames) - 1)
        p = out_dir / f"preview_{scene}.png"
        save_png(r.frames[idx], p)
        paths.append(p)
    return paths


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--preview" in sys.argv:
        for p in write_previews():
            print(p)
