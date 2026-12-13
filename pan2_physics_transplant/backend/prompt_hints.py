"""Exact phrase contract between composer.py (writes prompts), MockPAN2Client (reads them)
and the tracker's fault attribution (reads PAN 2 captions).

Owned by the integrator. Agents import from here; they do not edit it.

Composer MUST emit numbers only through `phrase(key, value)` so the mock can parse them.
"""
from __future__ import annotations

import re
from typing import Optional

_NUM = r"(-?\d+(?:\.\d+)?)"
_ACC = r"\s*m/s(?:²|\^2|\*\*2|2)"

_PATTERNS: dict[str, str] = {
    "g_mps2": rf"gravity of\s*{_NUM}{_ACC}",
    "decel_mps2": rf"deceleration of\s*{_NUM}{_ACC}",
    "launch_speed_mps": rf"launch speed of\s*{_NUM}\s*m/s(?!\s*(?:²|\^2|\*\*2))",
    "launch_angle_deg": rf"launch angle of\s*{_NUM}\s*degrees",
    "aim_angle_deg": rf"aim angle of\s*{_NUM}\s*degrees",
    "restitution_e": rf"restitution of\s*{_NUM}",
}

_TEMPLATES: dict[str, str] = {
    "g_mps2": "gravity of {:.2f} m/s²",
    "decel_mps2": "deceleration of {:.2f} m/s²",
    "launch_speed_mps": "launch speed of {:.2f} m/s",
    "launch_angle_deg": "launch angle of {:.1f} degrees",
    "aim_angle_deg": "aim angle of {:.1f} degrees",
    "restitution_e": "restitution of {:.2f}",
}

_G_KEYWORDS = [
    (r"1/6\s*(?:lunar|moon)?\s*gravity|one-sixth|lunar gravity|moon'?s gravity", 1.62),
    (r"earth'?s? gravity|normal gravity|standard gravity", 9.81),
]


def phrase(key: str, value: float) -> str:
    """The ONLY sanctioned way to put a physics number into a prompt."""
    return _TEMPLATES[key].format(value)


def parse_explicit(text: str) -> dict[str, float]:
    """Numbers stated with the exact phrase contract. Last occurrence wins."""
    out: dict[str, float] = {}
    for key, pat in _PATTERNS.items():
        hits = re.findall(pat, text, flags=re.IGNORECASE)
        if hits:
            out[key] = float(hits[-1])
    return out


def keyword_gravity(text: str) -> Optional[float]:
    low = text.lower()
    for pat, g in _G_KEYWORDS:
        if re.search(pat, low):
            return g
    return None


def detect_scene(prompt: str) -> Optional[str]:
    """Map a prompt to a scene id in scene_constants.SCENES (used by the mock renderer)."""
    p = prompt.lower()
    is_drop = bool(re.search(r"\breleases?\b|\bdrops?\b|\bdropped\b", p))
    is_shot = bool(re.search(r"\bswings?\b|\bhits?\b|\bstrikes?\b|\bchips?\b|\bputts?\b|\bpushe?s?\b", p))
    if "puck" in p or ("overhead" in p and "ice" in p):
        if "rail" in p and ("target" in p or "bank" in p):
            return "ice_putt"
        if "rail" in p:
            return "rail_bounce"
        return "ice_slide"
    if "dome" in p:
        return "dome_drop" if is_drop else "dome_shot"
    if "lunar" in p or "moon" in p:
        if "golf" in p or "swing" in p:
            return "golf_moon"
        if is_drop:
            return "moon_drop"
        return "golf_moon"
    if "golf" in p or is_shot:
        return "golf_earth"
    return None


def parse_physics_hints(prompt: str) -> dict:
    """{'scene': str|None, 'explicit': {...}, 'g_keyword': float|None}"""
    return {
        "scene": detect_scene(prompt),
        "explicit": parse_explicit(prompt),
        "g_keyword": keyword_gravity(prompt),
    }


# ---------------------------------------------------------------- captions
_LOW_G_CUES = [
    "low gravity", "low-gravity", "lunar gravity", "1/6", "one-sixth", "floats", "floating",
    "drifts slowly", "hangs", "slow-motion", "slow motion", "falls slowly", "falls very slowly",
    "moon's gravity", "reduced gravity", "weak gravity",
]
_EARTH_G_CUES = [
    "earth gravity", "earth's gravity", "normal gravity", "standard gravity", "falls quickly",
    "drops quickly", "arcs quickly", "falls fast", "normally",
]
_LOW_FRICTION_CUES = ["ice", "glides", "glide", "slides", "frictionless", "low friction", "low-friction", "skates"]
_HIGH_FRICTION_CUES = ["carpet", "rough", "grass", "stops quickly", "stops short", "slows quickly", "felt"]


def caption_regime(text: str, law_type: str) -> str:
    """What physics regime does a PAN 2 caption (its LLM plan) imply?

    gravity / strike_bounce -> 'low' | 'earth' | 'unknown'
    friction                -> 'low' | 'high'  | 'unknown'
    Explicit numbers (phrase contract) win over keyword cues.
    """
    low = (text or "").lower()
    explicit = parse_explicit(low)
    if law_type == "friction":
        if "decel_mps2" in explicit:
            return "low" if explicit["decel_mps2"] < 1.0 else "high"
        lo = sum(c in low for c in _LOW_FRICTION_CUES)
        hi = sum(c in low for c in _HIGH_FRICTION_CUES)
    else:
        if "g_mps2" in explicit:
            return "low" if explicit["g_mps2"] < 6.0 else "earth"
        lo = sum(c in low for c in _LOW_G_CUES)
        hi = sum(c in low for c in _EARTH_G_CUES)
    if lo > hi:
        return "low"
    if hi > lo:
        return "earth" if law_type != "friction" else "high"
    return "unknown"


def expected_regime(expected_value: float, law_type: str) -> str:
    if law_type == "friction":
        return "low" if expected_value < 1.0 else "high"
    return "low" if expected_value < 6.0 else "earth"
