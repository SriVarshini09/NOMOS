"""Physics Transplant composer: fuse two frozen Physics Cards into a time-grounded PAN 2 prompt.

compose(scenario, card_a, card_b) -> ComposedScript

Every physics number that enters the prompt goes through prompt_hints.phrase(). All plan values
are first rounded to the precision phrase() prints, and the timeline is simulated with those
ROUNDED values under the shared kinematic rules of scene_constants (the same rules the mock
renderer follows), so the printed timeline is what the renderer will produce.

Side-view contact convention: at every ground contact vy' = -e*vy and vx' = 0.8*vx are applied;
if the rebound speed e*|vy| < ROLL_THRESHOLD_MPS the ball then rolls from vx' with constant decel.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from .prompt_hints import phrase
from .scene_constants import (
    BOUNCE_TANGENTIAL_RETENTION,
    EARTH_G,
    ROLL_THRESHOLD_MPS,
    SCENES,
)
from .schemas import ComposedScript, PhysicsCard, Scenario

DEFAULT_LAUNCH_ANGLE_DEG = 35.0
DEFAULT_RESTITUTION = 0.5
DEFAULT_ROLL_MU = 0.255          # rolling decel = mu * g when no strike card friction is available
ARRIVAL_MARGIN_S = 0.3           # ice: puck must reach the target this long before the clip ends



def _r(key: str, value: float) -> float:
    """Round exactly as phrase() prints the value (so the mock parses back the same number)."""
    return float(phrase(key, value).split(" of ")[1].split()[0])


def _need(card: PhysicsCard, key: str, role: str) -> float:
    if key not in card.params or card.params[key] is None:
        raise ValueError(f"{role} card '{card.id}' ({card.name}) is missing required param '{key}'; "
                         f"has {sorted(card.params)}")
    val = float(card.params[key])
    if not math.isfinite(val):
        raise ValueError(f"{role} card '{card.id}' param '{key}' is not finite: {val}")
    return val


def _t(t: float) -> str:
    return f"{t:.2f}s"


# =============================================================== side-view sim
def simulate_side(v: float, theta_deg: float, g: float, e: float, roll_decel: float,
                  launch_s: float, wall_x_m: Optional[float] = None,
                  max_events: int = 60) -> dict[str, Any]:
    """Event-exact simulation of a ground-launched ball (x measured from the tee, meters)."""
    th = math.radians(theta_deg)
    vx, vy = v * math.cos(th), v * math.sin(th)
    t, x = launch_s, 0.0
    landings: list[dict[str, float]] = []   # each ground contact
    flights: list[dict[str, float]] = []    # each airborne arc: start, apex time/height
    walls: list[float] = []
    roll_start = roll_stop = None
    for _ in range(max_events):
        tf = 2.0 * vy / g
        flights.append({"t0": t, "apex_t": t + vy / g, "apex_h": vy * vy / (2.0 * g)})
        # wall during flight (only the far wall at +x)
        if wall_x_m is not None and vx > 0 and x + vx * tf > wall_x_m:
            tw = (wall_x_m - x) / vx
            walls.append(t + tw)
            x = wall_x_m - e * vx * (tf - tw)
            vx = -e * vx
        else:
            x += vx * tf
        t += tf
        landings.append({"t": t, "x": x, "vy": vy})
        vy = e * vy
        vx = BOUNCE_TANGENTIAL_RETENTION * vx
        if vy < ROLL_THRESHOLD_MPS:
            break
    roll_start = t
    # rolling with constant decel, wall reflections vx' = -e*vx
    for _ in range(max_events):
        speed = abs(vx)
        if speed <= 1e-12 or roll_decel <= 0:
            roll_stop = t if speed <= 1e-12 else math.inf
            break
        dist = speed * speed / (2.0 * roll_decel)
        if wall_x_m is not None and vx > 0 and x + dist > wall_x_m:
            gap = wall_x_m - x
            tw = (speed - math.sqrt(max(speed * speed - 2.0 * roll_decel * gap, 0.0))) / roll_decel
            t += tw
            walls.append(t)
            x = wall_x_m
            vx = -e * (speed - roll_decel * tw)
            continue
        t += speed / roll_decel
        x += math.copysign(dist, vx)
        roll_stop = t
        break
    return {"flights": flights, "landings": landings, "walls": walls,
            "roll_start": roll_start, "roll_stop": roll_stop, "final_x": x}


def _compose_side(scenario: Scenario, card_a: PhysicsCard, card_b: PhysicsCard) -> ComposedScript:
    target = scenario.target
    kind = target.composer_kind
    cons = target.constraints
    scene = SCENES.get(target.scene, {})
    launch_s = float(cons.get("launch_time_s", scene.get("launch_time_s", 0.8)))
    clip_s = float(cons.get("clip_s", 5.0))
    if "max_range_m" not in cons and "max_range_m" not in scene:
        raise ValueError(f"scenario '{scenario.id}' target constraints need 'max_range_m'")
    R = float(cons.get("max_range_m", scene.get("max_range_m")))

    g_raw = _need(card_b, "g_mps2", "gravity (B)")
    if g_raw <= 0:
        raise ValueError(f"gravity card '{card_b.id}' has non-positive g_mps2={g_raw}")
    earth_v = _need(card_a, "launch_speed_mps", "strike (A)")
    if earth_v <= 0:
        raise ValueError(f"strike card '{card_a.id}' has non-positive launch_speed_mps={earth_v}")
    theta_raw = float(cons.get("launch_angle_deg") or card_a.params.get("launch_angle_deg", DEFAULT_LAUNCH_ANGLE_DEG))
    if not 1.0 <= theta_raw <= 89.0:
        raise ValueError(f"strike card '{card_a.id}' launch_angle_deg={theta_raw} out of range")

    if "restitution_e" in card_b.params:
        e_raw, e_src = float(card_b.params["restitution_e"]), "target-surface card"
    elif "restitution_e" in card_a.params:
        e_raw, e_src = float(card_a.params["restitution_e"]), "strike card"
    else:
        e_raw, e_src = DEFAULT_RESTITUTION, "default"
    e_raw = min(max(e_raw, 0.0), 1.0)

    g = _r("g_mps2", g_raw)
    theta = _r("launch_angle_deg", theta_raw)
    e = _r("restitution_e", e_raw)
    earth_g = float(card_a.params.get("g_mps2", EARTH_G)) or EARTH_G
    if "roll_decel_mps2" in card_a.params and earth_g > 0:
        mu = float(card_a.params["roll_decel_mps2"]) / earth_g
        mu_src = f"({card_a.params['roll_decel_mps2']:.2f}/{earth_g:.2f})"
    else:
        mu, mu_src = DEFAULT_ROLL_MU, f"{DEFAULT_ROLL_MU}"
    decel = _r("decel_mps2", mu * g)

    th = math.radians(theta)
    T_plan = math.sqrt(2.0 * R * math.tan(th) / g)
    v = _r("launch_speed_mps", (g * T_plan / 2.0) / math.sin(th))
    swing_scale = v / earth_v
    earth_flight = 2.0 * v * math.sin(th) / EARTH_G

    wall_x_m = None
    if "max_x_px" in scene and "tee_x_px" in scene and scene.get("ppm"):
        wall_x_m = (scene["max_x_px"] - scene["tee_x_px"]) / scene["ppm"]
    sim = simulate_side(v, theta, g, e, decel, launch_s, wall_x_m)

    f0, l0 = sim["flights"][0], sim["landings"][0]
    landings, flights = sim["landings"], sim["flights"]
    timeline: dict[str, float] = {
        "launch_s": launch_s,
        "apex_time_s": f0["apex_t"],
        "apex_height_m": f0["apex_h"],
        "landing_time_s": l0["t"],
        "range_m": l0["x"],
        "bounce_height_m": flights[1]["apex_h"] if len(flights) > 1 else 0.0,
        "second_landing_s": landings[1]["t"] if len(landings) > 1 else l0["t"],
        "roll_start_s": sim["roll_start"],
        "roll_stop_s": sim["roll_stop"] if math.isfinite(sim["roll_stop"]) else 999.0,
        "n_bounces": float(len(landings) - 1),
        "final_x_m": sim["final_x"],
    }
    if sim["walls"]:
        timeline["wall_contact_s"] = sim["walls"][0]
    if timeline["roll_stop_s"] > clip_s:
        timeline["still_rolling_at_end"] = 1.0
    timeline = {k: round(float(val), 3) for k, val in timeline.items()}

    params = {
        "g_mps2": g,
        "launch_speed_mps": v,
        "launch_angle_deg": theta,
        "restitution_e": e,
        "decel_mps2": decel,
        "swing_scale": round(swing_scale, 3),
        "earth_flight_time_s": round(earth_flight, 3),
    }

    # ------------------------------------------------------------- prompt
    lunar = kind == "lunar_golf"
    if lunar:
        camera = ("Static wide-angle tripod camera on the lunar surface, zero camera movement, "
                  "a 2m white flagstick planted in the gray lunar dust.")
        actor, ball, g_words, goal = "A golfer", "bright neon-orange golf ball", "lunar", "toward the flagstick"
        # photo mode: the real frame decides what is in shot, so the script must name what is there
        camera = cons.get("camera_text", camera)
        actor, ball, goal = cons.get("actor_text", actor), cons.get("ball_text", ball), cons.get("goal_text", goal)
    else:
        camera = ("Static wide-angle tripod camera inside a plain matte-gray indoor dome, "
                  "zero camera movement.")
        actor, ball, g_words, goal = "A golf club", "bright neon-orange ball", "the dome's", "across the gray floor"
    pct = swing_scale * 100.0
    if swing_scale < 0.95:
        swing = f"takes a gentle, shortened swing ({pct:.0f}% of a full Earth swing)"
    elif swing_scale > 1.05:
        swing = f"takes a harder-than-usual swing ({pct:.0f}% of a full Earth swing)"
    else:
        swing = "takes a normal full swing"
    if not lunar:
        swing = swing.replace("takes", "makes")
    rise = "rises slowly" if g < 6.0 else "rises"
    parts = [
        camera,
        f"0.0s–{_t(launch_s)}: {actor} {swing}{' beside the ' + ball if not lunar else ''}.",
        f"{_t(launch_s)}: The {ball} leaves the clubface with a {phrase('launch_speed_mps', v)} "
        f"at a {phrase('launch_angle_deg', theta)}.",
        (f"Under {g_words} {phrase('g_mps2', g)} it rises slowly for {f0['apex_t'] - launch_s:.1f} seconds to a "
         f"high arc, hangs gently at an apex of {f0['apex_h']:.2f} m at {_t(f0['apex_t'])}, drifts down and lands "
         f"at {_t(l0['t'])}, {l0['x']:.2f} m away."
         if g < 6.0 else
         f"Under {g_words} {phrase('g_mps2', g)} it {rise} to an apex of {f0['apex_h']:.2f} m at "
         f"{_t(f0['apex_t'])} and lands at {_t(l0['t'])}, {l0['x']:.2f} m away."),
    ]
    wall_t = sim["walls"][0] if sim["walls"] else None
    wall_txt = f" bumps the far wall at {_t(wall_t)}," if wall_t is not None else ""
    if len(landings) > 1:
        extra = len(landings) - 2
        more = f", makes {extra} smaller hop{'s' if extra > 1 else ''}" if extra > 0 else ""
        bounce = (f"It rebounds with a {phrase('restitution_e', e)} to {flights[1]['apex_h']:.2f} m, "
                  f"lands again at {_t(landings[1]['t'])}{more},{wall_txt} and rolls with a "
                  f"{phrase('decel_mps2', decel)}")
    else:
        bounce = (f"It barely rebounds (a {phrase('restitution_e', e)}),{wall_txt} and rolls with a "
                  f"{phrase('decel_mps2', decel)}")
    if timeline["roll_stop_s"] > clip_s:
        bounce += f", still rolling slowly {goal} as the clip ends."
    else:
        bounce += f", coming to rest at {_t(timeline['roll_stop_s'])}, {abs(sim['final_x']):.2f} m from the tee."
    parts.append(bounce)
    prompt = " ".join(parts)

    derivation = [
        f"Cards: θ = {theta:.1f}° and Earth swing {earth_v:.2f} m/s (Strike card), "
        f"g = {g:.2f} m/s² ({card_b.name}), frame limit R = {R:.2f} m",
        f"T_flight = √(2·R·tanθ/g) = √(2·{R:.2f}·{math.tan(th):.3f}/{g:.2f}) = {T_plan:.2f} s",
        f"v = g·T/(2·sinθ) = {g:.2f}·{T_plan:.2f}/(2·{math.sin(th):.3f}) = {v:.2f} m/s "
        f"→ swing scale {v:.2f}/{earth_v:.2f} = {pct:.0f}%",
        f"apex h = (v·sinθ)²/(2g) = {f0['apex_h']:.2f} m at {_t(f0['apex_t'])}; lands {_t(l0['t'])}, "
        f"{l0['x']:.2f} m out",
        f"bounce e = {e:.2f} ({e_src}); roll decel μ·g = {mu_src}·{g:.2f} = {decel:.2f} m/s²",
        f"Earth contrast: the same launch under 9.81 m/s² would land after only {earth_flight:.2f} s",
    ]
    return ComposedScript(
        scenario_id=scenario.id,
        target_world=target.world,
        prompt=prompt,
        card_ids=[card_a.id, card_b.id],
        law_type="gravity",
        primary_param="g_mps2",
        params=params,
        expected_params={"g_mps2": g},
        timeline=timeline,
        derivation=derivation,
    )


# ================================================================ top-view sim
def simulate_top(v0: float, aim_deg: float, decel: float, e: float, start_px: tuple[float, float],
                 rail_y_px: float, puck_r_px: float, ppm: float, push_s: float,
                 target_px: Optional[tuple[float, float]] = None) -> dict[str, Any]:
    """Event-exact puck simulation (screen coords, y down; positions in px, speeds in m/s)."""
    y_reflect = rail_y_px + puck_r_px
    a = math.radians(aim_deg)
    vx, vy = v0 * math.cos(a), -v0 * math.sin(a)        # m/s, screen axes
    x, y = float(start_px[0]), float(start_px[1])
    t = push_s
    legs: list[dict[str, float]] = []
    rail_t = None
    path = 0.0
    for _ in range(2):
        s = math.hypot(vx, vy)
        if s <= 1e-12:
            break
        ux, uy = vx / s, vy / s
        stop_d = s * s / (2.0 * decel)                     # meters
        leg_d = stop_d
        hits_rail = False
        if uy < 0 and rail_t is None:
            d_rail = (y - y_reflect) / ppm / (-uy)
            if d_rail < stop_d:
                leg_d, hits_rail = d_rail, True
        s_end = math.sqrt(max(s * s - 2.0 * decel * leg_d, 0.0))
        legs.append({"x0": x, "y0": y, "ux": ux, "uy": uy, "s0": s, "t0": t, "len": leg_d})
        x += ux * leg_d * ppm
        y += uy * leg_d * ppm
        t += (s - s_end) / decel
        path += leg_d
        if hits_rail:
            rail_t = t
            vx, vy = ux * s_end, -e * uy * s_end
            continue
        break
    out: dict[str, Any] = {"rail_contact_s": rail_t, "stop_s": t, "stop_px": (x, y),
                           "path_length_m": path, "legs": legs}
    if target_px is not None:
        best = None
        for leg in legs:
            dx = (target_px[0] - leg["x0"]) / ppm
            dy = (target_px[1] - leg["y0"]) / ppm
            sc = min(max(dx * leg["ux"] + dy * leg["uy"], 0.0), leg["len"])
            miss = math.hypot(dx - sc * leg["ux"], dy - sc * leg["uy"])
            sp = math.sqrt(max(leg["s0"] ** 2 - 2.0 * decel * sc, 0.0))
            tc = leg["t0"] + (leg["s0"] - sp) / decel
            if best is None or miss < best[0] - 1e-12:
                best = (miss, tc, sp)
        out["target_miss_m"], out["arrival_s"], out["arrival_speed_mps"] = best
        out["stop_dist_from_target_m"] = math.hypot(x - target_px[0], y - target_px[1]) / ppm
    return out


def _compose_ice(scenario: Scenario, card_a: PhysicsCard, card_b: PhysicsCard) -> ComposedScript:
    target = scenario.target
    cons = dict(SCENES.get(target.scene, {}))
    cons.update(target.constraints)
    for key in ("start_px", "target_px", "rail_y_px", "puck_r_px", "ppm", "push_time_s", "target_r_m"):
        if key not in cons:
            raise ValueError(f"scenario '{scenario.id}' target constraints need '{key}'")
    clip_s = float(cons.get("clip_s", 5.0))
    sx, sy = (float(c) for c in cons["start_px"])
    tx, ty = (float(c) for c in cons["target_px"])
    ppm = float(cons["ppm"])
    y_ref = float(cons["rail_y_px"]) + float(cons["puck_r_px"])
    push_s = float(cons["push_time_s"])
    target_r = float(cons["target_r_m"])

    a_raw = _need(card_a, "decel_mps2", "friction (A)")
    e_raw = _need(card_b, "restitution_e", "rail-bounce (B)")
    if a_raw <= 0:
        raise ValueError(f"friction card '{card_a.id}' has non-positive decel_mps2={a_raw}")
    if not 0.0 < e_raw <= 1.0:
        raise ValueError(f"rail card '{card_b.id}' restitution_e={e_raw} must be in (0, 1]")
    a = _r("decel_mps2", a_raw)
    e = _r("restitution_e", e_raw)

    d1 = (sy - y_ref) / ppm
    d2 = (ty - y_ref) / ppm
    dx = (tx - sx) / ppm
    if d1 <= 0 or d2 <= 0 or dx <= 0:
        raise ValueError("ice geometry must have start and target below the rail and target to the right")
    tan_al = (d1 + d2 / e) / dx
    aim = _r("aim_angle_deg", math.degrees(math.atan(tan_al)))
    al = math.radians(aim)
    # legs with the ROUNDED aim (target is then hit to within a few mm)
    L1 = d1 / math.sin(al)
    dx2 = d2 / (e * math.tan(al))
    L2 = math.hypot(dx2, d2)
    k = math.sqrt(math.cos(al) ** 2 + (e * math.sin(al)) ** 2)   # speed kept through the rail

    def plan(v_arr: float) -> tuple[float, float, float, float]:
        s1p = math.sqrt(v_arr ** 2 + 2 * a * L2)
        s1 = s1p / k
        v0 = math.sqrt(s1 ** 2 + 2 * a * L1)
        t_arr = push_s + (v0 - s1) / a + (s1p - v_arr) / a
        return v0, s1, s1p, t_arr

    v_arr0 = math.sqrt(2.0 * a * 0.5 * target_r)
    v_arr = v_arr0
    deadline = clip_s - ARRIVAL_MARGIN_S
    if plan(v_arr)[3] > deadline:
        lo, hi = v_arr, max(1.0, v_arr)
        while plan(hi)[3] > deadline:
            hi *= 2.0
            if hi > 100:
                raise ValueError("ice bank: cannot reach the target in time")
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if plan(mid)[3] > deadline else (lo, mid)
        v_arr = hi
    v0_exact, s1, s1p, _ = plan(v_arr)
    v0 = math.ceil(v0_exact * 100.0 - 1e-6) / 100.0   # round UP so the puck always reaches the ring
    v0 = _r("launch_speed_mps", v0)

    sim = simulate_top(v0, aim, a, e, (sx, sy), float(cons["rail_y_px"]), float(cons["puck_r_px"]),
                       ppm, push_s, (tx, ty))
    timeline = {
        "push_s": push_s,
        "rail_contact_s": sim["rail_contact_s"] if sim["rail_contact_s"] is not None else -1.0,
        "arrival_s": sim["arrival_s"],
        "stop_s": sim["stop_s"],
        "path_length_m": sim["path_length_m"],
        "arrival_speed_mps": sim["arrival_speed_mps"],
        "target_miss_m": sim["target_miss_m"],
        "stop_dist_from_target_m": sim["stop_dist_from_target_m"],
    }
    if sim["stop_s"] > clip_s:
        timeline["still_moving_at_end"] = 1.0
    timeline = {kk: round(float(vv), 3) for kk, vv in timeline.items()}
    params = {"decel_mps2": a, "restitution_e": e, "launch_speed_mps": v0, "aim_angle_deg": aim}

    rests_inside = sim["stop_dist_from_target_m"] <= target_r
    ending = (f"comes to rest inside it at {_t(sim['stop_s'])}."
              if rests_inside and sim["stop_s"] <= clip_s else
              "keeps gliding through it as the clip ends.")
    prompt = (
        "Static overhead camera looking straight down at a smooth ice rink, zero camera movement, "
        "a 1m white scale bar in the corner. "
        f"0.0s–{_t(push_s)}: A bright neon-orange puck rests on the ice; a blue target circle is marked "
        "to its right, below the top rail. "
        f"{_t(push_s)}: A player pushes the puck with a {phrase('launch_speed_mps', v0)} at an "
        f"{phrase('aim_angle_deg', aim)} toward the top rail. "
        f"It glides in a straight line with a {phrase('decel_mps2', a)}, banks off the top rail at "
        f"{_t(sim['rail_contact_s'])} with a {phrase('restitution_e', e)}, keeping its sideways speed, "
        f"then slides down into the blue target circle at {_t(sim['arrival_s'])} and {ending}"
    )
    derivation = [
        f"Cards: ice decel a = {a:.2f} m/s² ({card_a.name}), rail e = {e:.2f} ({card_b.name})",
        f"mirror with loss: tanα = (d₁ + d₂/e)/Δx = ({d1:.3f} + {d2:.3f}/{e:.2f})/{dx:.3f} = {tan_al:.3f} "
        f"→ aim α = {aim:.1f}°",
        f"legs: L₁ = {L1:.2f} m to the rail, L₂ = {L2:.2f} m to the target; rail keeps "
        f"k = √(cos²α + e²sin²α) = {k:.3f} of the speed",
        f"arrive slow: v_arr = √(2·a·½r) = √(2·{a:.2f}·{0.5 * target_r:.2f}) = {v_arr0:.2f} m/s"
        + (f" (raised to {v_arr:.2f} m/s to fit the clip)" if v_arr > v_arr0 + 1e-9 else ""),
        f"push v₀ = √((v_arr² + 2aL₂)/k² + 2aL₁) = {v0_exact:.3f} → {v0:.2f} m/s",
        f"timeline: rail {_t(sim['rail_contact_s'])}, target {_t(sim['arrival_s'])}, "
        f"rest {_t(sim['stop_s'])} ({sim['stop_dist_from_target_m']:.2f} m from centre)",
    ]
    return ComposedScript(
        scenario_id=scenario.id,
        target_world=target.world,
        prompt=prompt,
        card_ids=[card_a.id, card_b.id],
        law_type="friction",
        primary_param="decel_mps2",
        params=params,
        expected_params={"decel_mps2": a},
        timeline=timeline,
        derivation=derivation,
    )


# ===================================================================== public
def compose(scenario: Scenario, card_a: PhysicsCard, card_b: PhysicsCard) -> ComposedScript:
    """Fuse two frozen Physics Cards into a time-grounded PAN 2 prompt for the scenario's target."""
    if card_a is None or card_b is None:
        raise ValueError("compose() needs two Physics Cards (card_a and card_b)")
    kind = scenario.target.composer_kind
    if kind in ("lunar_golf", "dome_shot"):
        return _compose_side(scenario, card_a, card_b)
    if kind == "ice_bank":
        return _compose_ice(scenario, card_a, card_b)
    raise ValueError(f"unknown composer_kind {kind!r}")
