import math

import pytest

from backend.composer import compose
from backend.prompt_hints import _TEMPLATES, detect_scene, parse_explicit, phrase
from backend.scenarios import SCENARIOS, get_scenario, list_scenarios
from backend.scene_constants import SCENES
from backend.schemas import PhysicsCard

PHRASE_KEYS = set(_TEMPLATES)


def card(cid, law, params, name=None):
    return PhysicsCard(id=cid, name=name or cid, source_world="x", law_type=law, params=params,
                       confidence_r2=0.99, px_per_meter=100.0)


EARTH = card("earth", "strike_bounce", {"launch_speed_mps": 6.0, "launch_angle_deg": 35.0, "g_mps2": 9.81,
                                        "restitution_e": 0.55, "roll_decel_mps2": 2.5})
MOON = card("moon", "gravity", {"g_mps2": 1.62, "restitution_e": 0.35})
DOME = card("dome", "gravity", {"g_mps2": 3.71, "restitution_e": 0.60})
ICE = card("ice", "friction", {"decel_mps2": 0.45})
RAIL = card("rail", "strike_bounce", {"restitution_e": 0.82})

CASES = {"lunar_golf": (EARTH, MOON), "mystery_dome": (EARTH, DOME), "ice_bank": (ICE, RAIL)}


def _rounded(key, value):
    return float(phrase(key, value).split(" of ")[1].split()[0])


# ------------------------------------------------------------------ scenarios
def test_registry():
    assert set(SCENARIOS) == {"lunar_golf", "ice_bank", "mystery_dome"}
    assert [s.id for s in list_scenarios()] == list(SCENARIOS)
    with pytest.raises(KeyError):
        get_scenario("nope")
    md = get_scenario("mystery_dome")
    assert md.kind == "mystery" and md.unknown_physics
    assert md.sources[0] == get_scenario("lunar_golf").sources[0]
    assert md.sources[1].reference_params == {}
    assert md.target.calibration.method == "fixed"
    # copies: mutating one must not leak into the registry
    md.target.calibration.px_per_meter_hint = 1.0
    assert get_scenario("mystery_dome").target.calibration.px_per_meter_hint == 250.0


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_prompts_detect_as_their_scenes(sid):
    sc = get_scenario(sid)
    for src in sc.sources:
        assert detect_scene(src.prompt) == src.scene, (src.label, src.prompt)
    assert detect_scene(sc.target.vanilla_prompt) == sc.target.scene


def test_ice_source_wording():
    a, b = get_scenario("ice_bank").sources
    assert "rail" not in a.prompt.lower()
    low = b.prompt.lower()
    assert "rail" in low and "target" not in low and "bank" not in low


# ------------------------------------------------------------------- composer
@pytest.mark.parametrize("sid", list(CASES))
def test_round_trip_and_scene(sid):
    sc = get_scenario(sid)
    c = compose(sc, *CASES[sid])
    stated = {k: v for k, v in c.params.items() if k in PHRASE_KEYS}
    assert parse_explicit(c.prompt) == {k: _rounded(k, v) for k, v in stated.items()}
    assert parse_explicit(c.prompt) == stated          # params are already phrase-rounded
    assert detect_scene(c.prompt) == sc.target.scene
    assert c.card_ids == [CASES[sid][0].id, CASES[sid][1].id]
    assert c.scenario_id == sid and c.target_world == sc.target.world
    assert 4 <= len(c.derivation) <= 8
    assert c.primary_param in c.expected_params


def test_lunar_golf_numbers():
    c = compose(get_scenario("lunar_golf"), EARTH, MOON)
    tl, p = c.timeline, c.params
    assert c.expected_params == {"g_mps2": 1.62} and c.law_type == "gravity"
    T = tl["landing_time_s"] - tl["launch_s"]
    assert T == pytest.approx(1.97, abs=0.03)
    assert tl["apex_height_m"] == pytest.approx(0.81, abs=0.05)
    assert p["launch_speed_mps"] == pytest.approx(2.8, abs=0.05)
    assert p["swing_scale"] == pytest.approx(0.47, abs=0.02)
    assert tl["landing_time_s"] == pytest.approx(2.77, abs=0.03)
    assert tl["range_m"] == pytest.approx(4.5, abs=0.1)
    assert p["restitution_e"] == 0.35                  # target-surface card wins
    assert p["decel_mps2"] == pytest.approx(2.5 / 9.81 * 1.62, abs=0.01)
    for k in ("launch_s", "apex_time_s", "landing_time_s", "second_landing_s"):
        assert tl[k] < 5.0
    assert tl["still_rolling_at_end"] == 1.0
    assert p["earth_flight_time_s"] == pytest.approx(2 * 2.79 * math.sin(math.radians(35)) / 9.81, abs=0.01)
    assert "lunar" in c.prompt and "golf" in c.prompt


def test_dome_shot_wording_and_range():
    c = compose(get_scenario("mystery_dome"), EARTH, DOME)
    low = c.prompt.lower()
    assert "dome's gravity" in low
    for w in ("release", "drop"):
        assert w not in low
    assert c.expected_params == {"g_mps2": 3.71}
    assert c.timeline["range_m"] == pytest.approx(SCENES["dome_shot"]["max_range_m"], abs=0.1)


def test_restitution_fallbacks():
    no_e = card("moon2", "gravity", {"g_mps2": 1.62})
    assert compose(get_scenario("lunar_golf"), EARTH, no_e).params["restitution_e"] == 0.55
    bare = card("earth2", "strike_bounce", {"launch_speed_mps": 6.0})
    c = compose(get_scenario("lunar_golf"), bare, no_e)
    assert c.params["restitution_e"] == 0.5
    assert c.params["launch_angle_deg"] == 35.0
    assert c.params["decel_mps2"] == pytest.approx(0.255 * 1.62, abs=0.01)


def _sim_puck(v0, aim_deg, a, e, start, rail_y, r, ppm, push_s, dt=1e-3):
    """Independent time-stepped sim with the shared top-view rules."""
    x, y = float(start[0]) / ppm, float(start[1]) / ppm
    ang = math.radians(aim_deg)
    vx, vy = v0 * math.cos(ang), -v0 * math.sin(ang)
    y_ref = (rail_y + r) / ppm
    t, pts = push_s, []
    while True:
        s = math.hypot(vx, vy)
        pts.append((t, x, y, s))
        if s <= a * dt:
            return pts
        f = (s - a * dt) / s
        x, y = x + vx * dt, y + vy * dt
        vx, vy = vx * f, vy * f
        if y <= y_ref and vy < 0:
            y = 2 * y_ref - y
            vy = -e * vy
        t += dt


def test_ice_bank_hits_target():
    sc = get_scenario("ice_bank")
    c = compose(sc, ICE, RAIL)
    k = sc.target.constraints
    p = c.params
    assert c.expected_params == {"decel_mps2": 0.45} and c.law_type == "friction"
    assert "rail" in c.prompt and "target" in c.prompt
    pts = _sim_puck(p["launch_speed_mps"], p["aim_angle_deg"], p["decel_mps2"], p["restitution_e"],
                    k["start_px"], k["rail_y_px"], k["puck_r_px"], k["ppm"], k["push_time_s"])
    tx, ty = k["target_px"][0] / k["ppm"], k["target_px"][1] / k["ppm"]
    dists = [(math.hypot(x - tx, y - ty), t) for t, x, y, _ in pts]
    dmin, t_closest = min(dists)
    assert dmin <= k["target_r_m"]
    t_stop, xs, ys, _ = pts[-1]
    stops_inside = math.hypot(xs - tx, ys - ty) <= k["target_r_m"]
    assert stops_inside or t_closest < 4.7
    assert stops_inside and t_stop < 5.0               # with these cards: rests in the ring in-clip
    # composer timeline agrees with the independent sim
    assert c.timeline["stop_s"] == pytest.approx(t_stop, abs=0.02)
    assert c.timeline["arrival_s"] == pytest.approx(t_closest, abs=0.05)
    assert c.timeline["rail_contact_s"] < c.timeline["arrival_s"] < 4.7


def test_ice_bank_fast_friction_still_fits_clip():
    sticky = card("sticky", "friction", {"decel_mps2": 0.15})
    sc = get_scenario("ice_bank")
    c = compose(sc, sticky, RAIL)
    assert c.timeline["arrival_s"] <= 5.0 - 0.3 + 0.02
    assert c.timeline["target_miss_m"] < sc.target.constraints["target_r_m"]


@pytest.mark.parametrize("sid,a,b", [
    ("lunar_golf", EARTH, card("m", "gravity", {"restitution_e": 0.3})),
    ("lunar_golf", card("e", "strike_bounce", {"launch_angle_deg": 35.0}), MOON),
    ("mystery_dome", EARTH, card("d", "gravity", {})),
    ("ice_bank", card("i", "friction", {}), RAIL),
    ("ice_bank", ICE, card("r", "strike_bounce", {})),
])
def test_missing_param_raises(sid, a, b):
    with pytest.raises(ValueError):
        compose(get_scenario(sid), a, b)
