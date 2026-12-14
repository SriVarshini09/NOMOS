"""Scenario registry: the three stage-ready demos of the Physics Transplant Console.

Each scenario pairs two source probes (each yields a frozen Physics Card) with an unseen
target world. The composer (backend/composer.py) fuses the two cards into a grounded,
time-stamped PAN 2 prompt for the target.
"""
from __future__ import annotations

from .scene_constants import LUNAR_GOLF_MAX_RANGE_M, SCENES
from .schemas import CalibrationSpec, Scenario, SourceSpec, TargetSpec

_ICE_PUTT = SCENES["ice_putt"]
_DOME_SHOT = SCENES["dome_shot"]

# Probe balls are 25 cm across, stated in the prompt. When PAN 2 does not stage a clean drop from rest,
# the ball itself is the scale reference (CalibrationSpec.ball_diameter_m). The first live Moon Drop
# rendered a ~25 cm sphere at ~250 px/m even without being told.
PROBE_BALL_DIAMETER_M = 0.25

# ------------------------------------------------------------------ shared sources
EARTH_GOLF_SOURCE = SourceSpec(
    key="A",
    label="Earth Golf",
    world="earth",
    scene="golf_earth",
    law_type="strike_bounce",
    card_name="Strike & Bounce Card",
    calibration=CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=100.0,
                                allow_hint_fallback=False, view="side"),
    reference_params={"g_mps2": 9.81, "restitution_e": 0.55},
    primary_param="g_mps2",
    prompt=(
        "Static wide-angle tripod camera, zero camera movement. 0.0s–0.8s: A golfer swings smoothly "
        "and strikes a bright neon-orange golf ball on green grass next to a 2m white flagstick. "
        "0.8s–3.2s: The ball launches at 35 degrees, arcs quickly under Earth gravity, bounces once "
        "sharply, and rolls to a stop by 4.5s."
    ),
)

_ICE_CAMERA = (
    "Static overhead camera looking straight down at a smooth ice rink, zero camera movement, "
    "a 1m white scale bar in the corner."
)


def _ice_calibration() -> CalibrationSpec:
    return CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top")


# ---------------------------------------------------------------------- scenarios
# Shared, word-for-word scene text for both live Lunar Golf arms (natural ball, flagstick = scale reference).
LIVE_GOLF_SCENE = (
    "Static camera, zero camera movement. Real Apollo-era lunar surface footage, medium-wide shot. An astronaut in "
    "a white spacesuit stands on the left third of the frame on gray lunar dust, holding a golf club over a "
    "regulation white golf ball resting at the boots; a 2 m tall white flagstick with a small red flag stands "
    "about 3 m to the right. Black sky, harsh sunlight, sharp shadows."
)


LUNAR_GOLF = Scenario(
    id="lunar_golf",
    title="Lunar Golf",
    kind="compare",
    tagline="Earth Golf + Moon Walk → Golf on the Moon",
    description=(
        "PAN 2 has never seen golf on the Moon, so a vanilla prompt snaps back to Earth gravity. "
        "We transplant the Earth swing-and-bounce card and the measured lunar gravity card into one "
        "time-stamped script, and the verifier checks the ball really flies under 1.62 m/s²."
    ),
    sources=[
        EARTH_GOLF_SOURCE,
        SourceSpec(
            key="B",
            label="Moon Drop",
            world="moon",
            scene="moon_drop",
            law_type="gravity",
            card_name="Gravity Card",
            calibration=CalibrationSpec(method="drop_height", ref_m=1.5, px_per_meter_hint=250.0,
                                        view="side", ball_diameter_m=PROBE_BALL_DIAMETER_M),
            reference_params={"g_mps2": 1.62},
            primary_param="g_mps2",
            prompt=(
                "Static wide-angle tripod camera on the lunar surface, zero camera movement. 0.0s–0.5s: "
                "An astronaut holds a 25cm bright neon-orange sphere perfectly still at 1.5m shoulder "
                "height, then opens the hand and releases it straight down without throwing it. 0.5s–3.5s: "
                "The sphere falls very slowly in 1/6 lunar gravity, lands gently in gray lunar dust around "
                "1.4s after release, bounces slowly, and settles."
            ),
            # Live only: frame 0 is a real Apollo 17 photo (NASA AS17-134-20382, public domain) with a 25 cm orange
            # ball painted into the right glove at waist height (scripts/make_start_frame.py).
            starting_image="moon_drop_start.png",
            photo_prompt=(
                "Real Apollo lunar surface footage continuing exactly from this photograph, locked-off tripod "
                "camera, zero camera movement, same lighting and film look. 0.0s–0.5s: The astronaut holds the "
                "25cm orange ball still in the right glove at waist height, then opens the hand and releases it "
                "straight down without throwing it. 0.5s–4.0s: The ball falls slowly in 1/6 lunar gravity, "
                "lands in the gray lunar dust beside the boots about 0.9s after release, bounces low a few "
                "times and settles. The lunar module, flag and rover stay still."
            ),
            photo_calibration=CalibrationSpec(method="ball_size", ball_diameter_m=PROBE_BALL_DIAMETER_M,
                                              view="side"),
        ),
    ],
    target=TargetSpec(
        world="moon",
        scene="golf_moon",
        title="Golf on the Moon",
        vanilla_prompt=(
            "Static wide-angle tripod camera on the lunar surface, zero camera movement. A golfer swings "
            "and hits a bright neon-orange golf ball toward a 2m white flagstick."
        ),
        law_type="gravity",
        primary_param="g_mps2",
        calibration=CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=100.0, view="side"),
        composer_kind="lunar_golf",
        constraints={"launch_time_s": 0.8, "max_range_m": LUNAR_GOLF_MAX_RANGE_M, "clip_s": 5.0},
        # Live (reactor) mode, built for TRAINING data: a natural white golf ball, nothing painted in. Both prompts
        # share the same scene text word for word and differ only in the physics. The grounded clip is rendered
        # first from text; its own frame 0 then seeds the vanilla clip (backend/pipeline.py:_render_chain), so both arms
        # start from the same in-distribution frame with the same seed.
        photo_vanilla_prompt=(LIVE_GOLF_SCENE + " The golfer hits the white golf ball toward the flag on the Moon."),
        photo_calibration=CalibrationSpec(method="flagstick", ref_m=2.0, view="side"),
        photo_constraints={
            # the flag stands ~3 m out; a 2.4 m, 60° lob lands short of it and shows the slow lunar hang:
            # rises ~1.1 s, apex ~1.04 m at ~1.9 s, lands ~3.1 s
            "max_range_m": 2.4, "launch_angle_deg": 60.0, "launch_time_s": 0.8,
            "camera_text": LIVE_GOLF_SCENE,
            "actor_text": "The astronaut",
            "ball_text": "white golf ball",
            "goal_text": "toward the flag",
        },
    ),
    benchmark_seeds=[1000, 1001, 1002],
)

ICE_BANK = Scenario(
    id="ice_bank",
    title="Ice Bank Shot",
    kind="compare",
    tagline="Puck on Ice + Wall Bounce → Bank Shot on Ice",
    description=(
        "Vanilla PAN 2 putts the puck like it is on carpet and it stalls short of the target. "
        "We fuse the measured ice friction card with the rail-bounce card to solve the exact aim "
        "and push speed, so the puck banks off the rail and comes to rest inside the target circle."
    ),
    sources=[
        SourceSpec(
            key="A",
            label="Ice Slide",
            world="ice",
            scene="ice_slide",
            law_type="friction",
            card_name="Low-Friction Card",
            calibration=_ice_calibration(),
            reference_params={"decel_mps2": 0.45},
            primary_param="decel_mps2",
            prompt=(
                f"{_ICE_CAMERA} 0.0s–0.5s: A bright neon-orange puck rests on the ice. 0.5s–4.5s: A player "
                "pushes the puck; it slides across the smooth ice, gliding with very low friction and "
                "slowing gradually."
            ),
        ),
        SourceSpec(
            key="B",
            label="Rail Bounce",
            world="ice",
            scene="rail_bounce",
            law_type="strike_bounce",
            card_name="Wall-Bounce Card",
            calibration=_ice_calibration(),
            reference_params={"restitution_e": 0.82},
            primary_param="restitution_e",
            prompt=(
                f"{_ICE_CAMERA} 0.0s–0.5s: A bright neon-orange puck rests near the bottom of the rink. "
                "0.5s–4.5s: A player pushes the puck; it slides diagonally across the smooth ice and "
                "bounces off the top rail, losing a little speed, then glides back down the rink."
            ),
        ),
    ],
    target=TargetSpec(
        world="ice",
        scene="ice_putt",
        title="Curved Bank Shot on Ice",
        vanilla_prompt=(
            "Static overhead camera looking straight down at an ice rink, zero camera movement. A player "
            "putts a bright neon-orange puck so it banks off the top rail into the blue target circle."
        ),
        law_type="friction",
        primary_param="decel_mps2",
        calibration=_ice_calibration(),
        composer_kind="ice_bank",
        constraints={
            "start_px": list(_ICE_PUTT["start_px"]),
            "target_px": list(_ICE_PUTT["target_px"]),
            "rail_y_px": _ICE_PUTT["rail_y_px"],
            "puck_r_px": _ICE_PUTT["puck_r_px"],
            "ppm": _ICE_PUTT["ppm"],
            "push_time_s": _ICE_PUTT["push_time_s"],
            "target_r_m": _ICE_PUTT["target_r_m"],
            "clip_s": 5.0,
        },
    ),
    benchmark_seeds=[1000, 1001, 1002],
)

MYSTERY_DOME = Scenario(
    id="mystery_dome",
    title="Mystery Dome",
    kind="mystery",
    tagline="Ambiguity Trap: probe first, then play",
    description=(
        "Nobody knows the gravity inside the dome, and a blind shot silently assumes Earth. "
        "The console first drops a probe ball to measure the hidden gravity, then chains a golf shot "
        "from the probe's last frame, scripted with the freshly measured card."
    ),
    sources=[
        EARTH_GOLF_SOURCE,
        SourceSpec(
            key="B",
            label="Dome Drop Probe",
            world="dome",
            scene="dome_drop",
            law_type="gravity",
            card_name="Hidden Gravity Card",
            calibration=CalibrationSpec(method="drop_height", ref_m=1.5, px_per_meter_hint=250.0,
                                        view="side", ball_diameter_m=PROBE_BALL_DIAMETER_M),
            reference_params={},
            primary_param="g_mps2",
            prompt=(
                "Static wide-angle tripod camera inside a plain matte-gray indoor dome, zero camera movement. "
                "0.0s–0.5s: A robotic arm holds a 25cm bright neon-orange ball perfectly still at 1.5m height, "
                "then opens its gripper and releases it straight down without throwing it. 0.5s–4.5s: "
                "The ball falls and bounces on the gray floor while a golf club and ball wait nearby."
            ),
        ),
    ],
    target=TargetSpec(
        world="dome",
        scene="dome_shot",
        title="Shot inside the Mystery Dome",
        vanilla_prompt=(
            "Static wide-angle tripod camera inside a plain matte-gray indoor dome, zero camera movement. "
            "A golf club strikes a bright neon-orange ball across the gray floor."
        ),
        law_type="gravity",
        primary_param="g_mps2",
        # placeholder hint: the pipeline replaces it with the probe card's px_per_meter
        calibration=CalibrationSpec(method="fixed", px_per_meter_hint=250.0, view="side"),
        composer_kind="dome_shot",
        constraints={"launch_time_s": 0.8, "max_range_m": _DOME_SHOT["max_range_m"], "clip_s": 5.0},
    ),
    unknown_physics=True,
    benchmark_seeds=[1000, 1001],
)

SCENARIOS: dict[str, Scenario] = {s.id: s for s in (LUNAR_GOLF, ICE_BANK, MYSTERY_DOME)}


def get_scenario(scenario_id: str) -> Scenario:
    """Return a deep copy of the scenario (callers may mutate it). KeyError if unknown."""
    if scenario_id not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario_id!r}; known: {sorted(SCENARIOS)}")
    return SCENARIOS[scenario_id].model_copy(deep=True)


def list_scenarios() -> list[Scenario]:
    return [s.model_copy(deep=True) for s in SCENARIOS.values()]
