"""Shared geometry + physics rules for synthetic scenes, the composer and the tracker.

Owned by the integrator. Agents import from here; they do not edit it.

Coordinate conventions
----------------------
* Frames are W x H = 1248 x 704 BGR, 24 fps, 5 s -> 121 frames; frame i is at t = i / FPS.
* Image y grows DOWN. Side view: height_m = (ground_y_px - ball_r_px - y_px) / ppm (ball-center height).
* Top view (ice): x right, y down; "aim angle" is measured from +x toward SCREEN-UP (i.e. -y), degrees.

Shared kinematic rules (mock renderer and composer MUST both follow these exactly)
------------------------------------------------------------------------------------
Side view (golf / drop / dome):
  * Ball flies ballistically with gravity g (no drag).
  * On ground contact (ball center reaches ground_y_px - ball_r_px): vy' = -e * vy, vx' = BOUNCE_TANGENTIAL_RETENTION * vx.
  * If the rebound vertical speed e*|vy| < ROLL_THRESHOLD_MPS the ball stops bouncing and ROLLS:
    horizontal speed decays at roll_decel (m/s^2) until 0.
  * A wall at x = max_x_px (if the scene defines it) reflects vx' = -e * vx.
Top view (ice):
  * Puck decelerates at constant decel (m/s^2) along its velocity direction until it stops.
  * Rail is the horizontal line y = rail_y_px; the puck CENTER reflects at y = rail_y_px + puck_r_px:
    vy' = -e * vy, vx' = vx (no tangential loss).
"""
from __future__ import annotations

W, H, FPS, SECONDS = 1248, 704, 24, 5
N_FRAMES = SECONDS * FPS + 1  # 121

# Neon-orange ball / puck. BGR for drawing; HSV (OpenCV: H 0-180) for tracking.
BALL_BGR = (0, 110, 255)
BALL_HSV_LO = (5, 150, 150)
BALL_HSV_HI = (22, 255, 255)
# Nothing else in a scene may fall inside BALL_HSV_LO..HI. Avoid reds, oranges, browns, yellows.

BOUNCE_TANGENTIAL_RETENTION = 0.8
ROLL_THRESHOLD_MPS = 0.5

EARTH_G = 9.81
MOON_G = 1.62

# Tracker thresholds (spec)
MIN_DETECTION_RATIO = 0.60
MIN_FIT_R2 = 0.85
MIN_DETECTIONS = 8
VERIFY_TOLERANCE_PCT = 15.0

SCENES: dict[str, dict] = {
    # ---- side view, golf: calibrated from a 2.0 m white flagstick in frame 0
    "golf_earth": dict(view="side", ppm=100.0, ground_y_px=600, tee_x_px=180, flag_x_px=1080,
                       flag_height_m=2.0, ball_r_px=9, launch_time_s=0.8, max_x_px=1230),
    "golf_moon": dict(view="side", ppm=100.0, ground_y_px=600, tee_x_px=180, flag_x_px=1080,
                      flag_height_m=2.0, ball_r_px=9, launch_time_s=0.8, max_x_px=1230),
    # ---- side view, drops: calibrated from the 1.5 m drop (ball-center travel)
    "moon_drop": dict(view="side", ppm=250.0, ground_y_px=620, drop_x_px=560, drop_height_m=1.5,
                      ball_r_px=14, release_time_s=0.5),
    "dome_drop": dict(view="side", ppm=250.0, ground_y_px=620, drop_x_px=420, drop_height_m=1.5,
                      ball_r_px=12, release_time_s=0.5),
    # ---- dome shot: same camera as dome_drop (clip 2 is chained from clip 1's last frame)
    "dome_shot": dict(view="side", ppm=250.0, ground_y_px=620, tee_x_px=200, ball_r_px=12,
                      launch_time_s=0.8, max_x_px=1200, max_range_m=2.2),
    # ---- top view, ice: calibrated from a 1.0 m white scale bar (fixed ppm)
    "ice_slide": dict(view="top", ppm=160.0, puck_r_px=12, rail_y_px=90, start_px=(200, 380),
                      push_time_s=0.5, scale_bar_m=1.0),
    "rail_bounce": dict(view="top", ppm=160.0, puck_r_px=12, rail_y_px=90, start_px=(300, 600),
                        push_time_s=0.5, scale_bar_m=1.0),
    "ice_putt": dict(view="top", ppm=160.0, puck_r_px=12, rail_y_px=90, start_px=(400, 360),
                     target_px=(855, 360), target_r_m=0.3, push_time_s=0.5, scale_bar_m=1.0),
}

# Lunar golf composer constraint: the whole first flight must fit in frame.
LUNAR_GOLF_MAX_RANGE_M = 4.5

# ---------------------------------------------------------------------------
# MOCK-ONLY ground truth. Only MockPAN2Client may read this. The tracker,
# composer, pipeline and verifier must NEVER import it (that would be cheating).
# ---------------------------------------------------------------------------
MOCK_WORLDS: dict[str, dict] = {
    "earth": {"g": 9.81, "e_ground": 0.55, "roll_decel": 2.5},
    "moon": {"g": 1.62, "e_ground": 0.35, "roll_decel": 0.41},
    "dome": {"g": 3.71, "e_ground": 0.60, "roll_decel": 0.9},   # hidden physics of the Mystery Dome
    "ice": {"decel": 0.45, "e_rail": 0.82},
    "carpet_prior": {"decel": 2.0, "e_rail": 0.5},              # what vanilla 'snaps' to on ice
}
MOCK_DEFAULTS: dict[str, float] = {
    "earth_swing_speed_mps": 6.0,     # golf_earth probe + Earth-prior vanilla lunar golf
    "earth_swing_angle_deg": 35.0,
    "dome_vanilla_swing_speed_mps": 4.0,
    "vanilla_putt_speed_mps": 2.0,
    "ice_slide_speed_mps": 1.8, "ice_slide_aim_deg": 0.0,
    "rail_bounce_speed_mps": 2.6, "rail_bounce_aim_deg": 55.0,
}
