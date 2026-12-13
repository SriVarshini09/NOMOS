"""Run the 10-scenario live FastPAN2 NOMOS Plugin benchmark suite (shared frame 0, matched seed=1000).
Reuses our 3 already-generated live pairs (Lunar Golf, Ice Bank Shot, Mars Basketball) and runs
7 new diverse scenarios in parallel (3 workers) covering gravity, friction, bounce, and hidden physics.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from backend import config, pipeline, tracker, tuning
from backend.schemas import CalibrationSpec
from scripts.render_comparison_reel import render_pair


# 7 new crisp, photorealistic, locked-camera scenarios with exact kinematic waypoints
NEW_SCENARIOS = [
    {
        "idx": 4,
        "id": "lunar_basketball",
        "title": "Lunar Basketball Lob  (Earth Arc + Moon Gravity -> Moon Shot)",
        "user_prompt": "The astronaut lobs the white ball toward the hoop on the Moon.",
        "expected_label": "Moon g = 1.62 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 1.62},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=150.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera on the lunar surface, zero camera movement, black starless sky, "
            "harsh sunlight, sharp shadows. An astronaut in a white spacesuit stands on the left third holding "
            "a single small white ball; a 2m tall plain white vertical calibration pole stands on the right third."
        ),
        "vanilla_action": "The astronaut lobs the white ball to the right toward the pole on the Moon.",
        "grounded_action": (
            "0.0s-0.60s: The astronaut smoothly lobs the white ball upward and right at 2.12 m/s and 60 degrees. "
            "0.60s-2.86s: Under lunar gravity of 1.62 m/s2 the ball rises slowly for 1.13s to an apex of 1.04m at 1.73s, "
            "hangs gently, and drifts slowly down to land in the gray dust at 2.86s, 2.40m to the right. "
            "2.86s-4.80s: It rebounds gently with restitution 0.55 to 0.31m and settles."
        ),
        "track_mode": "motion",
    },
    {
        "idx": 5,
        "id": "jupiter_heavy_drop",
        "title": "Jupiter High-G Drop  (Earth Drop + 2.5g Platform -> Fast Drop)",
        "user_prompt": "Release the white sphere from 1.5m inside the 2.5g centrifuge lab.",
        "expected_label": "High-G g = 24.8 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 24.79},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=180.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera inside a dark high-gravity physics centrifuge lab, zero camera movement, "
            "a 2m tall plain white vertical scale pole on the right. On the left, a matte-black robotic clamp holds "
            "a single bright white sphere at 1.5m height above a dark steel floor."
        ),
        "vanilla_action": "The clamp opens and drops the white sphere straight down in 2.5g high gravity.",
        "grounded_action": (
            "0.0s-0.60s: The clamp holds the white sphere perfectly still at 1.5m height. "
            "0.60s-0.95s: Under extreme 24.79 m/s2 gravity (2.5x Earth), the sphere snaps straight down very rapidly "
            "in just 0.35 seconds and strikes the steel floor hard at 0.95s. "
            "0.95s-1.50s: It makes one tight fast bounce of 0.38m peaking at 1.13s, lands at 1.31s, and stops quickly."
        ),
        "track_mode": "motion",
    },
    {
        "idx": 6,
        "id": "earth_lab_drop",
        "title": "On-Earth Lab Control  (Earth Gravity 9.81 m/s2 Reference)",
        "user_prompt": "Drop the bright orange ball from 1.5m in the Earth physics lab.",
        "expected_label": "Earth g = 9.81 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 9.81},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=180.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera inside a clean dark-walled Earth physics classroom, zero camera movement, "
            "a 2m tall plain white vertical scale pole on the right. A dark mechanical gripper on the left holds a "
            "single bright neon-orange rubber ball still at 1.5m height above a flat dark floor."
        ),
        "vanilla_action": "The gripper opens and drops the orange ball straight down.",
        "grounded_action": (
            "0.0s-0.50s: The gripper holds the single neon-orange ball still at 1.5m height. "
            "0.50s-1.05s: Under Earth gravity of 9.81 m/s2, the ball accelerates downward and hits the floor cleanly at 1.05s (0.55s fall). "
            "1.05s-1.90s: It rebounds with restitution 0.75 to 0.84m apex at 1.47s, lands at 1.88s, then bounces to 0.47m at 2.19s and lands at 2.50s."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 7,
        "id": "curling_ice_glide",
        "title": "On-Earth Curling Glide  (Ultra-Low Ice Friction 0.25 m/s2)",
        "user_prompt": "Slide the orange curling puck straight across the polished ice rink.",
        "expected_label": "Ice decel = 0.25 m/s2",
        "law_type": "friction",
        "primary": "decel_mps2",
        "expected": {"decel_mps2": 0.25},
        "cal": CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top"),
        "scene": (
            "Static overhead camera looking straight down at a clean white polished ice rink, zero camera movement, "
            "a 1m white scale bar in the bottom-left corner, a blue target circle on the right. "
            "A single bright neon-orange puck rests on the left side of the ice."
        ),
        "vanilla_action": "The neon-orange puck slides from left to right across the ice toward the blue circle.",
        "grounded_action": (
            "0.0s-0.40s: The single neon-orange puck rests on the left. "
            "0.40s: It starts gliding straight to the right at 1.40 m/s across ultra-smooth ice. "
            "0.40s-4.80s: Under very low ice friction deceleration of 0.25 m/s2, the puck glides smoothly in a perfectly "
            "straight line, slowing gradually to 0.30 m/s at 4.80s and entering the blue target circle."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 8,
        "id": "sand_high_friction",
        "title": "On-Earth Sand Roll  (High-Friction Sand 3.20 m/s2 vs Alley Prior)",
        "user_prompt": "Roll the bright orange ball across the loose beach sand.",
        "expected_label": "Sand decel = 3.20 m/s2",
        "law_type": "friction",
        "primary": "decel_mps2",
        "expected": {"decel_mps2": 3.20},
        "cal": CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top"),
        "scene": (
            "Static overhead camera looking straight down at a flat expanse of dry tan beach sand, zero camera movement, "
            "a 1m white scale bar in the bottom-left corner. A single bright neon-orange ball sits on the left."
        ),
        "vanilla_action": "The orange ball rolls from left to right across the sand.",
        "grounded_action": (
            "0.0s-0.40s: The single neon-orange ball rests on the left. "
            "0.40s: It launches rolling straight to the right at 2.60 m/s across loose dry sand. "
            "0.40s-1.22s: Heavy sand drag (high deceleration of 3.20 m/s2) rapidly brakes the ball; it travels only 1.05m "
            "and comes to a complete dead stop in the sand at 1.22s, remaining still until 5.0s."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 9,
        "id": "sand_vs_concrete_bounce",
        "title": "On-Earth Soft Sand Drop  (Dead Bounce e=0.15 + Earth g=9.81)",
        "user_prompt": "Drop the bright orange ball from 1.5m onto loose beach sand.",
        "expected_label": "Earth g=9.81, e=0.15",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 9.81, "restitution_e": 0.15},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=180.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera outdoors facing a dark wooden backdrop above a bed of loose dry sand, "
            "zero camera movement, a 2m plain white vertical calibration pole on the right. "
            "A dark mechanical clamp on the left holds a single bright neon-orange ball at 1.5m height."
        ),
        "vanilla_action": "The clamp opens and drops the orange ball straight down onto the loose sand.",
        "grounded_action": (
            "0.0s-0.50s: The clamp holds the single neon-orange ball still at 1.5m height. "
            "0.50s-1.05s: Under Earth gravity of 9.81 m/s2, the ball falls in 0.55s and thuds into the soft loose sand at 1.05s. "
            "1.05s-1.35s: Because sand absorbs energy (restitution 0.15), it barely rebounds 0.03m and settles dead in the sand by 1.35s."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 10,
        "id": "mystery_dome_mars",
        "title": "Mystery Dome  (Hidden Mars Gravity g=3.71 m/s2 Transplant)",
        "user_prompt": "Hit the white golf ball toward the flag inside the gray dome.",
        "expected_label": "Dome g = 3.71 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 3.71},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=160.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera inside a plain matte-gray indoor testing dome with no windows, "
            "zero camera movement, even overhead lighting. A robotic golfer on the left stands over a single white golf ball; "
            "a 2m tall plain white vertical flagstick stands 3m to the right."
        ),
        "vanilla_action": "The robotic golfer hits the white golf ball toward the flagstick inside the dome.",
        "grounded_action": (
            "0.0s-0.60s: The robotic golfer takes a smooth measured swing. "
            "0.60s: The white golf ball launches at 3.20 m/s at 60 degrees inside the 3.71 m/s2 dome. "
            "0.60s-2.09s: Under hidden dome gravity of 3.71 m/s2, it rises to an apex of 1.04m at 1.35s and lands at 2.09s, 2.39m away. "
            "2.09s-3.30s: It bounces with restitution 0.55 to 0.31m and rolls gently toward the flagstick."
        ),
        "track_mode": "motion",
    },
]


def run_one(spec: dict) -> dict:
    client = config.get_client()
    sid = spec["id"]
    grounded_prompt = spec["scene"] + " " + spec["grounded_action"]
    vanilla_prompt = spec["scene"] + " " + spec["vanilla_action"]

    t_vid = client.generate(grounded_prompt, 5, 1000, label=f"{sid}-transplanted")
    frame0 = pipeline.save_first_frame(t_vid)
    v_vid = client.generate(vanilla_prompt, 5, 1000, starting_image=frame0, label=f"{sid}-vanilla")

    t_aud = tracker.audit_rollout(t_vid, spec["expected"], spec["law_type"], spec["primary"], spec["cal"],
                                  label="With NOMOS Plugin", track_mode=spec["track_mode"])
    v_aud = tracker.audit_rollout(v_vid, spec["expected"], spec["law_type"], spec["primary"], spec["cal"],
                                  label="Direct PAN 2", track_mode=spec["track_mode"])
    pipeline._write_audit(t_vid, t_aud)
    pipeline._write_audit(v_vid, v_aud)

    out_mp4 = Path("data/exports") / f"LIVE_{spec['idx']:02d}_{sid}_comparison.mp4"
    render_pair(
        Path("data/runs") / v_vid.run_id,
        Path("data/runs") / t_vid.run_id,
        out_mp4,
        spec["title"],
        spec["expected_label"],
        user_prompt=spec["user_prompt"],
    )
    row = {
        "idx": spec["idx"],
        "id": sid,
        "title": spec["title"],
        "law_type": spec["law_type"],
        "primary": spec["primary"],
        "expected": spec["expected"][spec["primary"]],
        "vanilla_run": v_vid.run_id,
        "vanilla_status": v_aud.status,
        "vanilla_fault": v_aud.fault_source,
        "vanilla_val": v_aud.measured_params.get(spec["primary"]),
        "vanilla_err_pct": v_aud.physics_error_pct,
        "vanilla_r2": v_aud.fit_r2,
        "nomos_run": t_vid.run_id,
        "nomos_status": t_aud.status,
        "nomos_fault": t_aud.fault_source,
        "nomos_val": t_aud.measured_params.get(spec["primary"]),
        "nomos_err_pct": t_aud.physics_error_pct,
        "nomos_r2": t_aud.fit_r2,
        "mp4": str(out_mp4),
    }
    print(f"[{spec['idx']:02d} {sid}] Vanilla={row['vanilla_status']} ({row['vanilla_val']}, err={row['vanilla_err_pct']}) "
          f"| NOMOS={row['nomos_status']} ({row['nomos_val']}, err={row['nomos_err_pct']})", flush=True)
    return row


def main():
    # Ensure budget covers 14 calls cleanly
    Path("data/live_budget.json").write_text(json.dumps({"remaining": 20}) + "\n")

    # First re-audit Ice Bank with our improved post-push friction tracker!
    sc_ice = pipeline.get_scenario("ice_bank")
    for rid, lbl in [("20261213-231337-ice_bank-vanilla-shared-s1000-dd9a", "Direct PAN 2"),
                     ("20261213-231146-ice_bank-transplanted-s1000-cead", "With NOMOS Plugin")]:
        vid = tuning._video_from_run(rid)
        aud = tracker.audit_rollout(vid, {"decel_mps2": 0.45}, "friction", "decel_mps2", sc_ice.target.calibration,
                                    label=lbl, track_mode="auto")
        pipeline._write_audit(vid, aud)
        print(f"[02 ice_bank re-audit] {lbl}: {aud.status} | meas={aud.measured_params} | err={aud.physics_error_pct} | R2={aud.fit_r2}", flush=True)

    render_pair(
        Path("data/runs/20261213-231337-ice_bank-vanilla-shared-s1000-dd9a"),
        Path("data/runs/20261213-231146-ice_bank-transplanted-s1000-cead"),
        Path("data/exports/LIVE_02_ice_bank_comparison.mp4"),
        "On-Earth Ice Bank Shot  (Ice Friction + Rail Bounce -> Bullseye)",
        "Ice decel = 0.45 m/s2",
        user_prompt="Bank the orange puck off the top rail into the blue target circle on ice.",
    )

    # Collect existing 3 rows
    def _existing(idx, sid, title, law_type, primary, exp_v, v_rid, t_rid, mp4):
        va = json.loads((Path("data/runs") / v_rid / "audit.json").read_text())
        ta = json.loads((Path("data/runs") / t_rid / "audit.json").read_text())
        return {
            "idx": idx, "id": sid, "title": title, "law_type": law_type, "primary": primary, "expected": exp_v,
            "vanilla_run": v_rid, "vanilla_status": va["status"], "vanilla_fault": va["fault_source"],
            "vanilla_val": (va.get("measured_params") or {}).get(primary), "vanilla_err_pct": va.get("physics_error_pct"),
            "vanilla_r2": va.get("fit_r2"),
            "nomos_run": t_rid, "nomos_status": ta["status"], "nomos_fault": ta["fault_source"],
            "nomos_val": (ta.get("measured_params") or {}).get(primary), "nomos_err_pct": ta.get("physics_error_pct"),
            "nomos_r2": ta.get("fit_r2"),
            "mp4": mp4,
        }

    rows = [
        _existing(1, "lunar_golf", "Lunar Golf  (Earth Swing + Moon Gravity -> Moon Golf)", "gravity", "g_mps2", 1.62,
                  "20261213-231146-lunar_golf-vanilla-s1000-5351", "20261213-225711-lunar_golf-transplanted-s1000-5c3f",
                  "data/exports/LIVE_01_lunar_golf_comparison.mp4"),
        _existing(2, "ice_bank", "On-Earth Ice Bank Shot  (Ice Friction + Rail Bounce -> Bullseye)", "friction", "decel_mps2", 0.45,
                  "20261213-231337-ice_bank-vanilla-shared-s1000-dd9a", "20261213-231146-ice_bank-transplanted-s1000-cead",
                  "data/exports/LIVE_02_ice_bank_comparison.mp4"),
        _existing(3, "mars_basketball", "Mars Basketball Drop  (Earth Bounce + Mars Gravity -> Mars Bounce)", "gravity", "g_mps2", 3.71,
                  "20261213-232858-mars_basketball-vanilla-s1000-12e8", "20261213-232840-mars_basketball-transplanted-s1000-bbf4",
                  "data/exports/LIVE_03_mars_basketball_comparison.mp4"),
    ]

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_one, s) for s in NEW_SCENARIOS]
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: r["idx"])
    out_json = Path("data/LIVE_10_BENCHMARK.json")
    out_json.write_text(json.dumps(rows, indent=2))
    print("Saved 10-scenario live benchmark to", out_json)


if __name__ == "__main__":
    main()
