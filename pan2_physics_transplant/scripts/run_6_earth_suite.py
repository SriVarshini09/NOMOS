"""Run 6 diverse On-Earth live FastPAN2 comparison pairs (shared frame 0, matched seed=1000)
covering sports, billiards, outdoor surfaces, and warehouse robotics.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from backend import config, pipeline, tracker
from backend.schemas import CalibrationSpec
from scripts.render_comparison_reel import render_pair

EARTH_SCENARIOS = [
    {
        "idx": 1,
        "id": "earth_basketball_shot",
        "title": "On-Earth Basketball Arc  (Indoor Gym, g = 9.81 m/s2)",
        "user_prompt": "Toss the white ball in a high arc toward the basket inside the gym.",
        "expected_label": "Earth g = 9.81 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 9.81},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=150.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera inside a dark-walled indoor basketball gym, zero camera movement, "
            "a 2m tall plain white vertical calibration pole standing on the right third. "
            "On the left third, a player in dark clothes stands holding a single small bright white ball."
        ),
        "vanilla_action": "The player tosses the white ball in a high arc toward the right.",
        "grounded_action": (
            "0.0s-0.50s: The player winds up smoothly and releases the white ball at 0.50s at 5.80 m/s and 60 degrees. "
            "0.50s-1.52s: Under exact Earth gravity of 9.81 m/s2, the ball rises briskly for 0.51s to an apex of 1.29m at 1.01s, "
            "then falls symmetrically and hits the gym floor cleanly at 1.52s, 2.97m to the right. "
            "1.52s-2.30s: It rebounds cleanly with restitution 0.72 to 0.67m at 1.89s and lands at 2.26s."
        ),
        "track_mode": "motion",
    },
    {
        "idx": 2,
        "id": "earth_pool_bank",
        "title": "On-Earth Pool Bank Shot  (Green Felt decel=0.55 + Cushion Bounce)",
        "user_prompt": "Bank the bright orange billiard ball off the top rail toward the corner pocket.",
        "expected_label": "Felt decel = 0.55 m/s2",
        "law_type": "friction",
        "primary": "decel_mps2",
        "expected": {"decel_mps2": 0.55},
        "cal": CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=180.0, view="top"),
        "scene": (
            "Static overhead camera looking straight down at a flat green felt billiards pool table, zero camera movement, "
            "dark wooden cushion rail along the top edge, a white target ring on the right side, "
            "a 1m white scale bar in the bottom-left corner. A single bright neon-orange billiard ball rests on the bottom-left."
        ),
        "vanilla_action": "The orange billiard ball rolls up-right, banks off the top rail, and heads toward the white ring.",
        "grounded_action": (
            "0.0s-0.40s: The single neon-orange billiard ball rests on the bottom-left. "
            "0.40s-1.90s: Struck cleanly at 2.10 m/s up-right at 45 degrees, it rolls in a laser-straight line across the green felt "
            "with smooth felt deceleration of 0.55 m/s2, striking the top cushion rail at 1.90s. "
            "1.90s-3.80s: It rebounds at a crisp mirror 45-degree angle down-right, slowing smoothly at 0.55 m/s2 into the white target ring."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 3,
        "id": "earth_soccer_chip",
        "title": "On-Earth Soccer Chip  (Outdoor Pitch, g = 9.81 m/s2)",
        "user_prompt": "Chip the white soccer ball in an arc toward the pole on the grass field.",
        "expected_label": "Earth g = 9.81 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 9.81},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=150.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera at a soccer pitch against a dark tree-line background, zero camera movement, "
            "a 2m tall plain white vertical training pole planted on the right third. "
            "On the left third, a player in a dark kit stands behind a single white soccer ball on the grass."
        ),
        "vanilla_action": "The player chips the white soccer ball through the air toward the white pole.",
        "grounded_action": (
            "0.0s-0.60s: The player steps in and chips the white soccer ball at 0.60s at 5.60 m/s and 58 degrees. "
            "0.60s-1.57s: Under exact Earth gravity of 9.81 m/s2, the ball climbs for 0.48s to an apex of 1.15m at 1.08s, "
            "then drops briskly and lands on the grass at 1.57s, 2.88m to the right. "
            "1.57s-2.20s: It makes one clean grass bounce (restitution 0.55) to 0.35m and rolls to a stop."
        ),
        "track_mode": "motion",
    },
    {
        "idx": 4,
        "id": "earth_wet_asphalt",
        "title": "On-Earth Wet Asphalt Slide  (Road Friction decel = 1.40 m/s2)",
        "user_prompt": "Slide the bright orange test disc straight across the wet dark asphalt.",
        "expected_label": "Asphalt decel = 1.40 m/s2",
        "law_type": "friction",
        "primary": "decel_mps2",
        "expected": {"decel_mps2": 1.40},
        "cal": CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top"),
        "scene": (
            "Static overhead camera looking straight down at a flat dark wet asphalt test track, zero camera movement, "
            "a 1m white scale bar in the bottom-left corner. A single bright neon-orange rubber disc rests on the left."
        ),
        "vanilla_action": "The neon-orange disc slides from left to right across the wet asphalt.",
        "grounded_action": (
            "0.0s-0.40s: The single neon-orange disc rests on the left. "
            "0.40s: It launches straight to the right at 2.40 m/s across the wet asphalt. "
            "0.40s-2.11s: Steady wet-asphalt friction (deceleration 1.40 m/s2) slows it smoothly in a straight line "
            "over 2.06m until it comes to a clean stop at 2.11s and stays stationary."
        ),
        "track_mode": "auto",
    },
    {
        "idx": 5,
        "id": "earth_baseball_lob",
        "title": "On-Earth Baseball Lob  (Outfield Wall, g = 9.81 m/s2)",
        "user_prompt": "Lob the white baseball across the field toward the foul pole.",
        "expected_label": "Earth g = 9.81 m/s2",
        "law_type": "gravity",
        "primary": "g_mps2",
        "expected": {"g_mps2": 9.81},
        "cal": CalibrationSpec(method="flagstick", ref_m=2.0, px_per_meter_hint=150.0, view="side"),
        "scene": (
            "Static wide-angle tripod camera facing a dark green baseball outfield wall, zero camera movement, "
            "a 2m tall plain white vertical scale pole on the right third. "
            "On the left third, a player in a dark jersey stands holding a single crisp white baseball."
        ),
        "vanilla_action": "The player lobs the white baseball in an arc toward the pole on the right.",
        "grounded_action": (
            "0.0s-0.50s: The player makes a smooth underhand lob releasing the white baseball at 0.50s at 5.70 m/s and 60 degrees. "
            "0.50s-1.51s: Under Earth gravity of 9.81 m/s2, the baseball rises for 0.50s to an apex of 1.24m at 1.00s, "
            "and descends cleanly to hit the infield dirt at 1.51s, 2.87m to the right. "
            "1.51s-2.10s: It takes one crisp bounce of 0.35m and rolls gently."
        ),
        "track_mode": "motion",
    },
    {
        "idx": 6,
        "id": "earth_warehouse_slide",
        "title": "On-Earth Warehouse Concrete Slide  (Robotics decel = 2.40 m/s2)",
        "user_prompt": "Push the bright orange test puck across the rough concrete warehouse floor.",
        "expected_label": "Concrete decel = 2.40 m/s2",
        "law_type": "friction",
        "primary": "decel_mps2",
        "expected": {"decel_mps2": 2.40},
        "cal": CalibrationSpec(method="fixed", ref_m=1.0, px_per_meter_hint=160.0, view="top"),
        "scene": (
            "Static overhead camera looking straight down at a matte gray rough concrete warehouse floor, zero camera movement, "
            "a 1m white scale bar in the bottom-left corner, a painted yellow drop-zone square on the right. "
            "A single bright neon-orange weighted test puck rests on the left."
        ),
        "vanilla_action": "The neon-orange test puck slides from left to right across the concrete toward the yellow square.",
        "grounded_action": (
            "0.0s-0.40s: The single neon-orange test puck rests on the left. "
            "0.40s: It slides straight to the right at 2.80 m/s onto the rough concrete floor. "
            "0.40s-1.57s: Rough concrete friction (deceleration 2.40 m/s2) brakes it steadily over 1.63m; "
            "it stops cleanly inside the yellow drop-zone at 1.57s and stays motionless."
        ),
        "track_mode": "auto",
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

    out_mp4 = Path("data/exports") / f"EARTH_{spec['idx']:02d}_{sid}_comparison.mp4"
    render_pair(
        Path("data/runs") / v_vid.run_id,
        Path("data/runs") / t_vid.run_id,
        out_mp4,
        spec["title"],
        spec["expected_label"],
        user_prompt=spec["user_prompt"],
    )
    row = {
        "idx": spec["idx"], "id": sid, "title": spec["title"],
        "law_type": spec["law_type"], "primary": spec["primary"], "expected": spec["expected"][spec["primary"]],
        "vanilla_run": v_vid.run_id, "vanilla_status": v_aud.status, "vanilla_fault": v_aud.fault_source,
        "vanilla_val": v_aud.measured_params.get(spec["primary"]), "vanilla_err_pct": v_aud.physics_error_pct, "vanilla_r2": v_aud.fit_r2,
        "nomos_run": t_vid.run_id, "nomos_status": t_aud.status, "nomos_fault": t_aud.fault_source,
        "nomos_val": t_aud.measured_params.get(spec["primary"]), "nomos_err_pct": t_aud.physics_error_pct, "nomos_r2": t_aud.fit_r2,
        "mp4": str(out_mp4),
    }
    print(f"[EARTH {spec['idx']:02d} {sid}] V={row['vanilla_status']} ({row['vanilla_val']}, err={row['vanilla_err_pct']}) "
          f"| N={row['nomos_status']} ({row['nomos_val']}, err={row['nomos_err_pct']})", flush=True)
    return row


def main():
    Path("data/live_budget.json").write_text(json.dumps({"remaining": 20}) + "\n")
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_one, s) for s in EARTH_SCENARIOS]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["idx"])
    out = Path("data/LIVE_EARTH_6_BENCHMARK.json")
    out.write_text(json.dumps(rows, indent=2))
    print("Saved 6 On-Earth live benchmark to", out)


if __name__ == "__main__":
    main()
