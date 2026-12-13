"""Re-measure every cached LIVE (reactor) probe clip with the current tracker + probe card gating.

    python -m scripts.reaudit_live

No API calls: it re-reads the MP4s already in data/runs/. Writes each run's audit.json (and a PAN-3 rejected
sample for every gated VIOLATION) so the "Real FastPAN2 Physics Audit" tab shows current numbers.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from backend import config, pipeline, tracker, tuning
from backend.scenarios import get_scenario


def _source_for(label: str):
    m = re.search(r"(lunar_golf|mystery_dome|ice_bank)-probe([AB])", label)
    if m:
        return m.group(1), m.group(2)
    if "moon-drop" in label:
        return "lunar_golf", "B"
    return None, None


def main() -> int:
    rows = []
    for rd in sorted(Path(config.RUNS_DIR).iterdir()):
        req = pipeline._read_json(rd / "request.json") or {}
        if req.get("backend") != "reactor" or not (rd / "output.mp4").exists():
            continue
        scenario_id, key = _source_for(req.get("label", rd.name))
        if not scenario_id:
            print(f"skip {rd.name} (not a probe clip)")
            continue
        src = pipeline._source(get_scenario(scenario_id), key)
        start = req.get("starting_image")
        if start:
            src, start = pipeline.effective_source(src, "reactor")
        video = tuning._video_from_run(rd.name)
        card, audit = tracker.extract_card(video, src, card_id=f"reaudit-{rd.name}", scenario_id=scenario_id)
        audit.starting_image_url = pipeline.keep_start_frame(video, start)
        audit.card_gate = pipeline.gate_probe(src, audit)
        if audit.card_gate and audit.card_gate.startswith("rejected"):
            audit.rejected_sample_url = pipeline.write_rejected_sample(audit, scenario_id=scenario_id, source_key=key,
                                                                       starting_image=start)
        pipeline._write_audit(video, audit)
        g = audit.measured_params.get(audit.primary_param)
        rows.append((rd.name, audit.status, g, audit.physics_error_pct, audit.calibration_method, audit.card_gate))
    for r in rows:
        print(f"{r[0]}\n   {r[1]} | {r[4]} | measured {r[2]} | err {r[3]}% | gate: {r[5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
