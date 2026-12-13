"""Matched-seed benchmark: vanilla PAN 2 vs Physics Transplant over every scenario's benchmark_seeds.

CLI:  python -m backend.benchmark [--seeds-per-scenario N] [--fresh-cards]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from . import config, pipeline
from .schemas import BenchmarkArm, BenchmarkRow, BenchmarkSummary, CalibrationSpec, RolloutAudit

log = logging.getLogger("benchmark")

NOTE_MOCK = "SYNTHETIC — mock renderer; validates the pipeline, not PAN 2"
NOTE_LIVE = "Live FastPAN2 rollouts, matched seeds"


def _row(scenario_id: str, seed: int, arm: str, audit: RolloutAudit, expected: Optional[float]) -> BenchmarkRow:
    return BenchmarkRow(
        scenario_id=scenario_id, seed=seed, arm=arm, run_id=audit.run_id, status=audit.status,
        fault_source=audit.fault_source, primary_param=audit.primary_param,
        measured=audit.measured_params.get(audit.primary_param),
        expected=audit.expected_params.get(audit.primary_param, expected),
        physics_error_pct=audit.physics_error_pct,
    )


def summarize_arm(rows: list[BenchmarkRow]) -> BenchmarkArm:
    n = len(rows)
    if n == 0:
        return BenchmarkArm(n=0, pct_verified=0.0, pct_violation=0.0, pct_inconclusive=0.0, mean_error_pct=None)
    pct = lambda s: round(100.0 * sum(r.status == s for r in rows) / n, 1)  # noqa: E731
    errs = [r.physics_error_pct for r in rows if r.status != "INCONCLUSIVE" and r.physics_error_pct is not None]
    return BenchmarkArm(n=n, pct_verified=pct("VERIFIED"), pct_violation=pct("VIOLATION"),
                        pct_inconclusive=pct("INCONCLUSIVE"),
                        mean_error_pct=round(sum(errs) / len(errs), 2) if errs else None)


def _prepare(scenario, client, fresh_cards: bool, progress):
    """-> (target_scenario, composed, starting_image, calibration) or raises with a reason."""
    sid = scenario.id
    reuse = not fresh_cards
    if scenario.kind == "mystery":
        probe_card, _ = pipeline.get_or_probe_card(sid, "B", scenario.default_seed, reuse=reuse, client=client)
        strike_card, _ = pipeline.get_or_probe_card(sid, "A", scenario.default_seed, reuse=reuse, client=client)
        if probe_card is None or strike_card is None:
            raise RuntimeError("probe produced no card (INCONCLUSIVE)")
        last_frame = Path(config.RUNS_DIR) / (probe_card.source_run_id or "") / "last_frame.png"
        if not probe_card.source_run_id or not last_frame.is_file():
            raise RuntimeError("probe last_frame.png missing")
        calib = CalibrationSpec(method="fixed", px_per_meter_hint=probe_card.px_per_meter, view="side")
        target = scenario.target.model_copy(update={"calibration": calib})
        scen = scenario.model_copy(update={"target": target})
        composed = pipeline._composer().compose(scen, strike_card, probe_card)
        return scen, composed, str(last_frame), calib
    card_a, _ = pipeline.get_or_probe_card(sid, "A", scenario.default_seed, reuse=reuse, client=client)
    card_b, _ = pipeline.get_or_probe_card(sid, "B", scenario.default_seed, reuse=reuse, client=client)
    if card_a is None or card_b is None:
        raise RuntimeError("probe produced no card (INCONCLUSIVE)")
    composed = pipeline._composer().compose(scenario, card_a, card_b)
    return scenario, composed, pipeline.resolve_starting_image(scenario), scenario.target.calibration


def step_names(seeds_per_scenario: Optional[int] = None) -> list[str]:
    names = []
    for sc in pipeline.list_scenarios():
        seeds = sc.benchmark_seeds[:seeds_per_scenario] if seeds_per_scenario else sc.benchmark_seeds
        names.append(f"Benchmark {sc.id} ({len(seeds)} seeds)")
    return names + ["Summarize"]


def run_benchmark(progress=None, seeds_per_scenario: Optional[int] = None,
                  fresh_cards: bool = False) -> BenchmarkSummary:
    client = config.get_client()
    backend = getattr(client, "name", None) or config.backend_name()
    rows: list[BenchmarkRow] = []
    for scenario in pipeline.list_scenarios():
        seeds = scenario.benchmark_seeds[:seeds_per_scenario] if seeds_per_scenario else scenario.benchmark_seeds
        step = f"Benchmark {scenario.id} ({len(seeds)} seeds)"
        pipeline._emit(progress, step, "running", "cards + composition")
        try:
            scen, composed, start, calib = _prepare(scenario, client, fresh_cards, progress)
        except Exception as exc:
            log.error("benchmark %s skipped: %s", scenario.id, exc)
            pipeline._emit(progress, step, "error", f"skipped: {exc}")
            continue
        target = scen.target
        expected = composed.expected_params.get(target.primary_param)
        done = 0
        for seed in seeds:
            pipeline._emit(progress, step, "running", f"seed {seed} ({done}/{len(seeds)})")
            errors: list[str] = []
            v_vid, t_vid, gen_err = pipeline._render_pair(client, scenario.id, target.vanilla_prompt,
                                                          composed.prompt, seed, start,
                                                          ("bench-vanilla", "bench-transplanted"))
            errors += gen_err
            v = pipeline._audit(v_vid, composed, target, calib, "Vanilla PAN 2", errors)
            t = pipeline._audit(t_vid, composed, target, calib, "Physics Transplant", errors)
            if v:
                rows.append(_row(scenario.id, seed, "vanilla", v, expected))
            if t:
                rows.append(_row(scenario.id, seed, "transplanted", t, expected))
            for e in errors:
                log.warning("benchmark %s seed %s: %s", scenario.id, seed, e)
            done += 1
        pipeline._emit(progress, step, "done", f"{done} matched-seed pairs")

    pipeline._emit(progress, "Summarize", "running")
    summary = BenchmarkSummary(
        created_at=config.now_iso(), backend=backend,
        note=NOTE_MOCK if backend == "mock" else NOTE_LIVE,
        arms={arm: summarize_arm([r for r in rows if r.arm == arm]) for arm in ("vanilla", "transplanted")},
        rows=rows,
    )
    path = Path(config.BENCHMARK_SUMMARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    pipeline._emit(progress, "Summarize", "done",
                   f"vanilla {summary.arms['vanilla'].pct_verified}% verified vs "
                   f"transplanted {summary.arms['transplanted'].pct_verified}%")
    return summary


def format_table(summary: BenchmarkSummary) -> str:
    fmt = lambda x, d=2: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
    lines = [f"Benchmark ({summary.backend}) — {summary.note}", ""]
    hdr = f"{'scenario':<14}{'seed':>6}  {'arm':<13}{'status':<14}{'fault':<18}{'param':<12}{'measured':>9}{'expected':>9}{'err %':>8}"
    lines += [hdr, "-" * len(hdr)]
    for r in summary.rows:
        lines.append(f"{r.scenario_id:<14}{r.seed:>6}  {r.arm:<13}{r.status:<14}{r.fault_source:<18}"
                     f"{r.primary_param:<12}{fmt(r.measured):>9}{fmt(r.expected):>9}{fmt(r.physics_error_pct, 1):>8}")
    lines += ["", f"{'arm':<14}{'n':>4}{'verified %':>12}{'violation %':>13}{'inconcl. %':>12}{'mean err %':>12}"]
    for name, a in summary.arms.items():
        lines.append(f"{name:<14}{a.n:>4}{a.pct_verified:>12.1f}{a.pct_violation:>13.1f}"
                     f"{a.pct_inconclusive:>12.1f}{fmt(a.mean_error_pct, 1):>12}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Vanilla vs Physics Transplant, matched seeds")
    ap.add_argument("--seeds-per-scenario", type=int, default=None)
    ap.add_argument("--fresh-cards", action="store_true", help="re-probe source cards instead of reusing cache")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    def progress(step, status, detail=""):
        print(f"[{status:>7}] {step}: {detail}", flush=True)

    summary = run_benchmark(progress=progress, seeds_per_scenario=args.seeds_per_scenario,
                            fresh_cards=args.fresh_cards)
    print()
    print(format_table(summary))
    print(f"\nSaved {config.BENCHMARK_SUMMARY}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    sys.exit(main())
