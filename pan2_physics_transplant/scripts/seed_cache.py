"""Seed data/ so the UI has a cached run for every scenario.

    python -m scripts.seed_cache [--fresh-cards] [--skip-benchmark] [--seeds-per-scenario N]

Runs run_compare(lunar_golf), run_compare(ice_bank), run_mystery_chain(), then the benchmark.
Uses whatever backend config selects (mock unless REACTOR_API_KEY is set / PAN2_BACKEND=reactor).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import benchmark, config, pipeline  # noqa: E402


def _progress(step, status, detail=""):
    print(f"   [{status:>7}] {step}{': ' + detail if detail else ''}", flush=True)


def _fmt(audit) -> str:
    if audit is None:
        return "—"
    m = audit.measured_params.get(audit.primary_param)
    err = f" err {audit.physics_error_pct:.1f}%" if audit.physics_error_pct is not None else ""
    tag = "EARTH-PRIOR DRIFT" if audit.status == "VIOLATION" and audit.earth_prior_drift else audit.status
    return f"{tag} ({audit.primary_param}={'—' if m is None else f'{m:.3g}'}{err}, fault {audit.fault_source})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fresh-cards", action="store_true", help="re-probe source cards")
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--seeds-per-scenario", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    print(f"Backend: {config.backend_name()}  |  data: {config.DATA_DIR}\n")
    summary_lines = []
    t0 = time.time()
    for sid in ("lunar_golf", "ice_bank"):
        print(f"== run_compare({sid})")
        try:
            b = pipeline.run_compare(sid, reuse_cards=not args.fresh_cards, progress=_progress)
            summary_lines.append(f"{sid:<14} vanilla {_fmt(b.vanilla)}\n{'':<14} transpl {_fmt(b.transplanted)}"
                                 f"\n{'':<14} pair: {b.pair_id or '—'} — {b.pair_note}")
        except Exception as exc:
            logging.exception("run_compare(%s) failed", sid)
            summary_lines.append(f"{sid:<14} FAILED: {exc}")
    print("== run_mystery_chain()")
    try:
        m = pipeline.run_mystery_chain(progress=_progress)
        g = m.probe_card.params.get("g_mps2") if m.probe_card else None
        summary_lines.append(f"{'mystery_dome':<14} probe g={'—' if g is None else f'{g:.2f}'} m/s²"
                             f"\n{'':<14} blind   {_fmt(m.vanilla)}\n{'':<14} chained {_fmt(m.transplanted)}"
                             f"\n{'':<14} pair: {m.pair_id or '—'} — {m.pair_note}")
    except Exception as exc:
        logging.exception("run_mystery_chain failed")
        summary_lines.append(f"mystery_dome   FAILED: {exc}")

    bench = None
    if not args.skip_benchmark:
        print("== benchmark")
        try:
            bench = benchmark.run_benchmark(progress=_progress, seeds_per_scenario=args.seeds_per_scenario)
        except Exception as exc:
            logging.exception("benchmark failed")
            summary_lines.append(f"benchmark      FAILED: {exc}")

    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    print("\n".join(summary_lines))
    if bench is not None:
        print()
        print(benchmark.format_table(bench))
    print(f"\nDone in {time.time() - t0:.1f}s. Start the UI: python -m uvicorn backend.server:app --port 8000")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    sys.exit(main())
