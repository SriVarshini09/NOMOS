"""Manual tracking fixes for cached runs: click-to-calibrate and click-the-ball colour picking.

Real PAN 2 clips are messier than the mock: the flagstick may not be found automatically, or the
ball may be rendered a slightly different orange. Instead of an INCONCLUSIVE on stage, the presenter
clicks two points of known length (scale) or clicks the ball (colour), and this module re-audits the
cached clip with those overrides — no re-generation needed.

Per-run overrides live in data/runs/<run_id>/overrides.json; the first time a run is re-audited its
original audit is kept as audit_original.json. A picked ball colour can also become the default for
all future runs (data/tracking_defaults.json), because the next PAN 2 clips will use the same ball.

Everything is re-measured from pixels; overrides change only the scale or the colour mask, never
the result directly.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

from . import config
from .schemas import (
    CalibrationSpec,
    CompareBundle,
    MysteryBundle,
    PhysicsCard,
    RolloutAudit,
    VideoResult,
)

log = logging.getLogger(__name__)

TARGET_ROLES = ("vanilla", "transplanted")
PROBE_ROLES = {"probe_a": "A", "probe_b": "B", "probe": "B"}
CARD_FOR_PROBE = {"probe_a": "card_a", "probe_b": "card_b", "probe": "probe_card"}


class TuningError(ValueError):
    """User-facing problem (bad click, unknown run)."""


# --------------------------------------------------------------- files
def _defaults_path() -> Path:
    return Path(config.DATA_DIR) / "tracking_defaults.json"


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except Exception:
        return None


def _write(path: Path, data: Any) -> None:
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def tracking_defaults() -> dict:
    """{'hsv_lo': [...], 'hsv_hi': [...], ...} picked for all future runs, or {}."""
    return _read(_defaults_path()) or {}


def default_hsv() -> tuple[Optional[tuple], Optional[tuple]]:
    d = tracking_defaults()
    lo, hi = d.get("hsv_lo"), d.get("hsv_hi")
    return (tuple(lo), tuple(hi)) if lo and hi else (None, None)


def clear_tracking_defaults() -> None:
    p = _defaults_path()
    if p.exists():
        p.unlink()


def _run_dir(run_id: str) -> Path:
    if not run_id or any(c in run_id for c in "/\\") or ".." in run_id:
        raise TuningError("bad run id")
    d = Path(config.RUNS_DIR) / run_id
    if not (d / "output.mp4").is_file():
        raise TuningError(f"run {run_id} not found")
    return d


def load_overrides(run_id: str) -> dict:
    return _read(_run_dir(run_id) / "overrides.json") or {}


# --------------------------------------------------------------- reconstruction
def _video_from_run(run_id: str) -> VideoResult:
    d = _run_dir(run_id)
    req = _read(d / "request.json") or {}
    # mock writes {"input": {...}}; the Reactor client writes {"payload": {"model", "input": {...}}}
    inp = req.get("input") if isinstance(req.get("input"), dict) else (req.get("payload") or {}).get("input")
    inp = inp if isinstance(inp, dict) else {}
    result = _read(d / "result.json") or {}
    try:
        from .pan2_client import parse_result_json

        caption, rewrite = parse_result_json(result)
    except Exception:
        caption, rewrite = "", "unknown"
    audit = _read(d / "audit_original.json") or _read(d / "audit.json") or {}
    return VideoResult(
        run_id=run_id, run_dir=str(d), video_path=str(d / "output.mp4"),
        last_frame_path=str(d / "last_frame.png"), result_json_path=str(d / "result.json"),
        prompt=inp.get("prompt") or audit.get("prompt", ""), seed=int(inp.get("seed", audit.get("seed", 1000))),
        seconds=int(inp.get("seconds", 5)), starting_image=inp.get("starting_frame"),
        backend=req.get("backend") or audit.get("backend") or "mock", caption=caption, rewrite_status=rewrite,
        fps=float(audit.get("fps", 24.0)), width=int(audit.get("width", 1248)), height=int(audit.get("height", 704)),
        n_frames=int(audit.get("n_frames", 121)), label=req.get("label", ""), created_at=req.get("created_at", ""))


def _bundle_files_with(run_id: str) -> list[tuple[Path, dict, str]]:
    """Every saved bundle JSON that references run_id, with the role it plays there."""
    out = []
    for p in sorted(Path(config.BUNDLES_DIR).glob("*/*.json")):
        data = _read(p)
        if not data:
            continue
        for role in TARGET_ROLES + tuple(PROBE_ROLES):
            a = data.get(role)
            if isinstance(a, dict) and a.get("run_id") == run_id:
                out.append((p, data, role))
                break
    return out


def _context(run_id: str) -> dict:
    """Everything needed to re-audit the run the same way the pipeline did."""
    from . import pipeline

    refs = _bundle_files_with(run_id)
    latest = [r for r in refs if r[0].name == "latest.json"]
    path, bundle, role = (latest or refs or [(None, None, None)])[0]
    ctx: dict = {"role": role, "bundle": bundle, "refs": refs}
    audit = _read(_run_dir(run_id) / "audit.json") or {}
    ctx["audit"] = audit
    if bundle is None:
        spec, window = _spec_for_scene(audit.get("prompt", ""))
        ctx.update(kind="loose", law_type=audit.get("law_type", "gravity"),
                   primary=audit.get("primary_param", "g_mps2"),
                   expected=audit.get("expected_params", {}),
                   view=spec.view if spec else _guess_view(run_id, audit),
                   window=window, base_cal=spec)
        return ctx
    scenario = pipeline.get_scenario(bundle["scenario_id"])
    ctx["scenario"] = scenario
    if role in PROBE_ROLES:
        src = next(s for s in scenario.sources if s.key == PROBE_ROLES[role])
        ctx.update(kind="probe", source=src, law_type=src.law_type, primary=src.primary_param,
                   expected=dict(src.reference_params), view=src.calibration.view,
                   window=src.analysis_window_s, base_cal=src.calibration)
    else:
        tgt = scenario.target
        base = tgt.calibration
        if bundle.get("kind") == "mystery" and (bundle.get("probe_card") or {}).get("px_per_meter"):
            base = CalibrationSpec(method="fixed", px_per_meter_hint=bundle["probe_card"]["px_per_meter"],
                                   view="side", label="fixed (probe camera)")
        composed = bundle.get("composed") or {}
        ctx.update(kind="target", law_type=tgt.law_type, primary=tgt.primary_param,
                   expected=composed.get("expected_params") or audit.get("expected_params", {}),
                   view=base.view, window=tgt.analysis_window_s, base_cal=base)
    return ctx


def _spec_for_scene(prompt: str):
    """Runs outside any bundle (benchmark rows, ad-hoc): use the calibration of the scenario
    source/target that renders the same scene. (None, None) if nothing matches."""
    try:
        from .prompt_hints import detect_scene
        from .scenarios import list_scenarios

        scene = detect_scene(prompt or "")
        for sc in list_scenarios():
            for src in sc.sources:
                if src.scene == scene:
                    return src.calibration, src.analysis_window_s
            if sc.target.scene == scene and sc.target.calibration.method != "fixed":
                return sc.target.calibration, sc.target.analysis_window_s
            if sc.target.scene == scene:
                return sc.target.calibration, sc.target.analysis_window_s
    except Exception:
        pass
    return None, None


def _guess_view(run_id: str, audit: dict) -> str:
    try:
        from .prompt_hints import detect_scene
        from .scene_constants import SCENES

        scene = detect_scene(audit.get("prompt", ""))
        return SCENES.get(scene or "", {}).get("view", "side")
    except Exception:
        return "side"


def _calibration(ctx: dict, ov: dict) -> CalibrationSpec:
    view = ctx["view"]
    if ov.get("px_per_meter"):
        return CalibrationSpec(method="fixed", px_per_meter_hint=float(ov["px_per_meter"]), view=view,
                               label=ov.get("calib_label") or "manual")
    base = ctx.get("base_cal")
    if base is not None:
        if base.method == "fixed" and not base.px_per_meter_hint and ctx["audit"].get("px_per_meter"):
            return base.model_copy(update={"px_per_meter_hint": ctx["audit"]["px_per_meter"]})
        return base
    ppm = ctx["audit"].get("px_per_meter")
    if ppm:
        return CalibrationSpec(method="fixed", px_per_meter_hint=float(ppm), view=view,
                               label=ctx["audit"].get("calibration_method") or "fixed")
    raise TuningError("this run has no calibration on record — click two points of known length first")


# --------------------------------------------------------------- re-audit
def reaudit(run_id: str) -> dict:
    """Re-measure a cached run with its overrides (and the default colour); patch bundles + pair.

    Returns {"audit", "card", "bundle", "overrides", "role", "scenario_id"}.
    """
    from . import pipeline, tracker

    d = _run_dir(run_id)
    ov = load_overrides(run_id)
    ctx = _context(run_id)
    video = _video_from_run(run_id)
    lo, hi = (tuple(ov["hsv_lo"]), tuple(ov["hsv_hi"])) if ov.get("hsv_lo") else default_hsv()
    cal = _calibration(ctx, ov)
    label = ctx["audit"].get("label") or video.label
    if not (d / "audit_original.json").exists() and (d / "audit.json").exists():
        (d / "audit_original.json").write_text((d / "audit.json").read_text(encoding="utf-8"), encoding="utf-8")

    card: Optional[PhysicsCard] = None
    if ctx["kind"] == "probe":
        src = ctx["source"].model_copy(update={"calibration": cal})
        scenario_id = ctx["bundle"]["scenario_id"]
        card, audit = tracker.extract_card(video, src, card_id=config.new_id(f"card-{scenario_id}-{src.key}"),
                                           scenario_id=scenario_id, hsv_lo=lo, hsv_hi=hi)
        if card is not None:
            card = card.model_copy(update={"notes": card.notes + " · manual fix"})
            pipeline._save_card(card, scenario_id, src.key)
    else:
        audit = tracker.audit_rollout(video, ctx["expected"], ctx["law_type"], ctx["primary"], cal, label=label,
                                      analysis_window_s=ctx["window"], hsv_lo=lo, hsv_hi=hi)
    _write(d / "audit.json", audit)

    bundle_out = None
    for path, data, role in ctx["refs"]:
        patched = _patch_bundle(data, role, audit, card)
        _write(path, patched)
        if path.name == "latest.json":
            bundle_out = patched
    return {"audit": audit.model_dump(mode="json"), "card": card.model_dump(mode="json") if card else None,
            "bundle": bundle_out, "overrides": ov, "role": ctx["role"],
            "scenario_id": (ctx["bundle"] or {}).get("scenario_id")}


def _patch_bundle(data: dict, role: str, audit: RolloutAudit, card: Optional[PhysicsCard]) -> dict:
    from . import pipeline

    data = dict(data)
    data[role] = audit.model_dump(mode="json")
    if role in CARD_FOR_PROBE and card is not None:
        data[CARD_FOR_PROBE[role]] = card.model_dump(mode="json")
        note = "Probe re-measured with a manual fix — press Run Live to recompose with the new card."
        data["pair_note"] = note if not data.get("pair_note") else f"{data['pair_note']} · {note}"
    if role in TARGET_ROLES:
        model = MysteryBundle if data.get("kind") == "mystery" else CompareBundle
        b = model.model_validate(data)
        if data.get("kind") == "mystery":
            cards = [b.strike_card, b.probe_card]
            start = (b.chain or {}).get("last_frame_url")
        else:
            cards = [b.card_a, b.card_b]
            start = None
        errors: list[str] = []
        pipeline._finish_pair(b, b.scenario_id, cards, b.composed, start, b.seed, b.backend, errors, None)
        data = b.model_dump(mode="json")
    return data


# --------------------------------------------------------------- user actions
def calibrate_points(run_id: str, p1: list[float], p2: list[float], length_m: float) -> dict:
    """Set px/m from two clicked points (video pixels) that are length_m apart, then re-audit."""
    try:
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        length_m = float(length_m)
    except Exception:
        raise TuningError("need p1=[x,y], p2=[x,y] and length_m")
    if not (length_m > 0 and math.isfinite(length_m)):
        raise TuningError("length_m must be a positive number of meters")
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 10:
        raise TuningError(f"the two points are only {dist:.1f} px apart — click both ends of the reference")
    ppm = dist / length_m
    d = _run_dir(run_id)
    ov = load_overrides(run_id)
    ov.update(px_per_meter=round(ppm, 3), calib_points=[[x1, y1], [x2, y2]], calib_length_m=length_m,
              calib_label=f"manual 2-point ({length_m:g} m = {dist:.0f} px)", updated_at=config.now_iso())
    _write(d / "overrides.json", ov)
    out = reaudit(run_id)
    out["px_per_meter"] = round(ppm, 3)
    return out


def pick_ball_color(run_id: str, t_s: float, x: float, y: float, apply_to_future: bool = True) -> dict:
    """Sample the ball colour where the user clicked, then re-audit with that HSV range."""
    from . import tracker

    d = _run_dir(run_id)
    lo, hi, info = tracker.sample_ball_hsv(str(d / "output.mp4"), float(t_s), float(x), float(y))
    if lo is None:
        raise TuningError(info.get("error", "could not sample the ball colour"))
    ov = load_overrides(run_id)
    ov.update(hsv_lo=list(lo), hsv_hi=list(hi), color_sample=info, updated_at=config.now_iso())
    _write(d / "overrides.json", ov)
    if apply_to_future:
        _write(_defaults_path(), {"hsv_lo": list(lo), "hsv_hi": list(hi), "picked_from_run": run_id,
                                  "sample": info, "updated_at": config.now_iso()})
    out = reaudit(run_id)
    out["hsv"] = {"lo": list(lo), "hi": list(hi), **info, "applies_to_future_runs": apply_to_future}
    return out


def reset_overrides(run_id: str) -> dict:
    """Drop this run's manual fixes and re-audit with the pipeline's original settings."""
    d = _run_dir(run_id)
    p = d / "overrides.json"
    if p.exists():
        p.unlink()
    return reaudit(run_id)
