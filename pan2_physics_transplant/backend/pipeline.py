"""Orchestration: probe -> Physics Card -> compose -> render (vanilla vs transplanted) -> verify -> pair.

Owned by Agent 4. Every path is read from `config.X` at CALL time (tests redirect them).
tracker / composer / scenarios are resolved lazily through `_tracker()`, `_composer()`, `_scenarios()`
so this module imports even while those are being written, and tests can swap them for fakes.
"""
from __future__ import annotations

import importlib
import json
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from . import config
from .scene_constants import VERIFY_TOLERANCE_PCT
from .schemas import (
    CalibrationSpec,
    ComposedScript,
    CompareBundle,
    MysteryBundle,
    PAN3PreferencePair,
    PhysicsCard,
    RolloutAudit,
    Scenario,
    VideoResult,
)

log = logging.getLogger("pipeline")

Progress = Optional[Callable[..., None]]

MYSTERY_ID = "mystery_dome"
AMBIGUITY = {
    "status": "AMBIGUOUS — PROBE REQUIRED",
    "reason": "Scene tagged unknown_physics: no sky, horizon or floor cues; no verified Physics Card for this world.",
}

# Step names shown in the UI (server pre-registers these; unknown names are appended on the fly).
STEP_COMPOSE = "Compose law"
STEP_RENDER = "Render vanilla + transplanted"
STEP_VERIFY = "Verify physics"
STEP_EXPORT = "Export pair"


# --------------------------------------------------------------- lazy deps
def _tracker():
    return importlib.import_module("backend.tracker")


def _composer():
    return importlib.import_module("backend.composer")


def _scenarios():
    return importlib.import_module("backend.scenarios")


def get_scenario(scenario_id: str) -> Scenario:
    return _scenarios().get_scenario(scenario_id)


def list_scenarios() -> list[Scenario]:
    return list(_scenarios().list_scenarios())


# --------------------------------------------------------------- helpers
def _emit(progress: Progress, step: str, status: str, detail: str = "") -> None:
    if progress is None:
        return
    try:
        progress(step, status, detail)
    except Exception:  # a broken progress sink must never kill a run
        log.exception("progress callback failed")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _source(scenario: Scenario, key: str):
    for s in scenario.sources:
        if s.key == key:
            return s
    raise KeyError(f"scenario {scenario.id!r} has no source {key!r}")


def _client_backend(client) -> str:
    return getattr(client, "name", None) or config.backend_name()


def _default_hsv():
    """Ball colour picked in the UI for all future runs (None, None = built-in neon orange)."""
    try:
        from .tuning import default_hsv

        return default_hsv()
    except Exception:
        return None, None


def _hsv_kwargs() -> dict:
    """Pass a picked ball colour to the tracker only when one exists (keeps the default call unchanged)."""
    lo, hi = _default_hsv()
    return {"hsv_lo": lo, "hsv_hi": hi} if lo and hi else {}


def _track_kwargs(backend: Optional[str]) -> dict:
    """Live PAN 2 clips may show a natural ball (white golf ball) no colour band isolates: let the tracker fall
    back to motion. Mock clips always render the neon ball, so they keep the exact colour tracker."""
    kw = _hsv_kwargs()
    if backend == "reactor" and "hsv_lo" not in kw:
        kw["track_mode"] = "auto"
    return kw


def _write_audit(video: VideoResult, audit: RolloutAudit) -> None:
    _write_json(Path(video.run_dir) / "audit.json", audit)


def step_probe(key: str, label: str) -> str:
    return f"Probe {key}: {label}"


def step_extract(card_name: str) -> str:
    return f"Extract {card_name}"


def compare_step_names(scenario: Scenario) -> list[str]:
    names = []
    for src in scenario.sources:
        names += [step_probe(src.key, src.label), step_extract(src.card_name)]
    return names + [STEP_COMPOSE, STEP_RENDER, STEP_VERIFY, STEP_EXPORT]


def mystery_step_names(scenario: Scenario) -> list[str]:
    a, b = _source(scenario, "A"), _source(scenario, "B")
    return ["Detect ambiguity", step_probe("B", b.label), step_extract(b.card_name),
            step_extract(a.card_name), STEP_COMPOSE, "Render blind + chained shot", STEP_VERIFY, STEP_EXPORT]


def probe_step_names(scenario: Scenario, key: str) -> list[str]:
    src = _source(scenario, key)
    return [step_probe(key, src.label), step_extract(src.card_name)]


def resolve_starting_image(scenario: Scenario) -> Optional[str]:
    """scenario.starting_image if that file exists under data/start_images (or as given), else None."""
    return _resolve_image(scenario.starting_image)


def photo_meta(image_path: Optional[str]) -> dict:
    """Sidecar facts about a real starting photo (<image>.json, written by scripts/make_start_frame.py):
    px_per_meter at the subject's depth in frame 0, ball diameter, ball position, provenance."""
    if not image_path:
        return {}
    return _read_json(Path(image_path).with_suffix(".json")) or {}


def _photo_calibration(meta: dict, fallback: Optional[CalibrationSpec], view: str = "side") -> Optional[CalibrationSpec]:
    """Known frame-0 scale beats auto-detecting a flagstick in a real photo; ball size is the backup."""
    ppm = meta.get("px_per_meter")
    if ppm:
        how = meta.get("px_per_meter_how", "")
        return CalibrationSpec(method="fixed", px_per_meter_hint=float(ppm), view=view,
                               ball_diameter_m=meta.get("ball_diameter_m"),
                               label=f"photo frame 0 ({float(ppm):.0f} px/m{', ' + how if how else ''})")
    if meta.get("ball_diameter_m"):
        return CalibrationSpec(method="ball_size", ball_diameter_m=float(meta["ball_diameter_m"]), view=view)
    return fallback


def effective_target(scenario: Scenario, backend: Optional[str]) -> tuple[Scenario, Optional[str]]:
    """(scenario, starting_image) for the vanilla + transplanted rollouts.

    Live runs with a real photo start BOTH arms from that same photo and use the photo's vanilla prompt, scale
    and composer constraints. The mock keeps the synthetic scenario (it renders its own scene).
    """
    t = scenario.target
    image = _resolve_image(t.photo_starting_image) if backend == "reactor" else None
    live_text = backend == "reactor" and image is None and t.photo_vanilla_prompt and not t.photo_starting_image
    if image is None and not live_text:
        return scenario, resolve_starting_image(scenario)
    if image is None:                         # live, text-only (natural scene, no painted start frame)
        cal = t.photo_calibration or t.calibration
    else:
        cal = _photo_calibration(photo_meta(image), t.photo_calibration or t.calibration, t.calibration.view)
    new_t = t.model_copy(update={
        "vanilla_prompt": t.photo_vanilla_prompt or t.vanilla_prompt,
        "calibration": cal,
        "constraints": {**t.constraints, **t.photo_constraints},
    })
    return scenario.model_copy(update={"target": new_t}), image


def effective_source(source, backend: Optional[str]):
    """(source, starting_image) actually used for a probe.

    A live (reactor) probe whose real photo exists starts from that photo and uses the photo's own prompt and
    calibration. The mock never does: it renders its own synthetic scene, so the original spec stays valid.
    """
    image = _resolve_image(source.starting_image) if backend == "reactor" else None
    if image is None:
        return source, None
    update = {}
    if source.photo_prompt:
        update["prompt"] = source.photo_prompt
    cal = _photo_calibration(photo_meta(image), source.photo_calibration, source.calibration.view)
    if cal is not None:
        update["calibration"] = cal
    return source.model_copy(update=update), image


def _resolve_image(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    raw = Path(name)
    for cand in (Path(config.START_IMAGES_DIR) / raw.name, raw, Path(config.ROOT) / raw):
        if cand.is_file():
            return str(cand)
    return None


# --------------------------------------------------------------- cards
def _latest_card_path(scenario_id: str, key: str) -> Path:
    return Path(config.CARDS_DIR) / f"latest_{scenario_id}_{key}.json"


def _load_card(path: Path) -> Optional[PhysicsCard]:
    data = _read_json(path)
    if not data:
        return None
    try:
        return PhysicsCard.model_validate(data)
    except Exception:
        return None


def _save_card(card: PhysicsCard, scenario_id: str, key: str) -> None:
    _write_json(Path(config.CARDS_DIR) / f"{card.id}.json", card)
    _write_json(_latest_card_path(scenario_id, key), card)


def _run_audit(run_id: Optional[str]) -> Optional[RolloutAudit]:
    if not run_id:
        return None
    data = _read_json(Path(config.RUNS_DIR) / run_id / "audit.json")
    if not data:
        return None
    try:
        return RolloutAudit.model_validate(data)
    except Exception:
        return None


def _card_backend(card: PhysicsCard) -> Optional[str]:
    audit = _run_audit(card.source_run_id)
    return audit.backend if audit else None


def load_probe_audit(card: Optional[PhysicsCard]) -> Optional[RolloutAudit]:
    """The audit.json of the run a (cached) card was extracted from, if still on disk."""
    return _run_audit(card.source_run_id) if card else None


def list_latest_cards() -> list[PhysicsCard]:
    out = []
    for p in sorted(Path(config.CARDS_DIR).glob("latest_*.json")):
        card = _load_card(p)
        if card:
            out.append(card)
    return out


# --------------------------------------------------------------- probe card gating
def gate_probe(source, audit: RolloutAudit) -> Optional[str]:
    """None = not gated (no known law, e.g. the Mystery Dome). Otherwise "accepted" or "rejected: why".

    A probe of a KNOWN world (the Moon is 1.62 m/s²) that misses its own textbook law by more than the
    verify tolerance would carry PAN 2's error into every downstream composition, so it is not a card.
    """
    ref = source.reference_params.get(source.primary_param) if source.reference_params else None
    if ref is None:
        return None
    if audit.status == "VERIFIED":
        return "accepted"
    if audit.status == "VIOLATION":
        got = audit.measured_params.get(source.primary_param)
        if got is None or not ref:
            return "rejected: violates the known law"
        signed = (got - ref) / ref * 100.0
        return (f"rejected: measured {source.primary_param} = {got:.2f} vs known {ref:.2f}"
                f" ({signed:+.0f}%, tolerance ±{VERIFY_TOLERANCE_PCT:.0f}%)")
    return None  # INCONCLUSIVE never yields a card anyway


def _rejected_path(run_id: str) -> Path:
    return Path(config.PAIRS_DIR) / f"pan3_rejected_{run_id}.json"


def build_rejected_sample(audit: RolloutAudit, scenario_id: Optional[str] = None, source_key: Optional[str] = None,
                          starting_image: Optional[str] = None) -> dict:
    """A PAN-3 negative example: this (frame, prompt) produced a clip that breaks the stated, known law."""
    p = audit.primary_param
    return {
        "type": "pan3_rejected_sample",
        "schema_version": 1,
        "run_id": audit.run_id,
        "scenario_id": scenario_id,
        "source_key": source_key,
        "backend": audit.backend,
        "seed": audit.seed,
        "condition": {"prompt": audit.prompt, "starting_image": starting_image},
        "rejected_clip": audit.clip_url,
        "pan2_caption": audit.llm_caption,
        "rewrite_status": audit.rewrite_status,
        "law": {"param": p, "expected": audit.expected_params.get(p), "measured": audit.measured_params.get(p),
                "error_pct": audit.physics_error_pct},
        "status": audit.status,
        "fault_source": audit.fault_source,
        "earth_prior_drift": audit.earth_prior_drift,
        "first_violation_s": audit.first_violation_s,
        "reason": audit.violation_reason,
        "calibration": audit.calibration_method,
        "fit_r2": audit.fit_r2,
        "created_at": config.now_iso(),
    }


def write_rejected_sample(audit: RolloutAudit, **kw) -> str:
    _write_json(_rejected_path(audit.run_id), build_rejected_sample(audit, **kw))
    return f"/api/export-rejected/{audit.run_id}"


def reference_card(scenario_id: str, key: str) -> PhysicsCard:
    """A Verified Reference Card: the source world's textbook law, not a measurement (e.g. Moon g = 1.62 m/s²).

    Used to ground a target shot when the live probe is too noisy to trust. A strike reference also carries a
    typical chip (6 m/s at 35°): the composer re-solves the launch speed for the target range anyway.
    """
    source = _source(get_scenario(scenario_id), key)
    if not source.reference_params:
        raise ValueError(f"{scenario_id} source {key} ({source.label}) has no known law to reference")
    params = dict(source.reference_params)
    if source.law_type == "strike_bounce":
        params.setdefault("launch_speed_mps", 6.0)
        params.setdefault("launch_angle_deg", 35.0)
    law = ", ".join(f"{k} = {v:g}" for k, v in source.reference_params.items())
    return PhysicsCard(
        id=f"ref-{scenario_id}-{key}", name=f"Verified Reference Card ({source.card_name})",
        source_world=source.world, law_type=source.law_type, params=params, confidence_r2=1.0,
        px_per_meter=0.0, scenario_id=scenario_id, source_key=key, source_run_id=None,
        calibration_method="reference (textbook value, not measured)",
        notes=f"Known {source.world} law ({law}); used instead of a live probe.", created_at=config.now_iso())


def keep_start_frame(video: VideoResult, start_image: Optional[str]) -> Optional[str]:
    """Copy the real-photo frame 0 into the run folder (the UI shows it next to the clip). Returns its URL."""
    if not start_image or not Path(start_image).is_file():
        return None
    dest = Path(video.run_dir) / "starting_frame.png"
    if not dest.exists():
        import shutil
        shutil.copyfile(start_image, dest)
    return f"/runs/{video.run_id}/starting_frame.png"


def list_live_audits() -> list[dict]:
    """Every live (reactor) clip with an audit on disk, newest first: the Real FastPAN2 Physics Audit."""
    out = []
    for path in Path(config.RUNS_DIR).glob("*/audit.json"):
        audit = _run_audit(path.parent.name)
        if audit is None or audit.backend != "reactor":
            continue
        req = _read_json(path.parent / "request.json") or {}
        label = req.get("label") or audit.label
        scenario_id, _, role = label.partition("-")
        exportable = audit.status == "VIOLATION" and audit.training_grade is not False
        out.append({"audit": audit.model_dump(mode="json"), "run_id": audit.run_id, "label": label,
                    "scenario_id": scenario_id if role else None,
                    "role": role or label,                       # probeA / probeB / vanilla / transplanted / ...
                    "created_at": req.get("created_at") or audit.created_at,
                    "starting_frame_composited": bool(req.get("starting_image")) and
                    "frame0" not in str(req.get("starting_image")),
                    "rejected_sample_url": f"/api/export-rejected/{audit.run_id}" if exportable else None})
    out.sort(key=lambda d: d["run_id"], reverse=True)
    return out


def run_source_probe(scenario_id: str, key: str, seed: int, client=None,
                     progress: Progress = None) -> tuple[Optional[PhysicsCard], RolloutAudit]:
    scenario = get_scenario(scenario_id)
    client = client or config.get_client()
    source, start_image = effective_source(_source(scenario, key), _client_backend(client))
    s_probe, s_extract = step_probe(key, source.label), step_extract(source.card_name)

    _emit(progress, s_probe, "running", f"rendering 5 s probe clip (seed {seed})")
    try:
        video = client.generate(source.prompt, 5, seed, starting_image=start_image,
                                label=f"{scenario_id}-probe{key}")
    except Exception as exc:
        _emit(progress, s_probe, "error", f"generation failed: {exc}")
        raise
    _emit(progress, s_probe, "done", video.run_id)

    _emit(progress, s_extract, "running", "tracking ball + fitting law")
    card, audit = _tracker().extract_card(
        video, source, card_id=config.new_id(f"card-{scenario_id}-{key}"), scenario_id=scenario_id,
        **_track_kwargs(video.backend))
    audit.starting_image_url = keep_start_frame(video, start_image)
    audit.card_gate = gate_probe(source, audit)
    if audit.card_gate and audit.card_gate.startswith("rejected"):
        card = None
        if audit.training_grade is not False:
            audit.rejected_sample_url = write_rejected_sample(audit, scenario_id=scenario_id, source_key=key,
                                                              starting_image=start_image)
    _write_audit(video, audit)
    if card is None and audit.card_gate and audit.card_gate.startswith("rejected"):
        _emit(progress, s_extract, "error", f"probe card {audit.card_gate} — use the Verified Reference Card "
                                            f"or export it as a PAN-3 rejected sample")
        return card, audit
    if card is not None:
        _save_card(card, scenario_id, key)
        _emit(progress, s_extract, "done", _card_summary(card))
    else:
        _emit(progress, s_extract, "error", f"probe {audit.status}: {audit.violation_reason or 'no card'}")
    return card, audit


def _card_summary(card: PhysicsCard) -> str:
    params = ", ".join(f"{k}={v:.3g}" for k, v in card.params.items())
    return f"{card.name}: {params} (R² {card.confidence_r2:.3f})"


def get_or_probe_card(scenario_id: str, key: str, seed: int, reuse: bool = True, client=None,
                      progress: Progress = None) -> tuple[Optional[PhysicsCard], Optional[RolloutAudit]]:
    """Reuse the latest card for (scenario, source) when allowed; otherwise run the probe."""
    if reuse:
        candidates = [_latest_card_path(scenario_id, key)]
        if scenario_id == MYSTERY_ID and key == "A":
            # Mystery source A is the identical Earth Golf spec as lunar_golf A: same law, same card.
            candidates.append(_latest_card_path("lunar_golf", "A"))
        want_backend = _client_backend(client) if client is not None else config.backend_name()
        for path in candidates:
            card = _load_card(path)
            if card is None:
                continue
            made_by = _card_backend(card)
            if made_by is not None and made_by != want_backend:
                continue  # never mix a synthetic card into a live run (or vice versa)
            try:
                src = _source(get_scenario(scenario_id), key)
                _emit(progress, step_probe(key, src.label), "done", f"cached card {card.id}")
                _emit(progress, step_extract(src.card_name), "done", _card_summary(card))
            except Exception:
                pass
            return card, None
    return run_source_probe(scenario_id, key, seed, client=client, progress=progress)


# --------------------------------------------------------------- render + verify
def _render_pair(client, scenario_id: str, vanilla_prompt: str, grounded_prompt: str, seed: int,
                 starting_image: Optional[str], labels: tuple[str, str]
                 ) -> tuple[Optional[VideoResult], Optional[VideoResult], list[str]]:
    """Generate vanilla + transplanted concurrently with the SAME seed and starting image."""
    errors: list[str] = []
    with ThreadPoolExecutor(2) as pool:
        fv = pool.submit(client.generate, vanilla_prompt, 5, seed, starting_image=starting_image,
                         label=f"{scenario_id}-{labels[0]}")
        ft = pool.submit(client.generate, grounded_prompt, 5, seed, starting_image=starting_image,
                         label=f"{scenario_id}-{labels[1]}")
        out = []
        for name, fut in ((labels[0], fv), (labels[1], ft)):
            try:
                out.append(fut.result())
            except Exception as exc:
                log.error("%s generation failed: %s\n%s", name, exc, traceback.format_exc(limit=3))
                errors.append(f"{name} generation failed: {exc}")
                out.append(None)
    return out[0], out[1], errors


def save_first_frame(video: VideoResult) -> Optional[str]:
    """Frame 0 of a clip as PNG in its run dir (frame0.png): the shared start frame for the other arm."""
    import cv2
    cap = cv2.VideoCapture(str(video.video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    out = Path(video.run_dir) / "frame0.png"
    cv2.imwrite(str(out), frame)
    return str(out)


def _render_chain(client, scenario_id: str, composed: ComposedScript, target, seed: int, errors: list[str],
                  progress: Progress) -> tuple[Optional[VideoResult], Optional[VideoResult],
                                               Optional[RolloutAudit], Optional[RolloutAudit], Optional[str]]:
    """Live text-only target: grounded clip first (from text); its own frame 0 then seeds the vanilla clip, so
    both arms start from the same in-distribution frame with the same seed. If the grounded clip does not
    verify, the vanilla clip is NOT rendered: no pair could come of it, so the credit is saved."""
    _emit(progress, STEP_RENDER, "running", f"grounded clip first (text only), seed {seed}")
    try:
        t_video = client.generate(composed.prompt, 5, seed, label=f"{scenario_id}-transplanted")
    except Exception as exc:
        errors.append(f"transplanted: {exc}")
        _emit(progress, STEP_RENDER, "error", str(exc))
        return None, None, None, None, None
    t_audit = _audit(t_video, composed, target, target.calibration, "Physics Transplant", errors)
    frame0 = save_first_frame(t_video)
    if t_audit is None or t_audit.status != "VERIFIED" or frame0 is None:
        why = f"{t_audit.status}: {t_audit.violation_reason}" if t_audit else "audit failed"
        errors.append(f"Grounded clip did not verify ({why}) — vanilla clip not rendered (credit saved)")
        _emit(progress, STEP_RENDER, "error", "grounded clip did not verify — vanilla skipped")
        return None, t_video, None, t_audit, frame0
    _emit(progress, STEP_RENDER, "running", f"vanilla clip from the grounded clip's frame 0, seed {seed}")
    try:
        v_video = client.generate(target.vanilla_prompt, 5, seed, starting_image=frame0,
                                  label=f"{scenario_id}-vanilla")
    except Exception as exc:
        errors.append(f"vanilla: {exc}")
        _emit(progress, STEP_RENDER, "error", str(exc))
        return None, t_video, None, t_audit, frame0
    v_audit = _audit(v_video, composed, target, target.calibration, "Vanilla PAN 2", errors)
    _emit(progress, STEP_RENDER, "done", f"{v_video.run_id} | {t_video.run_id} (shared frame 0)")
    return v_video, t_video, v_audit, t_audit, frame0


def _audit(video: Optional[VideoResult], composed: ComposedScript, target, calibration: CalibrationSpec,
           label: str, errors: list[str]) -> Optional[RolloutAudit]:
    if video is None:
        return None
    try:
        audit = _tracker().audit_rollout(
            video, composed.expected_params, target.law_type, target.primary_param, calibration,
            label=label, analysis_window_s=target.analysis_window_s, **_track_kwargs(video.backend))
    except Exception as exc:
        log.error("audit %s failed: %s\n%s", label, exc, traceback.format_exc(limit=3))
        errors.append(f"{label} audit failed: {exc}")
        return None
    _write_audit(video, audit)
    return audit


def _verify_detail(a: Optional[RolloutAudit]) -> str:
    if a is None:
        return "missing"
    m = a.measured_params.get(a.primary_param)
    err = f", err {a.physics_error_pct:.1f}%" if a.physics_error_pct is not None else ""
    meas = f"{a.primary_param}={m:.3g}" if m is not None else "no measurement"
    return f"{a.status} ({meas}{err})"


# --------------------------------------------------------------- pairs
def pair_verdict(vanilla: Optional[RolloutAudit], transplanted: Optional[RolloutAudit]) -> tuple[bool, str]:
    """(exportable, note). Exportable only for vanilla VIOLATION + transplanted VERIFIED."""
    if vanilla is None or transplanted is None:
        missing = [n for n, a in (("Vanilla", vanilla), ("Transplanted", transplanted)) if a is None]
        return False, f"{' and '.join(missing)} clip missing — not exported"
    v, t = vanilla.status, transplanted.status
    if v == "VIOLATION" and t == "VERIFIED":
        bad = [(n, a) for n, a in (("Vanilla", vanilla), ("Transplanted", transplanted)) if a.training_grade is False]
        if bad:
            n, a = bad[0]
            return False, (f"{n} clip is not training grade ({'; '.join(a.quality_issues[:2])}) — a label we "
                           f"cannot trust is not exported")
        return True, "Vanilla VIOLATION vs transplanted VERIFIED — preference pair exported"
    if v == "VERIFIED" and t == "VERIFIED":
        return False, "Both clips VERIFIED — nothing to correct"
    if t == "INCONCLUSIVE":
        return False, "Transplanted clip INCONCLUSIVE — not exported"
    if t == "VIOLATION":
        return False, "Transplanted clip also VIOLATION — transplant failed, not exported"
    if v == "INCONCLUSIVE":
        return False, "Vanilla clip INCONCLUSIVE — cannot prove a violation, not exported"
    return False, f"Vanilla {v} / transplanted {t} — not exported"


def build_pair(scenario_id: str, cards: list[PhysicsCard], composed: Optional[ComposedScript],
               vanilla_audit: Optional[RolloutAudit], transplanted_audit: Optional[RolloutAudit],
               starting_image: Optional[str], seed: int, backend: str) -> Optional[PAN3PreferencePair]:
    ok, _ = pair_verdict(vanilla_audit, transplanted_audit)
    if not ok or composed is None:
        return None
    v, t = vanilla_audit, transplanted_audit
    pp = composed.primary_param
    pair = PAN3PreferencePair(
        pair_id=config.new_id(f"pair-{scenario_id}"),
        created_at=config.now_iso(),
        scenario_id=scenario_id,
        backend=backend,
        starting_image=starting_image,
        composed_cards=[c for c in cards if c is not None],
        seed=seed,
        vanilla_prompt=v.prompt,
        grounded_prompt=composed.prompt,
        rejected_clip=v.clip_url,
        verified_clip=t.clip_url,
        rejected_run_id=v.run_id,
        verified_run_id=t.run_id,
        rejected_status=v.status,
        verified_status=t.status,
        violation_timestamp_s=v.first_violation_s,
        measured_vs_expected={
            "primary_param": pp,
            "expected": composed.expected_params.get(pp),
            "vanilla_measured": v.measured_params.get(pp),
            "transplanted_measured": t.measured_params.get(pp),
            "vanilla_error_pct": v.physics_error_pct,
            "transplanted_error_pct": t.physics_error_pct,
        },
    )
    _write_json(Path(config.PAIRS_DIR) / f"{pair.pair_id}.json", pair)
    return pair


def load_pair(pair_id: str) -> Optional[dict]:
    if not pair_id or any(c in pair_id for c in "/\\") or ".." in pair_id:
        return None
    return _read_json(Path(config.PAIRS_DIR) / f"{pair_id}.json")


# --------------------------------------------------------------- bundles
def _save_bundle(bundle) -> None:
    d = Path(config.BUNDLES_DIR) / bundle.scenario_id
    _write_json(d / f"{bundle.bundle_id}.json", bundle)
    _write_json(d / "latest.json", bundle)


def latest_bundle(scenario_id: str) -> Optional[dict]:
    if not scenario_id or any(c in scenario_id for c in "/\\") or ".." in scenario_id:
        return None
    return _read_json(Path(config.BUNDLES_DIR) / scenario_id / "latest.json")


def _finish_pair(bundle, scenario_id: str, cards, composed, starting_image, seed, backend,
                 errors: list[str], progress: Progress) -> None:
    ok, note = pair_verdict(bundle.vanilla, bundle.transplanted)
    pair = None
    if ok:
        try:
            pair = build_pair(scenario_id, cards, composed, bundle.vanilla, bundle.transplanted,
                              starting_image, seed, backend)
        except Exception as exc:
            log.exception("build_pair failed")
            errors.append(f"pair export failed: {exc}")
    bundle.pair_id = pair.pair_id if pair else None
    bundle.pair_exportable = pair is not None
    bundle.pair_note = "; ".join([note] + errors) if errors else note
    _emit(progress, STEP_EXPORT, "done" if pair else ("error" if errors else "done"),
          pair.pair_id if pair else note)


def run_compare(scenario_id: str, seed: int = 1000, reuse_cards: bool = True,
                progress: Progress = None, reference_cards: tuple[str, ...] | list[str] = ()) -> CompareBundle:
    client = config.get_client()
    backend = _client_backend(client)
    scenario, start = effective_target(get_scenario(scenario_id), backend)
    bundle = CompareBundle(bundle_id=config.new_id(f"bundle-{scenario_id}"), scenario_id=scenario_id,
                           backend=backend, created_at=config.now_iso(), seed=seed)
    errors: list[str] = []

    # 1) cards
    cards: dict[str, Optional[PhysicsCard]] = {}
    for key in ("A", "B"):
        if key in reference_cards:
            card = reference_card(scenario_id, key)
            cards[key] = card
            setattr(bundle, f"card_{key.lower()}", card)
            bundle.reference_keys.append(key)
            _emit(progress, step_probe(key, _source(scenario, key).label), "done", "Verified Reference Card (no probe)")
            _emit(progress, step_extract(_source(scenario, key).card_name), "done", _card_summary(card))
            continue
        try:
            card, audit = get_or_probe_card(scenario_id, key, seed, reuse=reuse_cards, client=client,
                                            progress=progress)
        except Exception as exc:
            log.error("probe %s failed: %s\n%s", key, exc, traceback.format_exc(limit=3))
            errors.append(f"Probe {key} failed: {exc}")
            card, audit = None, None
        cards[key] = card
        if audit is None:
            audit = load_probe_audit(card)
            if audit is not None and audit.card_gate is None:
                # cached before gating existed: gate it now, a known-world probe that missed its law is no card
                audit.card_gate = gate_probe(_source(scenario, key), audit)
                if audit.card_gate and audit.card_gate.startswith("rejected"):
                    cards[key] = card = None
        setattr(bundle, f"card_{key.lower()}", card)
        setattr(bundle, f"probe_{key.lower()}", audit)

    missing = [k for k in ("A", "B") if cards[k] is None]
    if missing:
        parts = []
        for k in missing:
            src = _source(scenario, k)
            pa = getattr(bundle, f"probe_{k.lower()}")
            why = f"{pa.status}: {pa.violation_reason}" if pa else "probe failed"
            parts.append(f"Probe {k} ({src.label}) produced no {src.card_name} [{why}]")
        bundle.pair_note = "; ".join(parts + errors) + " — cannot compose; nothing rendered."
        for s in (STEP_COMPOSE, STEP_RENDER, STEP_VERIFY, STEP_EXPORT):
            _emit(progress, s, "error", "skipped: missing Physics Card")
        _save_bundle(bundle)
        return bundle

    # 2) compose
    _emit(progress, STEP_COMPOSE, "running", "transplanting law into target scene")
    try:
        composed = _composer().compose(scenario, cards["A"], cards["B"])
    except Exception as exc:
        log.exception("compose failed")
        bundle.pair_note = f"Composer failed: {exc}"
        _emit(progress, STEP_COMPOSE, "error", str(exc))
        _save_bundle(bundle)
        return bundle
    bundle.composed = composed
    _emit(progress, STEP_COMPOSE, "done",
          ", ".join(f"{k}={v:.3g}" for k, v in composed.expected_params.items()))

    # 3) render vanilla + transplanted (same seed, same starting image)
    target = scenario.target
    chain = backend == "reactor" and start is None and bool(target.photo_vanilla_prompt) \
        and target.vanilla_prompt == target.photo_vanilla_prompt
    if chain:
        v_video, t_video, bundle.vanilla, bundle.transplanted, frame0 = _render_chain(
            client, scenario_id, composed, target, seed, errors, progress)
        if frame0:
            start = frame0
            if v_video is not None and bundle.vanilla is not None:
                bundle.vanilla.starting_image_url = keep_start_frame(v_video, frame0)
                _write_audit(v_video, bundle.vanilla)
        _emit(progress, STEP_VERIFY, "done",
              f"vanilla {_verify_detail(bundle.vanilla)} | transplanted {_verify_detail(bundle.transplanted)}")
    else:
        _emit(progress, STEP_RENDER, "running", f"2 rollouts in parallel, seed {seed}"
              + (f", both from {Path(start).name}" if start else ""))
        v_video, t_video, gen_err = _render_pair(client, scenario_id, target.vanilla_prompt, composed.prompt,
                                                 seed, start, ("vanilla", "transplanted"))
        errors += gen_err
        _emit(progress, STEP_RENDER, "error" if gen_err else "done",
              "; ".join(gen_err) or f"{v_video.run_id} | {t_video.run_id}")

    # 4) verify
    if not chain:
        _emit(progress, STEP_VERIFY, "running", "tracking + fitting both clips")
        bundle.vanilla = _audit(v_video, composed, target, target.calibration, "Vanilla PAN 2", errors)
        bundle.transplanted = _audit(t_video, composed, target, target.calibration, "Physics Transplant", errors)
    if start and backend == "reactor" and not chain:
        for vid, aud in ((v_video, bundle.vanilla), (t_video, bundle.transplanted)):
            if vid is not None and aud is not None:
                aud.starting_image_url = keep_start_frame(vid, start)
                _write_audit(vid, aud)
    if not chain:
        _emit(progress, STEP_VERIFY, "done",
              f"vanilla {_verify_detail(bundle.vanilla)} | transplanted {_verify_detail(bundle.transplanted)}")

    # 5) pair
    start_ref = str(Path(start).relative_to(config.ROOT)).replace("\\", "/") if start and _under(start, config.ROOT) else start
    _finish_pair(bundle, scenario_id, [cards["A"], cards["B"]], composed, start_ref, seed, backend, errors, progress)
    _save_bundle(bundle)
    return bundle


def _under(path: str, root) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def run_mystery_chain(seed: int = 1000, reuse_cards: bool = False,
                      progress: Progress = None) -> MysteryBundle:
    """Unknown world: probe it (drop), read the hidden gravity, then chain the shot from the probe's
    last frame with that law. reuse_cards=False by default: the fresh probe is the point."""
    scenario = get_scenario(MYSTERY_ID)
    client = config.get_client()
    backend = _client_backend(client)
    src_a, src_b = _source(scenario, "A"), _source(scenario, "B")
    bundle = MysteryBundle(bundle_id=config.new_id(f"bundle-{MYSTERY_ID}"), backend=backend,
                           created_at=config.now_iso(), seed=seed, ambiguity=dict(AMBIGUITY))
    errors: list[str] = []
    _emit(progress, "Detect ambiguity", "done", AMBIGUITY["status"])

    # 1) probe the world (dome drop)
    try:
        probe_card, probe_audit = get_or_probe_card(MYSTERY_ID, "B", seed, reuse=reuse_cards, client=client,
                                                    progress=progress)
    except Exception as exc:
        log.error("mystery probe failed: %s\n%s", exc, traceback.format_exc(limit=3))
        probe_card, probe_audit = None, None
        errors.append(f"Probe failed: {exc}")
    bundle.probe_card = probe_card
    bundle.probe = probe_audit or load_probe_audit(probe_card)

    # 2) strike card (Earth golf; cached is fine — same law as lunar_golf A)
    try:
        strike_card, _ = get_or_probe_card(MYSTERY_ID, "A", scenario.default_seed, reuse=True, client=client,
                                           progress=progress)
    except Exception as exc:
        log.error("strike probe failed: %s", exc)
        strike_card = None
        errors.append(f"Strike probe failed: {exc}")
    bundle.strike_card = strike_card

    def _abort(note: str) -> MysteryBundle:
        bundle.pair_note = "; ".join([note] + errors)
        for s in (STEP_COMPOSE, "Render blind + chained shot", STEP_VERIFY, STEP_EXPORT):
            _emit(progress, s, "error", "skipped")
        _save_bundle(bundle)
        return bundle

    if probe_card is None:
        why = f"{bundle.probe.status}: {bundle.probe.violation_reason}" if bundle.probe else "probe failed"
        return _abort(f"Probe produced no {src_b.card_name} [{why}] — world physics still unknown; refusing to compose.")
    if strike_card is None:
        return _abort(f"No {src_a.card_name} available — cannot compose.")

    probe_run = probe_card.source_run_id or (bundle.probe.run_id if bundle.probe else None)
    last_frame = Path(config.RUNS_DIR) / probe_run / "last_frame.png" if probe_run else None
    if last_frame is None or not last_frame.is_file():
        return _abort("Probe run's last_frame.png is missing — cannot chain clip 2.")

    # 3) same camera: inherit the probe's px/m
    calib = CalibrationSpec(method="fixed", px_per_meter_hint=probe_card.px_per_meter, view="side")
    target = scenario.target.model_copy(update={"calibration": calib})
    chained_scenario = scenario.model_copy(update={"target": target})

    _emit(progress, STEP_COMPOSE, "running", "Earth strike + probed dome gravity")
    try:
        composed = _composer().compose(chained_scenario, strike_card, probe_card)
    except Exception as exc:
        log.exception("compose failed")
        _emit(progress, STEP_COMPOSE, "error", str(exc))
        return _abort(f"Composer failed: {exc}")
    bundle.composed = composed
    _emit(progress, STEP_COMPOSE, "done",
          ", ".join(f"{k}={v:.3g}" for k, v in composed.expected_params.items()))

    # 4) chained clip 2 (+ blind vanilla), both from the probe's last frame, same seed
    bundle.chain = {
        "source_run_id": probe_run,
        "last_frame_url": config.run_url(probe_run, "last_frame.png"),
        "starting_frame_uploaded": True,
    }
    step_render = "Render blind + chained shot"
    _emit(progress, step_render, "running", f"starting frame = {probe_run}/last_frame.png")
    v_video, t_video, gen_err = _render_pair(client, MYSTERY_ID, target.vanilla_prompt, composed.prompt, seed,
                                             str(last_frame), ("blind", "chained"))
    errors += gen_err
    _emit(progress, step_render, "error" if gen_err else "done",
          "; ".join(gen_err) or f"{v_video.run_id} | {t_video.run_id}")

    _emit(progress, STEP_VERIFY, "running", f"fixed calibration {probe_card.px_per_meter:.1f} px/m (probe camera)")
    bundle.vanilla = _audit(v_video, composed, target, calib, "Blind shot (no probe)", errors)
    bundle.transplanted = _audit(t_video, composed, target, calib, "Chained shot (probed law)", errors)
    _emit(progress, STEP_VERIFY, "done",
          f"blind {_verify_detail(bundle.vanilla)} | chained {_verify_detail(bundle.transplanted)}")

    _finish_pair(bundle, MYSTERY_ID, [strike_card, probe_card], composed, bundle.chain["last_frame_url"], seed,
                 backend, errors, progress)
    _save_bundle(bundle)
    return bundle
