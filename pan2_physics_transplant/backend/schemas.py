"""Pydantic models shared by every module and by the frontend (via JSON).

Owned by the integrator. Agents import from here; they do not edit it.
All JSON the API returns is `model.model_dump(mode="json")` of one of these.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

LawType = Literal["gravity", "friction", "strike_bounce"]
AuditStatus = Literal["VERIFIED", "VIOLATION", "INCONCLUSIVE"]
FaultSource = Literal["NONE", "CONCEPTUAL_LLM", "PERCEPTUAL_MMDIT", "TRACKING"]
BackendName = Literal["mock", "reactor"]
View = Literal["side", "top"]


# ----------------------------------------------------------------- scenarios
class CalibrationSpec(BaseModel):
    """How the tracker converts pixels to meters for one clip.

    flagstick   : detect a bright, thin, vertical stick in frame 0; px_per_meter = stick_px / ref_m
    drop_height : px_per_meter = (y_contact_px - y_release_px) / ref_m, using the ball CENTER from
                  the stationary pre-release frames to the first ground contact (ref_m = center travel)
    fixed       : px_per_meter = px_per_meter_hint (scale bar in frame, or inherited from a probe)
    ball_size   : px_per_meter = median ball diameter in px / ball_diameter_m
    For flagstick/drop_height, px_per_meter_hint is a fallback ONLY if allow_hint_fallback is True.
    ball_diameter_m : if set and the primary method fails, px_per_meter = ball diameter in px / this
                  (real PAN 2 clips often toss instead of drop, or omit the flagstick; the prompt states
                  the ball size, so the ball itself is the scale reference). Tried before the hint.
    """
    method: Literal["flagstick", "drop_height", "fixed", "ball_size"]
    ref_m: Optional[float] = None
    px_per_meter_hint: Optional[float] = None
    allow_hint_fallback: bool = False
    view: View = "side"
    label: Optional[str] = None     # display name for a fixed calibration, e.g. "manual (2-point, 2.00 m)"
    ball_diameter_m: Optional[float] = None  # ball-size fallback scale (see docstring)


class SourceSpec(BaseModel):
    key: Literal["A", "B"]
    label: str                      # "Earth Golf"
    world: str                      # "earth" | "moon" | "ice" | "dome"
    scene: str                      # key into scene_constants.SCENES (mock render id)
    prompt: str
    law_type: LawType
    card_name: str                  # "Strike & Bounce Card"
    calibration: CalibrationSpec
    reference_params: dict[str, float] = Field(default_factory=dict)  # textbook values for the probe audit
    primary_param: str              # param the probe audit scores, e.g. "g_mps2"
    analysis_window_s: Optional[tuple[float, float]] = None
    starting_image: Optional[str] = None   # real photo for frame 0 of the probe (under data/start_images/)
    # Used instead of prompt/calibration when a LIVE probe starts from starting_image: the photo fixes the
    # scene (e.g. the ball is held at waist height, not 1.5 m), so the script and the scale must match it.
    photo_prompt: Optional[str] = None
    photo_calibration: Optional[CalibrationSpec] = None


class TargetSpec(BaseModel):
    world: str
    scene: str
    title: str                      # "Golf on the Moon"
    vanilla_prompt: str
    law_type: LawType               # law used to VERIFY the target clip
    primary_param: str              # "g_mps2" | "decel_mps2"
    calibration: CalibrationSpec
    analysis_window_s: Optional[tuple[float, float]] = None
    composer_kind: Literal["lunar_golf", "ice_bank", "dome_shot"]
    constraints: dict[str, Any] = Field(default_factory=dict)
    # Live photo mode: both rollouts start from this real photo (same frame, same seed). The photo fixes the
    # framing, so the vanilla prompt, the scale and the composer's range/wording come from these instead.
    photo_starting_image: Optional[str] = None
    photo_vanilla_prompt: Optional[str] = None
    photo_calibration: Optional[CalibrationSpec] = None
    photo_constraints: dict[str, Any] = Field(default_factory=dict)


class Scenario(BaseModel):
    id: str                         # "lunar_golf" | "ice_bank" | "mystery_dome"
    title: str
    kind: Literal["compare", "mystery"]
    tagline: str
    description: str
    sources: list[SourceSpec]
    target: TargetSpec
    starting_image: Optional[str] = None   # optional path under data/start_images/
    default_seed: int = 1000
    unknown_physics: bool = False
    benchmark_seeds: list[int] = Field(default_factory=lambda: [1000])


# ------------------------------------------------------------------- results
class PhysicsCard(BaseModel):
    id: str
    name: str
    source_world: str
    law_type: LawType
    params: dict[str, float]
    confidence_r2: float
    px_per_meter: float
    frozen: bool = True
    scenario_id: Optional[str] = None
    source_key: Optional[str] = None
    source_run_id: Optional[str] = None
    calibration_method: str = ""
    notes: str = ""
    created_at: str = ""


class VideoResult(BaseModel):
    run_id: str
    run_dir: str
    video_path: str
    last_frame_path: str
    result_json_path: str
    prompt: str
    seed: int
    seconds: int
    starting_image: Optional[str] = None
    backend: BackendName
    generation_id: Optional[str] = None
    caption: str = ""               # PAN 2's LLM timed script (data.clip.caption)
    rewrite_status: str = "unknown"  # "ok" | "fallback_raw" | "unknown"
    fps: float = 24.0
    width: int = 1248
    height: int = 704
    n_frames: int = 121
    label: str = ""
    created_at: str = ""


class RolloutAudit(BaseModel):
    run_id: str
    label: str = ""
    backend: str = "mock"
    seed: int = 1000
    clip_url: str
    last_frame_url: str = ""
    prompt: str
    llm_caption: str = ""
    rewrite_status: str = "unknown"
    law_type: LawType
    primary_param: str
    measured_params: dict[str, float] = Field(default_factory=dict)
    expected_params: dict[str, float] = Field(default_factory=dict)
    physics_error_pct: Optional[float] = None
    status: AuditStatus
    fault_source: FaultSource = "NONE"
    earth_prior_drift: bool = False
    first_violation_frame: Optional[int] = None
    first_violation_s: Optional[float] = None
    violation_reason: str = ""
    detection_ratio: float = 0.0
    fit_r2: Optional[float] = None
    px_per_meter: Optional[float] = None
    calibration_method: str = ""
    fps: float = 24.0
    n_frames: int = 0
    width: int = 1248
    height: int = 704
    tracked_xy: list[list[float]] = Field(default_factory=list)   # [[t_s, x_px, y_px], ...]
    expected_xy: list[list[float]] = Field(default_factory=list)  # predicted path under expected law
    created_at: str = ""
    # probe card gating: "accepted" | "rejected: <why>" | None (not a gated probe)
    card_gate: Optional[str] = None
    rejected_sample_url: Optional[str] = None     # PAN-3 rejected-sample download, when one was written
    starting_image_url: Optional[str] = None      # real-photo frame 0, when the clip started from one
    # training-grade quality gate: can this clip's measurement be trusted as a PAN-3 training label?
    track_method: str = "color"                   # "color" | "motion"
    training_grade: Optional[bool] = None         # None = not checked (older audits)
    quality_issues: list[str] = Field(default_factory=list)


class ComposedScript(BaseModel):
    scenario_id: str
    target_world: str
    prompt: str                     # the grounded, time-stamped PAN 2 prompt
    card_ids: list[str]
    law_type: LawType
    primary_param: str
    params: dict[str, float]        # everything the plan uses (g, v, angle, e, decel, swing_scale...)
    expected_params: dict[str, float]  # what the verifier should measure in the target clip
    timeline: dict[str, float]      # launch_s, apex_time_s, apex_height_m, landing_time_s, ...
    derivation: list[str] = Field(default_factory=list)  # human-readable math, shown in UI


class PAN3PreferencePair(BaseModel):
    pair_id: str
    created_at: str
    scenario_id: str
    backend: str
    starting_image: Optional[str] = None
    composed_cards: list[PhysicsCard]
    seed: int
    vanilla_prompt: str
    grounded_prompt: str
    rejected_clip: str
    verified_clip: str
    rejected_run_id: str
    verified_run_id: str
    rejected_status: AuditStatus
    verified_status: AuditStatus
    violation_timestamp_s: Optional[float] = None
    measured_vs_expected: dict[str, Any] = Field(default_factory=dict)
    conditioning_note: str = (
        "Condition on (starting_image, vanilla_prompt). chosen=verified_clip, rejected=rejected_clip."
    )


class CompareBundle(BaseModel):
    kind: Literal["compare"] = "compare"
    bundle_id: str
    scenario_id: str
    backend: str
    created_at: str
    seed: int
    card_a: Optional[PhysicsCard] = None
    card_b: Optional[PhysicsCard] = None
    probe_a: Optional[RolloutAudit] = None
    probe_b: Optional[RolloutAudit] = None
    composed: Optional[ComposedScript] = None
    vanilla: Optional[RolloutAudit] = None
    transplanted: Optional[RolloutAudit] = None
    pair_id: Optional[str] = None
    pair_exportable: bool = False
    pair_note: str = ""
    reference_keys: list[str] = Field(default_factory=list)   # sources grounded on a Verified Reference Card


class MysteryBundle(BaseModel):
    kind: Literal["mystery"] = "mystery"
    bundle_id: str
    scenario_id: str = "mystery_dome"
    backend: str
    created_at: str
    seed: int
    ambiguity: dict[str, str] = Field(default_factory=dict)  # {"status": "AMBIGUOUS — PROBE REQUIRED", "reason": ...}
    probe: Optional[RolloutAudit] = None
    probe_card: Optional[PhysicsCard] = None
    strike_card: Optional[PhysicsCard] = None
    composed: Optional[ComposedScript] = None
    vanilla: Optional[RolloutAudit] = None        # blind shot, no probe
    transplanted: Optional[RolloutAudit] = None   # chained shot from probe's last_frame.png
    chain: dict[str, Any] = Field(default_factory=dict)  # {source_run_id, last_frame_url, starting_frame_uploaded}
    pair_id: Optional[str] = None
    pair_exportable: bool = False
    pair_note: str = ""


class JobStep(BaseModel):
    name: str
    status: Literal["pending", "running", "done", "error"] = "pending"
    detail: str = ""


class JobState(BaseModel):
    job_id: str
    kind: str                        # "probe" | "compare" | "mystery" | "benchmark"
    status: Literal["running", "done", "error"] = "running"
    steps: list[JobStep] = Field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = ""


class BenchmarkRow(BaseModel):
    scenario_id: str
    seed: int
    arm: Literal["vanilla", "transplanted"]
    run_id: str
    status: AuditStatus
    fault_source: FaultSource
    primary_param: str
    measured: Optional[float] = None
    expected: Optional[float] = None
    physics_error_pct: Optional[float] = None


class BenchmarkArm(BaseModel):
    n: int
    pct_verified: float
    pct_violation: float
    pct_inconclusive: float
    mean_error_pct: Optional[float]  # over non-INCONCLUSIVE rows only


class BenchmarkSummary(BaseModel):
    created_at: str
    backend: str
    note: str = ""
    arms: dict[str, BenchmarkArm]   # keys "vanilla", "transplanted"
    rows: list[BenchmarkRow]
