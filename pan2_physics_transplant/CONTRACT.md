# Build Contract — Physics Transplant Console

Every agent reads this first. Shared files are **read-only** for agents:
`backend/config.py`, `backend/schemas.py`, `backend/scene_constants.py`, `backend/prompt_hints.py`,
`backend/video_io.py`, `CONTRACT.md`. If you need a change there, do NOT edit — report it in your final message.

- Project root: `C:\Users\ptula\OneDrive\Desktop\NOMOS\pan2_physics_transplant` (Windows 11).
- Python: `C:\Users\ptula\OneDrive\Desktop\NOMOS\.venv\Scripts\python.exe` (3.12; numpy 2.5, opencv 5.1, fastapi, pydantic 2, httpx, uvicorn, pytest installed). Run everything from the project root, e.g. `../.venv/Scripts/python.exe -m pytest tests/test_tracker.py -q`.
- Set `PYTHONIOENCODING=utf-8` when printing text with `²`/`–` (Windows console is cp1252).
- Package imports are relative-safe: `from backend.schemas import ...` (run from project root).
- Write MP4s ONLY via `backend.video_io.write_mp4` (H.264; OpenCV mp4v does not play in Chrome).
- No network calls in tests. No new pip dependencies without reporting them.
- Scratch/test output goes under `data/_test/` or a temp dir, never into `data/runs` from tests.

## Data layout (all under `data/`)
```
runs/<run_id>/output.mp4, last_frame.png, result.json, request.json, audit.json
cards/<card_id>.json                      PhysicsCard
cards/latest_<scenario_id>_<A|B>.json      copy of the newest card for that source
bundles/<scenario_id>/latest.json          CompareBundle | MysteryBundle (newest)
bundles/<scenario_id>/<bundle_id>.json
pairs/<pair_id>.json                       PAN3PreferencePair
benchmark_summary.json                     BenchmarkSummary
start_images/<scenario_id>.png             optional, user-provided real starting frames
```
URLs: `config.run_url(run_id, "output.mp4")` -> `/runs/<run_id>/output.mp4` (server mounts `data/runs` at `/runs`).

## Module APIs (exact signatures)

### backend/pan2_client.py  (Agent 1)
```python
class PAN2Client(ABC):
    name: str  # "mock" | "reactor"
    @abstractmethod
    def generate(self, prompt: str, seconds: int = 5, seed: int = 1000,
                 starting_image: Optional[str] = None, label: str = "") -> VideoResult: ...
class MockPAN2Client(PAN2Client): ...
class ReactorPAN2Client(PAN2Client): ...
def parse_result_json(result: dict) -> tuple[str, str]   # (caption, rewrite_status)
```
`generate` creates `config.run_dir(config.new_run_id(label, seed))` and writes output.mp4, last_frame.png,
result.json (Reactor format: `{"messages":[{"type":"clip_generated","data":{"clip":{"rewrite_status":..., "caption":...}}}]}`),
request.json. It does NOT write audit.json (pipeline does).

### backend/tracker.py  (Agent 2)
```python
@dataclass
class Track:
    fps: float; n_frames: int; width: int; height: int
    points: list[Optional[tuple[float, float, float]]]   # per frame: (x_px, y_px, radius_px) or None
def track_ball(video_path: str, hsv_lo=BALL_HSV_LO, hsv_hi=BALL_HSV_HI, min_radius_px: float = 4.0) -> Track
def calibrate(video_path: str, track: Track, spec: CalibrationSpec) -> tuple[Optional[float], str]  # (ppm, method_used or failure reason)
def extract_card(video: VideoResult, source: SourceSpec, card_id: str, scenario_id: str) -> tuple[Optional[PhysicsCard], RolloutAudit]
def audit_rollout(video: VideoResult, expected_params: dict[str, float], law_type: str, primary_param: str,
                  calibration: CalibrationSpec, label: str = "", analysis_window_s: Optional[tuple[float, float]] = None,
                  tolerance_pct: float = VERIFY_TOLERANCE_PCT) -> RolloutAudit
def attribute_fault(caption: str, law_type: str, primary_param: str, expected: dict, measured: dict,
                    rewrite_status: str = "ok") -> str   # FaultSource
```
Card params by law (keys are exact):
- `gravity` (side drop): `g_mps2`, `restitution_e` (if a rebound is visible)
- `strike_bounce` side (golf): `launch_speed_mps`, `launch_angle_deg`, `g_mps2`, `restitution_e`, `roll_decel_mps2` (if visible)
- `strike_bounce` top (rail): `restitution_e`
- `friction` top (ice): `decel_mps2`

### backend/composer.py  (Agent 3)
```python
def compose(scenario: Scenario, card_a: PhysicsCard, card_b: PhysicsCard) -> ComposedScript
```
- lunar_golf: card_a = Earth Strike&Bounce, card_b = Moon Gravity -> expected `{"g_mps2": card_b g}`.
- ice_bank: card_a = Ice Friction, card_b = Rail Bounce -> expected `{"decel_mps2": card_a decel}`.
- dome_shot (mystery): card_a = Earth Strike&Bounce, card_b = Dome Gravity (from probe) -> expected `{"g_mps2": dome g}`.
Numbers enter the prompt ONLY through `prompt_hints.phrase(key, value)`.

### backend/scenarios.py  (Agent 3)
```python
SCENARIOS: dict[str, Scenario]     # "lunar_golf", "ice_bank", "mystery_dome"
def get_scenario(scenario_id: str) -> Scenario   # KeyError if unknown
def list_scenarios() -> list[Scenario]
```
mystery_dome: `kind="mystery"`, `unknown_physics=True`, sources = [A: Earth Golf strike (same SourceSpec as lunar_golf A),
B: Dome drop probe], target.scene = "dome_shot", target.calibration = fixed (pipeline replaces the hint with the probe card's px_per_meter).

### backend/pipeline.py, server.py, benchmark.py  (Agent 4)
```python
def run_source_probe(scenario_id: str, key: str, seed: int, client=None, progress=None) -> tuple[Optional[PhysicsCard], RolloutAudit]
def get_or_probe_card(scenario_id: str, key: str, seed: int, reuse: bool = True, client=None, progress=None) -> tuple[Optional[PhysicsCard], Optional[RolloutAudit]]
def run_compare(scenario_id: str, seed: int = 1000, reuse_cards: bool = True, progress=None) -> CompareBundle
def run_mystery_chain(seed: int = 1000, reuse_cards: bool = True, progress=None) -> MysteryBundle
def build_pair(...) -> Optional[PAN3PreferencePair]
def latest_bundle(scenario_id: str) -> Optional[dict]
```
`progress(step_name: str, status: str, detail: str = "")` callback updates JobState steps.

## HTTP API (server.py <-> frontend/index.html)
All bodies JSON. Errors: `{"detail": "..."}` with 4xx/5xx.
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | | frontend/index.html |
| GET | `/static/*` | | files in frontend/ |
| GET | `/runs/<run_id>/<file>` | | cached run files (mp4 must support HTTP Range) |
| GET | `/api/health` | | `{"backend":"mock"\|"reactor","reactor_configured":bool,"version":"1.0"}` |
| GET | `/api/scenarios` | | `[Scenario + {"has_cache": bool}]` |
| GET | `/api/scenario/{id}/latest` | | CompareBundle or MysteryBundle, 404 if none |
| GET | `/api/cards` | | `[PhysicsCard]` (latest per scenario/source) |
| POST | `/api/run-probe` | `{"scenario_id","source":"A"\|"B","seed":1000}` | `{"job_id"}` -> result `{"card":PhysicsCard\|null,"audit":RolloutAudit}` |
| POST | `/api/run-compare` | `{"scenario_id","seed":1000,"reuse_cards":true}` | `{"job_id"}` -> result CompareBundle |
| POST | `/api/run-mystery-chain` | `{"seed":1000,"reuse_cards":true}` | `{"job_id"}` -> result MysteryBundle |
| GET | `/api/jobs/{job_id}` | | JobState (`result` filled when status=="done") |
| GET | `/api/benchmark` | | BenchmarkSummary, 404 if none |
| POST | `/api/benchmark/run` | `{}` | `{"job_id"}` -> result BenchmarkSummary |
| GET | `/api/export-pair/{pair_id}` | | PAN3PreferencePair as attachment `pan3_pair_<pair_id>.json` |

## Verification semantics (tracker + UI must agree)
- `INCONCLUSIVE` (fault `TRACKING`): detection ratio < 0.60 in the analysis window, < 8 detections, calibration failed, or fit R² < 0.85. Never invent a measurement.
- `VERIFIED`: |measured − expected| / expected ≤ 15 % on `primary_param`.
- `VIOLATION`: otherwise; `fault_source` from `attribute_fault`:
  caption implies the EXPECTED regime (via `prompt_hints.caption_regime` vs `expected_regime`) -> `PERCEPTUAL_MMDIT`
  (the LLM planned it right, the renderer didn't follow); otherwise -> `CONCEPTUAL_LLM`.
- `earth_prior_drift` (gravity only): measured g closer to 9.81 than to expected in log space.
- UI label: VIOLATION + earth_prior_drift -> "EARTH-PRIOR DRIFT"; VIOLATION otherwise -> "VIOLATION".
- `first_violation_frame`: first frame after launch where the tracked ball deviates from `expected_xy`
  by > max(3 × ball radius px, 0.15 m × ppm).

## Mock world behaviour (Agent 1 implements; everyone else may rely on it for tests)
Prompt -> `prompt_hints.parse_physics_hints`. Physics source precedence: explicit phrase numbers > g keyword > scene prior.
| scene | physics the mock renders when NOT stated explicitly |
|---|---|
| golf_earth | Earth (g 9.81, e 0.55, roll 2.5), swing 6.0 m/s @ 35° |
| moon_drop | "1/6 lunar gravity" keyword -> 1.62; e 0.35 |
| golf_moon | **Earth prior** g 9.81 (the vanilla failure), Moon backdrop, swing 6.0 m/s @ 35° |
| dome_drop | hidden dome world g 3.71, e 0.60 (the world reveals itself when you drop something) |
| dome_shot | **Earth prior** g 9.81, swing 4.0 m/s @ 35° |
| ice_slide | ice decel 0.45, push 1.8 m/s @ 0° |
| rail_bounce | ice decel 0.45, rail e 0.82, push 2.6 m/s @ 55° |
| ice_putt | **carpet prior** decel 2.0, rail e 0.5, push 2.0 m/s aimed by mirror geometry |
Mock captions (simulated LLM rewrite): golf_moon vanilla caption DOES mention low lunar gravity (so its failure is
`PERCEPTUAL_MMDIT`); dome_shot vanilla caption says "normal gravity" and ice_putt vanilla caption says the puck
"slows quickly" (both -> `CONCEPTUAL_LLM`). With explicit numbers, the caption restates them. `rewrite_status="ok"`.
Mock adds seed-deterministic noise (±2 % on physics, small pixel noise) so seeds differ.
