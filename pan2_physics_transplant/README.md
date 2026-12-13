# Physics Transplant Console

**Video world models get the look of a world right and its physics wrong.** Ask PAN 2 for golf on the Moon and
you get a beautiful lunar backdrop with a ball that falls at Earth gravity. Physics Transplant fixes that without
retraining. It reads a physical law off a short probe clip, freezes it into a **Physics Card**, transplants it into
the prompt for a new scene, and then **measures** the result with a ball tracker so we never take the model's word
for it.

Each run produces a matched-seed pair: the vanilla clip (rejected) and the transplanted clip (verified). These pairs
are exported as PAN 3 preference data, with the time the vanilla clip first breaks physics.

Scenarios:

| id | what happens | law transplanted |
|---|---|---|
| `lunar_golf` | Earth golf strike + Moon drop → golf on the Moon | g from the Moon drop (expected 1.62 m/s²) |
| `ice_bank` | Ice slide + rail bounce → bank shot on ice | friction deceleration from the ice slide |
| `mystery_dome` | Unknown world: a drop probe reads the hidden gravity, then clip 2 is **chained** from the probe's last frame | g measured by the probe |

## Architecture

```
                 ┌──────────────────────── frontend/index.html (served at /) ────────────────────────┐
                 │  scenario picker · job progress · side-by-side clips · audit overlay · export     │
                 └───────────────▲──────────────────────────────────────────────────────▲───────────┘
                                 │ JSON /api/*  (jobs polled via /api/jobs/{id})         │ /runs/<id>/output.mp4 (HTTP Range)
                 ┌───────────────┴───────────────── backend/server.py (FastAPI) ─────────┴───────────┐
                 │  backend/jobs.py — thread-per-job registry, step progress, error capture          │
                 └───────────────┬───────────────────────────────────────────────────────────────────┘
                                 │
   backend/pipeline.py ──────────┼──────────────────────────────────────────────────────────────────────
     probe A ─┐                  │
              ├─ pan2_client.generate ──► tracker.extract_card ──► Physics Card (frozen, data/cards/)
     probe B ─┘                                                         │
                                         composer.compose(scenario, card A, card B) ──► grounded prompt
                                                                        │
              ┌─ generate(vanilla_prompt, seed S) ──┐   (same seed, same starting image, run in parallel)
              └─ generate(grounded_prompt, seed S) ─┤
                                                    └─► tracker.audit_rollout ×2 ──► VERIFIED / VIOLATION / INCONCLUSIVE
                                                                        │
                                       build_pair ──► data/pairs/<id>.json (only VIOLATION vs VERIFIED)
                                       bundle     ──► data/bundles/<scenario>/latest.json
   backend/benchmark.py — same flow over matched seeds → data/benchmark_summary.json
   pan2_client: MockPAN2Client (synthetic renderer, offline) | ReactorPAN2Client (live FastPAN2)
```

## Quick start (offline, mock renderer)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python -m scripts.seed_cache      # cached runs for every scenario + the benchmark
python -m uvicorn backend.server:app --port 8000
# open http://127.0.0.1:8000
```

`python -m backend.server` also starts the server on 127.0.0.1:8000.
Run the benchmark on its own with `python -m backend.benchmark [--seeds-per-scenario N] [--fresh-cards]`.
Tests: `python -m pytest -q` (no network).

## Live mode (Reactor FastPAN2)

1. Copy `.env.example` to `.env`.
2. Paste your key: `REACTOR_API_KEY=...` (optional: `REACTOR_BASE_URL`, `REACTOR_MODEL`, `PAN2_BACKEND=auto|mock|reactor`).
3. Restart the server. `/api/health` should report `"backend": "reactor"`.

With `PAN2_BACKEND=auto` (the default), the server uses Reactor when a key is set and the mock otherwise. A live
rollout takes minutes, so the vanilla and transplanted clips are generated concurrently. Cached cards are never
mixed across backends: a card made by the mock is not reused for a live run. The mystery chain uploads the probe's
`last_frame.png` as the starting frame of clip 2.

## HTTP API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | | the console UI |
| GET | `/static/*` | | files in `frontend/` |
| GET | `/runs/<run_id>/<file>` | | run artifacts (mp4 supports Range → 206) |
| GET | `/api/health` | | `{"backend","reactor_configured","version"}` |
| GET | `/api/scenarios` | | scenarios + `has_cache` |
| GET | `/api/scenario/{id}/latest` | | latest CompareBundle / MysteryBundle (404 if none) |
| GET | `/api/cards` | | latest Physics Card per scenario/source |
| POST | `/api/run-probe` | `{"scenario_id","source":"A"\|"B","seed"}` | `{"job_id"}` → `{"card","audit"}` |
| POST | `/api/run-compare` | `{"scenario_id","seed","reuse_cards"}` | `{"job_id"}` → CompareBundle |
| POST | `/api/run-mystery-chain` | `{"seed","reuse_cards"}` (reuse defaults to **false**) | `{"job_id"}` → MysteryBundle |
| GET | `/api/jobs/{job_id}` | | JobState (steps, result, error) |
| GET | `/api/benchmark` | | BenchmarkSummary (404 if none) |
| POST | `/api/benchmark/run` | `{}` | `{"job_id"}` → BenchmarkSummary |
| GET | `/api/export-pair/{pair_id}` | | PAN 3 preference pair as a download (`pan3_pair_<id>.json`) |

## Verdicts

- **VERIFIED**: the measured primary parameter is within 15 % of the transplanted law.
- **VIOLATION**: it is not. A fault is attributed to the **LLM plan** (`CONCEPTUAL_LLM`, the caption already planned
  the wrong physics) or to the **renderer** (`PERCEPTUAL_MMDIT`, the plan was right and the pixels did not follow).
  A gravity violation whose measured g lands nearer 9.81 than the target is labelled **EARTH-PRIOR DRIFT**.
- **INCONCLUSIVE**: tracking or calibration was not good enough to measure, so no number is reported.
- A pair is exported only for vanilla VIOLATION vs transplanted VERIFIED. Otherwise the bundle's `pair_note` says why.

## Honest limitations

- **The mock is synthetic.** `MockPAN2Client` renders scenes from simple kinematics and imitates PAN 2's known
  failure modes (Earth prior on the Moon, carpet friction on ice). Mock results show that the pipeline works, not
  that PAN 2 does. The benchmark says so in its `note`.
- **Tracker assumptions.** The tracker expects a locked-off camera and a single **neon-orange** ball or puck that
  nothing else in the frame shares. A moving camera, motion blur, occlusion or a second orange object will give
  INCONCLUSIVE (by design) or a wrong measurement.
- **Calibration.** Pixels are converted to metres in one of three ways. `flagstick`: a 2 m white stick in frame 0.
  `drop_height`: the known 1.5 m drop of the ball centre. `fixed`: a scale bar, or a scale inherited from a probe
  shot with the same camera, as in the chained mystery shot. If the generated scene doesn't contain the reference
  object at true scale, every measured number scales with that error.
- The fits assume no air drag and the simple bounce/roll rules in `backend/scene_constants.py`.
- Seeds match the two arms. They don't make two different prompts produce the same scene layout.
- The job registry is in memory: restarting the server forgets running jobs. Cached results on disk survive.
