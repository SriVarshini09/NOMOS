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

**First thing at the venue: the smoke test.** It makes ONE real FastPAN2 call (Moon Drop) and prints every HTTP
status, the raw final response with signed URLs shortened, the downloaded files, `data.clip.caption` and
`rewrite_status`, the video's fps/size/frame count, and what the tracker measures. The report is saved as
`smoke_report.json` next to the clip. Exit code 0 means the API and response schema are OK, 1 means a problem was
found, 2 means no key.

```
python -m scripts.smoke_live              # live (needs the key)
python -m scripts.smoke_live --selftest   # same flow against a simulated Reactor API, no key
```

## Live-video resilience

Real PAN 2 clips are messier than the mock, so every video panel has a **Fix tracking ▾** menu. Each fix re-runs
the tracker on the cached MP4. Nothing is regenerated.

- **Calibrate scale (2 clicks):** jumps to frame 0. You click both ends of something of known length, such as the
  2 m flagstick or the 1 m scale bar, and the clip's px/m is set to `pixels / metres`. The audit, its bundle and the
  PAN-3 pair verdict are recomputed. The original audit is kept as `audit_original.json`.
- **Pick ball colour (1 click):** you click the ball. Its median HSV ± a tolerance becomes the tracking range, with
  hue wrap-around for red balls. A colour that would also match more than 3 % of the frame is refused. By default
  the colour is also used for future runs (`data/tracking_defaults.json`; clear it with the ✕ chip in the top bar).
- **Reset fixes:** goes back to the pipeline's own calibration and colour.
- **Camera-motion gate:** sparse Lucas-Kanade optical flow runs on background corners, with the ball masked out. If
  the median frame-to-frame background shift is above 1.0 px, the clip is marked `INCONCLUSIVE` with
  `violation_reason = "camera motion detected"`. A moving camera would turn pixel motion into fake physics.

The vanilla video also shows a cyan **ghost ball**. It moves where the composed law says the ball should be, starting
from the measured launch state, so viewers can see the clip diverge frame by frame.

**Export 20 s X clip** (button, or `python -m scripts.export_social_clip [--scenario lunar_golf] [--no-mystery]`)
renders a 1280x720 H.264 MP4 into `data/exports/`:
- 3 s card snap;
- 10 s matched-seed split screen at 0.5x, with the ghost arc, the tracked and verified arcs, and `Measured g` and
  status badges burned in;
- 7 s Mystery Dome probe reveal.

Mock data is always tagged SYNTHETIC.

## Training-grade data (PAN-3)

A wrong label is worse than no sample. A clip only becomes a PAN-3 pair or rejected sample when its measurement
can be trusted (`audit.training_grade`, reasons in `audit.quality_issues`):

- **Natural ball.** Live prompts use a regulation white golf ball, not a neon prop. The tracker finds it by
  **motion** (median background + tracklets on the locked-off camera) and keeps the colour tracker only when it
  follows the object that actually travels. Known-answer clips (5 px white ball, grain, rocks, swaying astronaut)
  measure g = 1.623 for a true 1.62 and 9.78 for a true 9.81 (`tests/test_natural_ball.py`).
- **Quality gate.** Not training grade if there is a second moving ball, a ball that pops in mid-shot, a teleport,
  strong depth motion (size change > 1.4×), camera drift, < 80 % tracking, fit R² < 0.98, or a scale resting on
  one assumption. A known scale is a start-frame sidecar or a person's 2-point click; otherwise two independent
  estimates must agree within 35 %. A huge miss (e.g. 3×) stays a trustworthy VIOLATION even on an unconfirmed
  scale; a pass never does.
- **Probe card gating.** A probe of a known world that misses its law by > 15 % never becomes a Physics Card.
  Use the Verified Reference Card instead; if the miss is training grade it is exported as a PAN-3 rejected
  sample.
- **Shared frame 0, no painted props.** Live Lunar Golf renders the grounded clip from text first. Its own
  frame 0 then seeds the vanilla clip (same seed, word-for-word identical scene text, only the physics differs).
  If the grounded clip does not verify, the vanilla clip is not rendered (credit saved).
- **Credit cap.** `data/live_budget.json` (`{"remaining": N}`) is checked before every paid call; at 0 the
  client refuses without touching the network.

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
| POST | `/api/runs/{run_id}/calibrate` | `{"p1":[x,y],"p2":[x,y],"length_m"}` | re-audit: `{"audit","card","bundle","role","px_per_meter"}` |
| POST | `/api/runs/{run_id}/ball-color` | `{"t","x","y","apply_to_future"}` | re-audit + `"hsv"` |
| POST | `/api/runs/{run_id}/reset-tracking` | `{}` | re-audit with the pipeline's settings |
| GET / DELETE | `/api/tracking-defaults` | | picked ball colour for future runs / clear it |
| POST | `/api/export-social` | `{"scenario_id","include_mystery"}` | `{"job_id"}` → `{"url":"/exports/…mp4","duration_s","width","height"}` (409 if one is running) |
| GET | `/exports/<file>.mp4` | | exported X clips |
| GET | `/api/live-audit` | | every live clip's audit, newest first (the Real FastPAN2 Audit tab) |
| GET | `/api/export-rejected/{run_id}` | | PAN-3 rejected sample for a training-grade VIOLATION (409 if the label is not trustworthy) |
| GET | `/api/reference-card/{scenario_id}/{key}` | | Verified Reference Card (textbook law, e.g. Moon g = 1.62) |

`/api/run-compare` also takes `"reference_cards": ["A","B"]` to ground the shot on reference cards instead of probes.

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
- **Tracker assumptions.** The tracker expects a locked-off camera and a single moving ball or puck. In live mode it uses motion-based background subtraction + tracklets (working on natural white golf balls with no painted props) and falls back to colour tracking when appropriate. A moving camera, heavy motion blur, occlusion, or a second moving ball gives INCONCLUSIVE or non-training-grade by design.
- **Calibration.** Pixels are converted to metres in one of three ways. `flagstick`: a 2 m white stick in frame 0.
  `drop_height`: the known 1.5 m drop of the ball centre. `fixed`: a scale bar, or a scale inherited from a probe
  shot with the same camera, as in the chained mystery shot. If the generated scene doesn't contain the reference
  object at true scale, every measured number scales with that error.
- The fits assume no air drag and the simple bounce/roll rules in `backend/scene_constants.py`.
- Seeds match the two arms. They don't make two different prompts produce the same scene layout.
- The job registry is in memory: restarting the server forgets running jobs. Cached results on disk survive.
