# NOMOS — Physics Transplant for PAN 2

**One-line pitch:** Extract a physical law from one PAN 2 world, freeze it as a Physics Card, transplant it into an unfamiliar world, verify the rendered video against the law, and turn every physics violation into post-training data.

---

## The 3 Examples (2 Core + 1 Judge-Clincher)

### 1. Flagship (Crowd-Pleaser): Golf (Earth) + Walk (Moon) → Golf on the Moon
- **Source A (Earth Golf):** 1 short FastPAN2 probe of a golf swing on Earth → extracts the frozen **Strike & Bounce Card** (swing force → launch speed, ground restitution).
- **Source B (Moon Walk/Drop):** 1 short FastPAN2 probe of an astronaut walking or dropping a ball on the Moon (no club, no hole) → extracts the frozen **Gravity Card** (g ≈ 1.62 m/s², long hang-time).
- **Target (Lunar Golf):** Snap both cards together to write a **time-grounded PAN 2 action script** (lighter swing, exact apex/landing/bounce timestamps). Rehearse 3 candidate swings in FastPAN2, reject any clip that drifts back to Earth gravity, and play the winning shot next to **Vanilla PAN 2**.

### 2. Second Example (Everyday / Robotics): Puck on Ice + Wall Bounce → Bank Shot on Ice
- **Source A:** 1 probe of a puck sliding on ice → extracts the frozen **Low-Friction Card** (deceleration rate).
- **Source B:** 1 probe of a ball bouncing off a rail → extracts the **Wall-Bounce Card**.
- **Target:** Curved mini-golf / curling bank shot on ice. Vanilla PAN 2 snaps to a high-friction carpet prior and stops short; Transplanted PAN 2 scales the push and clears the shot.

### 3. Judge-Clincher (Ambiguity Trap): The Mystery Dome
- Starting photo: a plain indoor dome with **zero sky or floor cues** (hidden gravity and friction).
- Vanilla PAN 2 guesses blindly and misses. NOMOS flashes **AMBIGUOUS — PROBE REQUIRED**, runs **one 2-second diagnostic drop/tap** in FastPAN2 to identify the hidden Physics Card, locks the law, and sinks the shot.

---

## How It Connects to PAN 2 (Technical Value for IFM)

PAN 2 separates an **LLM conceptual reasoner** (timed event scripts) from **FastPAN2 / 29B MMDiT** (perceptual video renderer). The Physics Transplant Layer plugs into that seam with **zero weight retraining**:

1. **Probe & Extract:** Run short FastPAN2 probes on Sources A and B → deterministic object tracker fits kinematics (gravity g, friction μ, bounce e) → saves compact JSON **Physics Cards**.
2. **Compose & Ground the Script:** Combine frozen cards from A + B to compute exact timestamps (launch, apex, bounce, stop) and inject them into PAN 2's timed action prompt for the unseen target.
3. **Verify & Select:** Generate 3 FastPAN2 rollouts, overlay tracked trajectories on the frames, score **measured vs. expected physics**, and pick the faithful clip (or flag **INCONCLUSIVE** when tracking breaks or all clips violate the law).
4. **PAN-3 Post-Training Flywheel:** One-click **Export Preference Pair** saves `(starting_image, physics_card, failed_clip, verified_clip, divergence_timestamp)` — ready for IFM's physics DPO / fine-tuning.

---

## Visual Design & 90-Second Stage Flow

One dark-mode **"Physics Transplant Console"**:
- **Top bar:** Animated Physics Cards snapping together ([Golf Strike] + [Moon Gravity] → Lunar Golf).
- **Center:** Synchronized split-screen player — **Vanilla PAN 2** (left) vs. **Transplanted PAN 2** (right) with live tracked parabolic arc overlays drawn on the video.
- **Bottom:** Live **Physics Verifier Gauge** (Measured g = 1.66 m/s² ✅ vs. Earth-Prior Drift ❌) + **Export PAN-3 Pair** button.

**Stage timing:**
- 0–15s: Show the equation Earth Golf + Moon Walk → Moon Golf
- 15–45s: Vanilla vs. Transplanted Lunar Golf with live arc overlay + verifier gauge
- 45–70s: Mystery Dome ambiguity trap (probe → identify → win)
- 70–90s: Click Export PAN-3 Pair; show batch score (Vanilla vs. Transplanted across 6–8 test prompts)

**X demo (20s loop, posted mid-afternoon):** 3s card snap → 10s split-screen Lunar Golf with glowing arcs → 7s Mystery Dome probe reveal.

---

## Build Order
1. **Before kickoff:** Scaffold the app with the Console UI, ball/arc tracker, Physics Card extractor/composer, ambiguity detector, and mock-clip mode.
2. **First 30 min at venue:** Plug in the Reactor / FastPAN2 API key and generate real Source A, Source B, and Target clips (cache locally so stage playback never depends on Wi-Fi).
3. **Midday:** Run the 6–8 prompt mini-benchmark (Vanilla vs. Transplanted) + record the 20s X clip and post early.
4. **Final sprint:** Keep 1 live generation button ready for judges, backed by verified cached clips.
