# NOMOS 2-minute demo: voice-over script

`NOMOS_demo_2min_voice_david.mp4` and `NOMOS_demo_2min_voice_zira.mp4` speak these lines with the built-in Windows voices.
`NOMOS_demo_2min.mp4` is the silent cut: read these lines over it to record your own voice. Each line fits inside its time slot.

| Starts | On screen | Say |
|---|---|---|
| 0:00 | Title card | "This is NOMOS, a physics plugin for PAN 2. Every clip you will see was generated live." |
| 0:08 | Plain PAN 2 golf on the Moon | "We asked PAN 2 for golf on the Moon. It looks right. But we tracked the ball, and its gravity is 2.4 meters per second squared. The Moon's is 1.62. That is 48 percent too strong." |
| 0:23 | The idea card, then the full-story reel | "So NOMOS transplants the physics. It measures the swing from an Earth golf clip and the gravity from a Moon drop, and freezes them as Physics Cards. Those become a timed prompt with real numbers, and PAN 2 renders it." |
| 0:39 | Fair-test card | "Same prompt, same frame, same seed. Then we measure the pixels." |
| 0:45 | Lunar Golf side by side | "On the left, plain PAN 2: gravity 2.4, a violation. On the right, with NOMOS: 1.47, inside our 15 percent line. Verified. The green curve follows the real Moon curve." |
| 1:01 | Mystery dome | "It works for hidden laws too. Mars gravity inside a dome: plain PAN 2 is 75 percent off. NOMOS lands within 1 percent." |
| 1:14 | Wet asphalt | "And on Earth, wet asphalt friction: plain is 69 percent off. NOMOS is within 14." |
| 1:22 | Scoreboard | "Sixteen live runs. Plain PAN 2 passed zero. NOMOS passed three." |
| 1:30 | Honesty card | "We show the misses too: five scenes we could not track, and two that got worse." |
| 1:37 | PAN-3 card | "Every verdict becomes a PAN 3 training pair: the clip that obeyed physics, and the clip that broke it." |
| 1:45 | Plugin code | "And it is a drop-in. Wrap your PAN 2 client, and get back the clip plus a verdict." |
| 1:53 | End card | "NOMOS is open source on GitHub. Thank you." |

Numbers come from `pan2_physics_transplant/data/LIVE_10_BENCHMARK.json` and `LIVE_EARTH_6_BENCHMARK.json`.
