// Physics Transplant Console — vanilla ES module, zero external dependencies.
// Codes strictly against CONTRACT.md "HTTP API" + backend/schemas.py JSON shapes.

const FIXTURES = new URLSearchParams(location.search).has("fixtures");
const FRAME_S = 1 / 24;
const SYNC_TOL_S = 0.04;
const TOL_PCT = 15;
const EARTH_G = 9.81;

// ------------------------------------------------------------------ helpers
const $ = (sel, root = document) => root.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 2) => (isNum(v) ? v.toFixed(d) : "—");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function h(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return n;
}

const PARAM_META = {
  g_mps2: { sym: "g", unit: "m/s²" },
  decel_mps2: { sym: "decel", unit: "m/s²" },
  roll_decel_mps2: { sym: "roll", unit: "m/s²" },
  restitution_e: { sym: "e", unit: "" },
  launch_speed_mps: { sym: "launch", unit: "m/s" },
  launch_angle_deg: { sym: "angle", unit: "°" },
  swing_scale: { sym: "swing×", unit: "" },
};
const PARAM_ORDER = ["g_mps2", "decel_mps2", "restitution_e", "launch_speed_mps", "launch_angle_deg", "roll_decel_mps2", "swing_scale"];
const paramSym = (k) => PARAM_META[k]?.sym ?? k;
const paramUnit = (k) => PARAM_META[k]?.unit ?? "";
function paramText(k, v) {
  const u = paramUnit(k);
  return `${fmt(v)}${u ? (u === "°" ? "°" : " " + u) : ""}`;
}
function orderedParams(obj) {
  const keys = Object.keys(obj || {});
  return keys.sort((a, b) => {
    const ia = PARAM_ORDER.indexOf(a), ib = PARAM_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
}
function paramChip(k, v, hl = false) {
  return h("span", { class: "param" + (hl ? " hl" : "") }, h("b", {}, paramSym(k)), paramText(k, v));
}

const WORLD_COLORS = { earth: "#60a5fa", moon: "#cbd5e1", ice: "#7dd3fc", dome: "#f5a524" };
const worldColor = (w) => WORLD_COLORS[String(w || "").toLowerCase()] || "#9aa2b5";

// ------------------------------------------------------------------ toasts
function toast(msg, kind = "error", ms = 5200) {
  const t = h("div", { class: `toast ${kind}` }, msg);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), ms);
}

// ------------------------------------------------------------------ API layer
class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, { method = "GET", body } = {}) {
  if (FIXTURES) return fixtureApi(path, method, body);
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : {},
      body: body !== undefined ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
  } catch (e) {
    throw new ApiError(0, `Network error on ${path}: ${e.message}`);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j && j.detail != null) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* non-JSON error */ }
    throw new ApiError(res.status, detail);
  }
  try { return await res.json(); } catch { throw new ApiError(res.status, `Bad JSON from ${path}`); }
}

// ---- offline fixtures (?fixtures=1)
const fixtureUrl = (name) => new URL(`fixtures/${name}`, import.meta.url).href;
async function loadFixture(name) {
  const r = await fetch(fixtureUrl(name), { cache: "no-store" });
  if (!r.ok) throw new ApiError(r.status, `fixture ${name} missing`);
  return r.json();
}
const fakeJobs = new Map();
async function fixtureApi(path, method, body) {
  await sleep(90);
  if (path === "/api/health") return { backend: "mock", reactor_configured: false, version: "1.0" };
  if (path === "/api/scenarios") return loadFixture("scenarios.json");
  if (path === "/api/benchmark") return loadFixture("benchmark.json");
  if (path === "/api/live-audit") return { runs: [] };
  let m = path.match(/^\/api\/scenario\/([^/]+)\/latest$/);
  if (m) {
    if (m[1] === "lunar_golf") return loadFixture("compare_lunar.json");
    if (m[1] === "mystery_dome") return loadFixture("mystery.json");
    throw new ApiError(404, "No cached bundle for this scenario");
  }
  if (method === "POST") {
    const id = "fx-" + Math.random().toString(16).slice(2, 8);
    let steps, result = null, fail = null, kind;
    if (path === "/api/run-compare") {
      kind = "compare";
      steps = ["Probe source A → Physics Card", "Probe source B → Physics Card", "Compose grounded script",
        "Render vanilla PAN 2", "Render transplanted PAN 2", "Verify both clips", "Build PAN-3 pair"];
      if (body?.scenario_id === "lunar_golf") result = "compare_lunar.json";
      else fail = "fixture mode: no fixture for " + body?.scenario_id;
    } else if (path === "/api/run-mystery-chain") {
      kind = "mystery";
      steps = ["Render probe drop (clip 1)", "Extract Dome Gravity Card", "Compose chained script",
        "Render blind shot (vanilla)", "Render chained shot (clip 2 from last_frame.png)", "Verify both clips", "Build PAN-3 pair"];
      result = "mystery.json";
    } else if (path === "/api/benchmark/run") {
      kind = "benchmark";
      steps = ["lunar_golf × 3 seeds", "ice_bank × 3 seeds", "mystery_dome × 3 seeds", "Aggregate"];
      result = "benchmark.json";
    } else throw new ApiError(404, "Not Found");
    if (body?.reuse_cards === true) steps = steps.filter((s) => !s.startsWith("Probe source"));
    fakeJobs.set(id, { kind, steps, result, fail, t0: performance.now() });
    return { job_id: id };
  }
  m = path.match(/^\/api\/jobs\/(.+)$/);
  if (m) {
    const j = fakeJobs.get(m[1]);
    if (!j) throw new ApiError(404, "Unknown job");
    const k = Math.floor((performance.now() - j.t0) / 650);
    const failAt = j.fail ? 2 : Infinity;
    const steps = j.steps.map((name, i) => ({
      name,
      status: i >= failAt && i === Math.min(k, failAt) ? "error" : i < k && i < failAt ? "done" : i === k ? "running" : "pending",
      detail: i < k ? "ok" : i === k ? "working…" : "",
    }));
    if (j.fail && k >= failAt) return { job_id: m[1], kind: j.kind, status: "error", steps, result: null, error: j.fail };
    if (k >= j.steps.length) return { job_id: m[1], kind: j.kind, status: "done", steps, result: await loadFixture(j.result), error: null };
    return { job_id: m[1], kind: j.kind, status: "running", steps, result: null, error: null };
  }
  throw new ApiError(404, "Not Found");
}

// ------------------------------------------------------------------ state
const state = {
  health: null,
  scenarios: [],
  scenarioId: null,
  bundle: null,
  bundles: new Map(), // client cache: scenario_id -> bundle
  tab: "console",
  showMeasured: true,
  showPredicted: true,
  flashUntil: 0,
  mode: "split", // "split" | "probe" | "empty"
  story: { token: 0, phase: "idle" }, // idle | ready | probe | reveal | solved | done
  jobRunning: false,
  benchmark: null,
};
// "Fix tracking" click tool (one at a time): key = "L"|"R", mode = "calibrate"|"color",
// pts = clicked points in VIDEO pixel space, hover = live pointer position (video px)
const fix = { key: null, mode: null, pts: [], hover: null, busy: false, length: 1, els: null };
const scenarioById = (id) => state.scenarios.find((s) => s.id === id) || null;
const currentScenario = () => scenarioById(state.scenarioId);

// ------------------------------------------------------------------ status semantics (CONTRACT.md)
function statusInfo(a) {
  if (!a) return { label: "NO CLIP", cls: "none", color: "#646d82" };
  if (a.status === "VERIFIED") return { label: "VERIFIED", cls: "verified", color: "#2dd4bf" };
  if (a.status === "VIOLATION") return a.earth_prior_drift
    ? { label: "EARTH-PRIOR DRIFT", cls: "violation", color: "#f25555" }
    : { label: "VIOLATION", cls: "violation", color: "#f25555" };
  if (a.status === "INCONCLUSIVE") return { label: "INCONCLUSIVE", cls: "inconclusive", color: "#8a93a6" };
  return { label: String(a.status || "UNKNOWN"), cls: "none", color: "#646d82" };
}
function faultInfo(a) {
  const f = a?.fault_source;
  if (!a || !f || f === "NONE") return null;
  if (f === "CONCEPTUAL_LLM") return { label: "LLM BRAIN", cls: "llm",
    tip: "The LLM brain's timed script planned the wrong physics; the renderer faithfully drew a wrong plan." };
  if (f === "PERCEPTUAL_MMDIT") return { label: "MMDiT RENDERER", cls: "mmdit",
    tip: a.earth_prior_drift
      ? "The LLM's script got the physics right, but the renderer drifted back to Earth gravity."
      : "The LLM's script got the physics right, but the MMDiT renderer did not follow it." };
  if (f === "TRACKING") return { label: "TRACKING", cls: "tracking",
    tip: "The verifier could not measure reliably (detection, calibration or fit failed), so no physics claim is made." };
  return { label: f, cls: "tracking", tip: f };
}
function signedErrPct(a) {
  if (!a) return null;
  const m = a.measured_params?.[a.primary_param];
  const e = a.expected_params?.[a.primary_param];
  if (isNum(m) && isNum(e) && e !== 0) return ((m - e) / e) * 100;
  return isNum(a.physics_error_pct) ? a.physics_error_pct : null;
}

// ------------------------------------------------------------------ players + clock
const sides = {
  L: { key: "L", video: $("#videoL"), canvas: $("#canvasL"), wrap: $("#wrapL"), ph: $("#phL"), chip: $("#chipL"), faultSlot: $("#faultL"), label: $("#labelL"), ver: $("#verifierL"), audit: null, failed: false, src: "", loadToken: 0 },
  R: { key: "R", video: $("#videoR"), canvas: $("#canvasR"), wrap: $("#wrapR"), ph: $("#phR"), chip: $("#chipR"), faultSlot: $("#faultR"), label: $("#labelR"), ver: $("#verifierR"), audit: null, failed: false, src: "", loadToken: 0 },
};

for (const s of Object.values(sides)) {
  const k = s.key;
  Object.assign(s, { fixWrap: $(`#fixWrap${k}`), fixBtn: $(`#fixBtn${k}`), fixMenu: $(`#fixMenu${k}`), fixHint: $(`#fixHint${k}`), fixBar: $(`#fixBar${k}`) });
}
const clock = { t: 0, playing: false, rate: 1, loop: true, last: performance.now(), onEnded: null, dragging: false };

for (const s of Object.values(sides)) {
  s.video.muted = true;
  s.video.addEventListener("error", () => {
    if (!s.src || !s.video.getAttribute("src")) return;
    s.failed = true;
    showPlaceholder(s, "Clip unavailable — replaying tracked audit data");
  });
  s.video.addEventListener("loadedmetadata", () => {
    s.failed = false;
    s.ph.hidden = true;
    try { s.video.currentTime = Math.min(clock.t, s.video.duration || clock.t); } catch { /* ignore */ }
  });
}

function showPlaceholder(s, text) {
  s.ph.hidden = false;
  s.ph.innerHTML = "";
  s.ph.append(h("span", {}, text));
}

// Clips are fetched whole into blob: URLs so seeking/frame-stepping works even if a server
// (or proxy) ignores HTTP Range requests, and so switching scenarios never re-downloads.
const clipCache = new Map(); // clip_url -> Promise<objectURL>
function loadClip(url) {
  if (!clipCache.has(url)) {
    const p = fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${r.status}`);
      return r.blob();
    }).then((b) => URL.createObjectURL(b));
    p.catch(() => clipCache.delete(url)); // allow a retry later
    clipCache.set(url, p);
  }
  return clipCache.get(url);
}

// sealed = the Mystery Dome probe before its reveal: play the clip, but hide the measured law
function renderChip(s) {
  const audit = s.audit;
  // "Fix tracking" tools: available whenever this side shows a run; nag when tracking failed
  const failed = !!audit && audit.status === "INCONCLUSIVE";
  s.fixWrap.hidden = !audit?.run_id;
  s.fixBtn.classList.toggle("attn", failed);
  s.fixHint.hidden = !failed;
  s.fixHint.parentElement.classList.toggle("has-hint", failed);
  if (!audit?.run_id) closeFixMenus();
  if (s.sealed && audit) {
    s.chip.className = "chip chip-inconclusive";
    s.chip.textContent = "LAW UNKNOWN";
    return;
  }
  const si = statusInfo(audit);
  s.chip.className = `chip chip-${si.cls}`;
  const noExpected = audit && !Object.keys(audit.expected_params || {}).length && audit.status === "VERIFIED";
  s.chip.textContent = audit ? (noExpected ? "LAW MEASURED" : si.label) : "";
}

function unsealSide(key) {
  const s = sides[key];
  if (!s.sealed) return;
  s.sealed = false;
  renderChip(s);
  renderVerifier(s);
}

function setSide(key, audit, label, { sealed = false } = {}) {
  const s = sides[key];
  if (fix.key === key && (audit?.run_id || null) !== (s.audit?.run_id || null)) cancelFix();
  s.audit = audit || null;
  s.sealed = sealed;
  s.label.textContent = label;
  renderChip(s);
  const url = audit?.clip_url || "";
  if (url !== s.src) {
    s.src = url;
    s.failed = false;
    const token = ++s.loadToken;
    if (url) {
      s.ph.hidden = true;
      s.video.removeAttribute("src");
      s.video.load();
      loadClip(url).then((objUrl) => {
        if (token !== s.loadToken) return;
        s.video.src = objUrl;
        s.video.load();
      }).catch((e) => {
        if (token !== s.loadToken) return;
        s.failed = true;
        showPlaceholder(s, `Clip unavailable (${e.message}) — replaying tracked audit data`);
      });
    } else {
      s.video.removeAttribute("src");
      s.video.load();
      showPlaceholder(s, audit ? "No clip URL in audit" : "No clip");
    }
  }
  s.video.loop = clock.loop;
  renderVerifier(s);
}

const usable = (s) => !!s.src && !s.failed && s.video.readyState >= 1;
// Left video is the master clock; if it is missing/broken a virtual clock drives everything.
const master = () => (usable(sides.L) ? sides.L.video : null);
function duration() {
  const m = master();
  if (m && isNum(m.duration) && m.duration > 0) return m.duration;
  const a = sides.L.audit || sides.R.audit;
  if (a && isNum(a.n_frames) && a.n_frames > 1 && isNum(a.fps) && a.fps > 0) return (a.n_frames - 1) / a.fps;
  if (a?.tracked_xy?.length) return a.tracked_xy[a.tracked_xy.length - 1][0] || 5;
  return 5;
}

function play() { clock.playing = true; clock.last = performance.now(); if (clock.t >= duration() - 1e-3) seek(0); }
function pause() { clock.playing = false; for (const s of Object.values(sides)) if (!s.video.paused) s.video.pause(); }
function togglePlay() { clock.playing ? pause() : play(); }
function seek(t) {
  const d = duration();
  clock.t = Math.max(0, Math.min(d, t));
  for (const s of Object.values(sides)) {
    if (usable(s)) { try { s.video.currentTime = clock.t; } catch { /* ignore */ } }
  }
}
function setRate(r) {
  clock.rate = r;
  for (const b of document.querySelectorAll("#rateSeg button")) b.classList.toggle("on", Number(b.dataset.rate) === r);
}
function setLoop(on) {
  clock.loop = on;
  $("#loopBtn").classList.toggle("on", on);
  for (const s of Object.values(sides)) s.video.loop = on;
}
function fireEnded() {
  const cb = clock.onEnded;
  clock.onEnded = null;
  if (cb) cb();
}

function tick(now) {
  const dt = Math.min(0.5, Math.max(0, (now - clock.last) / 1000));
  clock.last = now;
  const d = duration();
  const m = master();
  if (m) {
    if (m.playbackRate !== clock.rate) m.playbackRate = clock.rate;
    if (clock.playing && m.paused && !m.ended && !m._pending) {
      m._pending = true;
      m.play().catch(() => {}).finally(() => { m._pending = false; });
    } else if (!clock.playing && !m.paused) m.pause();
    clock.t = m.currentTime;
    if (m.ended && !clock.loop && clock.playing) { clock.playing = false; fireEnded(); }
  } else if (clock.playing) {
    clock.t += dt * clock.rate;
    if (clock.t >= d) {
      if (clock.loop) clock.t = 0;
      else { clock.t = d; clock.playing = false; fireEnded(); }
    }
  }
  // slave every other usable video to the master clock
  for (const s of Object.values(sides)) {
    const v = s.video;
    if (v === m || !usable(s)) continue;
    if (state.mode === "probe" && s.key === "R") { if (!v.paused) v.pause(); continue; }
    if (v.playbackRate !== clock.rate) v.playbackRate = clock.rate;
    if (Math.abs(v.currentTime - clock.t) > SYNC_TOL_S && !v.seeking) {
      try { v.currentTime = Math.min(clock.t, (v.duration || clock.t)); } catch { /* ignore */ }
    }
    if (clock.playing && v.paused && !v.ended && !v._pending) {
      v._pending = true;
      v.play().catch(() => {}).finally(() => { v._pending = false; });
    } else if (!clock.playing && !v.paused) v.pause();
  }
  // transport UI
  $("#playBtn").classList.toggle("playing", clock.playing);
  if (!clock.dragging) $("#scrubber").value = String(Math.round((clock.t / (d || 1)) * 1000));
  $("#timecode").textContent = `${fmt(clock.t)} / ${fmt(d)} s`;
  // overlays
  if (state.tab === "console" && state.mode !== "empty") {
    drawOverlay(sides.L, clock.t, now);
    if (state.mode === "split") drawOverlay(sides.R, clock.t, now);
  } else if (state.tab === "audit") {
    tickAudit(now);
  }
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ overlay drawing
function displayRect(s) {
  const w = s.wrap.clientWidth, hh = s.wrap.clientHeight;
  const a = s.audit;
  const vw = (isNum(a?.width) && a.width > 0) ? a.width : (s.video.videoWidth || 1248);
  const vh = (isNum(a?.height) && a.height > 0) ? a.height : (s.video.videoHeight || 704);
  const sc = Math.min(w / vw, hh / vh);
  return { w, h: hh, sc, ox: (w - vw * sc) / 2, oy: (hh - vh * sc) / 2, vw, vh };
}

// Position on a [[t, x, y], ...] path at time t, linearly interpolated.
// null before the path starts; after it ends, the last point with done=true.
function interpPath(pts, t) {
  const n = pts.length;
  if (!n || t < pts[0][0] - 1e-6) return null;
  const last = pts[n - 1];
  if (t >= last[0]) return { x: last[1], y: last[2], done: t > last[0] + 1e-6 };
  let lo = 0, hi = n - 1; // invariant: pts[lo][0] <= t < pts[hi][0]
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (pts[mid][0] <= t) lo = mid; else hi = mid;
  }
  const a = pts[lo], b = pts[hi];
  const span = b[0] - a[0];
  const f = span > 0 ? (t - a[0]) / span : 0;
  return { x: a[1] + (b[1] - a[1]) * f, y: a[2] + (b[2] - a[2]) * f, done: false };
}

const GHOST_R_PX = 10; // ghost ball radius in video pixels
function drawGhostBall(ctx, r, k, g) {
  const x = r.ox + g.x * r.sc, y = r.oy + g.y * r.sc;
  const rad = Math.max(4, GHOST_R_PX * r.sc);
  ctx.save();
  ctx.setLineDash([]);
  ctx.globalAlpha = g.done ? 0.38 : 1;
  ctx.shadowColor = "rgba(56,225,255,0.9)";
  ctx.shadowBlur = 16;
  ctx.fillStyle = "rgba(56,225,255,0.45)";
  ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0;
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = "rgba(56,225,255,0.95)";
  ctx.beginPath(); ctx.arc(x, y, rad + 1.5, 0, Math.PI * 2); ctx.stroke();
  ctx.font = `800 ${Math.round(9 * k + 2)}px ui-monospace, Consolas, monospace`;
  ctx.textBaseline = "middle";
  ctx.shadowColor = "rgba(0,0,0,0.95)";
  ctx.shadowBlur = 4;
  ctx.fillStyle = "rgba(190,246,255,0.95)";
  const lx = x + rad + 5 + ctx.measureText("LAW").width > r.w - 4 ? x - rad - 5 - ctx.measureText("LAW").width : x + rad + 5;
  ctx.fillText("LAW", lx, y - rad * 0.6);
  ctx.restore();
}

// Fix-tool markers (calibration points / picked ball centre), in video pixel space.
function drawFixMarks(ctx, r, s) {
  if (fix.key !== s.key) return;
  const X = (x) => r.ox + x * r.sc, Y = (y) => r.oy + y * r.sc;
  const pts = fix.pts.slice();
  if (fix.mode === "calibrate" && pts.length === 1 && fix.hover && !fix.busy) pts.push([fix.hover.x, fix.hover.y, true]);
  ctx.save();
  ctx.strokeStyle = "#38e1ff";
  ctx.fillStyle = "#38e1ff";
  ctx.shadowColor = "rgba(0,0,0,0.9)";
  ctx.shadowBlur = 4;
  if (fix.mode === "calibrate" && pts.length === 2) {
    const [a, b] = pts;
    ctx.lineWidth = 2;
    ctx.setLineDash(b[2] ? [6, 5] : []);
    ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); ctx.stroke();
    ctx.setLineDash([]);
    const dpx = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const txt = `${Math.round(dpx)} px`;
    ctx.font = "700 12px ui-monospace, Consolas, monospace";
    const tw = ctx.measureText(txt).width;
    const mx = (X(a[0]) + X(b[0])) / 2, my = (Y(a[1]) + Y(b[1])) / 2;
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(6,16,24,0.88)";
    roundRect(ctx, mx - tw / 2 - 6, my - 22, tw + 12, 18, 5); ctx.fill();
    ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = "#bdf4ff";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, mx - tw / 2, my - 13);
  }
  for (const p of pts) {
    if (p[2]) continue; // hover end of the rubber band: no marker
    const x = X(p[0]), y = Y(p[1]);
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - 12, y); ctx.lineTo(x - 3, y); ctx.moveTo(x + 3, y); ctx.lineTo(x + 12, y);
    ctx.moveTo(x, y - 12); ctx.lineTo(x, y - 3); ctx.moveTo(x, y + 3); ctx.lineTo(x, y + 12);
    ctx.stroke();
  }
  ctx.restore();
}

function violationPoint(a) {
  if (!a || a.status !== "VIOLATION") return null;
  let tv = isNum(a.first_violation_s) ? a.first_violation_s
    : isNum(a.first_violation_frame) ? a.first_violation_frame / (a.fps || 24) : null;
  if (tv == null) return null;
  const pts = a.tracked_xy || [];
  let best = null, bd = Infinity;
  for (const p of pts) {
    if (!Array.isArray(p) || p.length < 3) continue;
    const d = Math.abs(p[0] - tv);
    if (d < bd) { bd = d; best = p; }
  }
  return best ? { t: tv, x: best[1], y: best[2] } : null;
}

// opts (all optional; defaults = console behaviour):
//   showMeasured / showPredicted  override the console toggles
//   ghost        draw the full ghost ball on this view (default: console vanilla side in split view)
//   ghostInRange only while t is inside expected_xy's time range (no faded ghost after the end)
//   ghostOnTop   draw the ghost ball above the first-violation marker
//   expStroke    stroke colour of the dashed law-prediction curve
//   flashUntil   first-violation flash deadline (performance.now() ms)
function drawOverlay(s, t, now, opts = {}) {
  const c = s.canvas;
  const dpr = window.devicePixelRatio || 1;
  const r = displayRect(s);
  if (!r.w || !r.h) return;
  const W = Math.round(r.w * dpr), H = Math.round(r.h * dpr);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.w, r.h);
  const a = s.audit;
  if (!a) return;
  const X = (x) => r.ox + x * r.sc, Y = (y) => r.oy + y * r.sc;
  const color = statusInfo(a).color;
  const k = Math.max(0.6, Math.min(1.4, r.w / 700)); // line weight scale
  const showPredicted = opts.showPredicted ?? state.showPredicted;
  const showMeasured = opts.showMeasured ?? state.showMeasured;
  const flashUntil = opts.flashUntil ?? state.flashUntil;

  // law prediction (dashed)
  const exp = (a.expected_xy || []).filter((p) => Array.isArray(p) && p.length >= 3);
  // ghost ball: vanilla (left, split view) side only — never on a sealed probe
  const ghostSide = opts.ghost ?? (s.key === "L" && state.mode === "split" && !s.sealed);
  let ghost = showPredicted && ghostSide && exp.length ? interpPath(exp, t) : null;
  if (ghost && opts.ghostInRange && ghost.done) ghost = null;
  if (showPredicted && exp.length > 1) {
    ctx.save();
    ctx.setLineDash([9 * k, 7 * k]);
    ctx.lineWidth = 2 * k;
    ctx.strokeStyle = opts.expStroke || "rgba(255,255,255,0.72)";
    ctx.shadowColor = "rgba(0,0,0,0.8)";
    ctx.shadowBlur = 4;
    ctx.beginPath();
    exp.forEach((p, i) => (i ? ctx.lineTo(X(p[1]), Y(p[2])) : ctx.moveTo(X(p[1]), Y(p[2]))));
    ctx.stroke();
    // ghost ball at current time on the prediction
    const ep = lastAtOrBefore(exp, t);
    if (ep && t > exp[0][0] && !ghostSide) { // ghostSide: the full ghost ball is drawn below
      ctx.setLineDash([]);
      ctx.lineWidth = 1.5 * k;
      ctx.beginPath();
      ctx.arc(X(ep[1]), Y(ep[2]), 6 * k, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // measured arc (glowing polyline up to now)
  const tr = (a.tracked_xy || []).filter((p) => Array.isArray(p) && p.length >= 3);
  if (showMeasured && tr.length) {
    const upto = tr.filter((p) => p[0] <= t + 1e-3);
    if (upto.length) {
      ctx.save();
      ctx.lineJoin = "round"; ctx.lineCap = "round";
      ctx.strokeStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 14;
      ctx.lineWidth = 3.2 * k;
      ctx.beginPath();
      upto.forEach((p, i) => (i ? ctx.lineTo(X(p[1]), Y(p[2])) : ctx.moveTo(X(p[1]), Y(p[2]))));
      ctx.stroke();
      const cur = upto[upto.length - 1];
      ctx.shadowBlur = 20;
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(X(cur[1]), Y(cur[2]), 6.5 * k, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#fff";
      ctx.beginPath(); ctx.arc(X(cur[1]), Y(cur[2]), 6.5 * k, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }
  }

  // ghost ball: where the expected law says the ball is right now
  if (ghost && !opts.ghostOnTop) drawGhostBall(ctx, r, k, ghost);

  // first violation marker
  const vp = violationPoint(a);
  const flashing = now < flashUntil;
  if (vp && (t >= vp.t - 1e-3 || flashing)) {
    const x = X(vp.x), y = Y(vp.y);
    const pulse = flashing ? 1 + 0.35 * Math.abs(Math.sin((flashUntil - now) / 110)) : 1;
    ctx.save();
    ctx.strokeStyle = "#ff4d4d";
    ctx.shadowColor = "#ff2d2d";
    ctx.shadowBlur = flashing ? 26 : 12;
    ctx.lineWidth = 3 * k;
    ctx.beginPath(); ctx.arc(x, y, 18 * k * pulse, 0, Math.PI * 2); ctx.stroke();
    ctx.lineWidth = 1.5 * k;
    ctx.beginPath(); ctx.arc(x, y, 27 * k * pulse, 0, Math.PI * 2); ctx.stroke();
    // label pill
    const txt = `first violation t=${fmt(vp.t)}s`;
    ctx.shadowBlur = 0;
    ctx.font = `700 ${Math.round(13 * k + 1)}px ui-monospace, Consolas, monospace`;
    const tw = ctx.measureText(txt).width;
    const ph = 22 * k + 2, pw = tw + 16;
    let lx = x + 30 * k, ly = y - 30 * k - ph;
    if (lx + pw > r.w - 6) lx = x - 30 * k - pw;
    if (ly < 6) ly = y + 30 * k;
    ctx.fillStyle = "rgba(60,8,8,0.88)";
    ctx.strokeStyle = "#ff4d4d";
    ctx.lineWidth = 1.2;
    roundRect(ctx, lx, ly, pw, ph, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#ffe0e0";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, lx + 8, ly + ph / 2 + 1);
    ctx.restore();
  }
  if (ghost && opts.ghostOnTop) drawGhostBall(ctx, r, k, ghost); // never hidden under the violation pill

  drawFixMarks(ctx, r, s);
}
function lastAtOrBefore(pts, t) {
  let r = null;
  for (const p of pts) { if (p[0] <= t + 1e-3) r = p; else break; }
  return r;
}
function roundRect(ctx, x, y, w, hh, rr) {
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + hh, rr);
  ctx.arcTo(x + w, y + hh, x, y + hh, rr);
  ctx.arcTo(x, y + hh, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

// ------------------------------------------------------------------ verifier gauge
function renderVerifier(s) {
  const a = s.audit;
  const el = s.ver;
  el.innerHTML = "";
  s.faultSlot.innerHTML = "";
  if (!a) { el.append(h("div", { class: "ver-empty" }, "No audit for this clip.")); return; }
  if (s.sealed) {
    const sym0 = paramSym(a.primary_param || "g_mps2"), unit0 = paramUnit(a.primary_param || "g_mps2");
    const sealedNums = h("div", { class: "ver-nums" });
    sealedNums.innerHTML =
      `<span class="lbl">Measured ${esc(sym0)} =</span> <b style="color:#f5b544">?</b> ${esc(unit0)}` +
      `<span class="sep">|</span><span class="lbl">Expected</span> unknown`;
    el.append(sealedNums,
      h("div", { class: "ver-meta", style: "grid-column: 1 / -1" }, "Hidden law — measured from this probe drop, revealed when the clip ends."));
    return;
  }
  const pp = a.primary_param || "";
  const sym = paramSym(pp), unit = paramUnit(pp);
  const exp = a.expected_params?.[pp];
  const inconclusive = a.status === "INCONCLUSIVE";
  const meas = inconclusive ? null : a.measured_params?.[pp];
  const err = inconclusive ? null : signedErrPct(a);
  const errOk = isNum(err) && Math.abs(err) <= TOL_PCT;

  const nums = h("div", { class: "ver-nums" });
  nums.innerHTML =
    `<span class="lbl">Measured ${esc(sym)} =</span> <b style="color:${statusInfo(a).color}">${fmt(meas)}</b>${isNum(meas) ? " " + esc(unit) : ""}` +
    `<span class="sep">|</span><span class="lbl">Expected</span> ${fmt(exp)}${isNum(exp) ? " " + esc(unit) : ""}` +
    (isNum(err) ? `<span class="sep">|</span><span class="lbl">error</span> <span class="${errOk ? "err-ok" : "err-bad"}">${err >= 0 ? "+" : ""}${fmt(err, 1)}%</span>` : "");

  const fi = faultInfo(a);
  const fault = fi
    ? h("span", { class: `fault fault-${fi.cls}`, "data-tip": fi.tip, tabindex: "0" }, h("span", { class: "fk" }, "FAULT"), fi.label)
    : (a.status === "VERIFIED" ? h("span", { class: "fault fault-none", "data-tip": "Measured law matches the composed Physics Card within ±15 %." }, "NO FAULT") : h("span"));

  s.faultSlot.append(fault);
  el.append(nums);
  const meterW = Math.max(280, Math.round(el.clientWidth || s.wrap.clientWidth || 600));
  el.append(h("div", { class: "ver-meter", html: meterSvg(a, meas, exp, meterW) }));
  const tg = trainingGradeLine(a);
  if (tg) el.append(tg);
  if (inconclusive || (a.status === "VIOLATION" && a.violation_reason)) {
    el.append(h("div", { class: "ver-reason" }, inconclusive ? h("b", {}, "Inconclusive: ") : "", a.violation_reason || (inconclusive ? "tracking or calibration failed" : "")));
  } else {
    const meta = [
      isNum(a.fit_r2) ? `fit R² ${fmt(a.fit_r2, 3)}` : null,
      isNum(a.detection_ratio) ? `detected ${Math.round(a.detection_ratio * 100)}%` : null,
      isNum(a.px_per_meter) ? `${fmt(a.px_per_meter, 1)} px/m${a.calibration_method ? " (" + a.calibration_method + ")" : ""}` : null,
      a.backend ? `${a.backend} · seed ${a.seed ?? "—"}` : null,
    ].filter(Boolean).join("  ·  ");
    el.append(h("div", { class: "ver-meta", style: "grid-column: 1 / -1" }, meta));
  }
}

function meterSvg(a, meas, exp, W = 600) {
  const isGrav = (a.primary_param || "").startsWith("g_") || a.law_type === "gravity";
  const vals = [meas, exp, isGrav ? EARTH_G : null].filter((v) => isNum(v) && v > 0);
  if (!vals.length) vals.push(1);
  let lo = Math.min(...vals) / 2.2, hi = Math.max(...vals) * 2.2;
  if (Math.log10(hi / lo) < 1.2) { const mid = Math.sqrt(lo * hi); lo = mid / 4; hi = mid * 4; }
  const x0 = 8, x1 = W - 8;
  const X = (v) => x0 + ((Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (x1 - x0);
  const clampX = (v) => Math.max(x0, Math.min(x1, X(v)));
  let svg = `<svg viewBox="0 0 ${W} 40" width="${W}" height="40" aria-hidden="true">`;
  svg += `<rect x="${x0}" y="14" width="${x1 - x0}" height="8" rx="4" fill="#1d2230"/>`;
  // nice ticks
  const nice = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];
  for (const v of nice) {
    if (v < lo || v > hi) continue;
    const x = X(v);
    svg += `<line x1="${x}" x2="${x}" y1="24" y2="28" stroke="#3b4359" stroke-width="1"/>`;
    svg += `<text x="${x}" y="38" fill="#646d82" font-size="10.5" text-anchor="middle" font-family="ui-monospace,Consolas,monospace">${v}</text>`;
  }
  if (isNum(exp) && exp > 0) {
    const bx0 = clampX(exp * (1 - TOL_PCT / 100)), bx1 = clampX(exp * (1 + TOL_PCT / 100));
    svg += `<rect x="${bx0}" y="9" width="${Math.max(2, bx1 - bx0)}" height="18" rx="3" fill="rgba(45,212,191,0.28)" stroke="rgba(45,212,191,0.7)" stroke-width="1"/>`;
    svg += `<line x1="${X(exp)}" x2="${X(exp)}" y1="6" y2="30" stroke="#e7eaf1" stroke-width="1.5"/>`;
    svg += `<text x="${X(exp)}" y="5" fill="#9aa2b5" font-size="10.5" text-anchor="middle" font-family="ui-monospace,Consolas,monospace">±15%</text>`;
  }
  if (isGrav && EARTH_G >= lo && EARTH_G <= hi) {
    const x = X(EARTH_G);
    svg += `<line x1="${x}" x2="${x}" y1="8" y2="28" stroke="#f5a524" stroke-width="1.5" stroke-dasharray="3 2"/>`;
    svg += `<text x="${x}" y="5" fill="#f5a524" font-size="10.5" text-anchor="middle" font-family="ui-monospace,Consolas,monospace">Earth 9.81</text>`;
  }
  if (isNum(meas) && meas > 0) {
    const x = clampX(meas), c = statusInfo(a).color;
    svg += `<circle cx="${x}" cy="18" r="9" fill="${c}" opacity="0.25"/>`;
    svg += `<path d="M${x - 6} 6 L${x + 6} 6 L${x} 15 Z" fill="${c}"/>`;
    svg += `<line x1="${x}" x2="${x}" y1="12" y2="25" stroke="${c}" stroke-width="3" stroke-linecap="round"/>`;
  }
  return svg + `</svg>`;
}

// ------------------------------------------------------------------ physics cards strip
const LOCK_SVG = `<svg viewBox="0 0 12 12"><rect x="2" y="5" width="8" height="6" rx="1.2" fill="currentColor"/><path d="M4 5V3.6a2 2 0 0 1 4 0V5" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>`;

function renderCard(el, card, key, opts = {}) {
  el.className = "pcard";
  el.innerHTML = "";
  if (opts.hidden) {
    el.classList.add("hidden-law");
    el.append(
      h("div", { class: "pcard-top" }, h("span", { class: "pcard-key" }, key), h("span", { class: "pcard-name" }, "? Hidden law — probe required")),
      h("div", { class: "params" }, h("span", { class: "param" }, h("b", {}, "g"), "? m/s²"), h("span", { class: "param" }, h("b", {}, "e"), "?")),
      h("div", { class: "pcard-foot" }, h("span", { class: "pcard-world" }, h("i", { style: `background:${worldColor("dome")}` }), "dome · unknown law")),
    );
    return;
  }
  if (!card) {
    const rej = gateRejected(opts.probe);
    el.classList.add("empty");
    if (rej) el.classList.add("rejected");
    el.append(h("div", { class: "pcard-top" }, h("span", { class: "pcard-key" }, key),
      h("span", { class: "pcard-name", style: rej ? "" : "color:var(--dim)" }, rej ? "Probe rejected as Physics Card" : (opts.title || "Physics Card unavailable"))),
      h("div", { class: "pcard-foot" }, h("span", { class: "pcard-world", title: rej || "" }, rej ? gateReason(opts.probe) : (opts.placeholder || "No card yet"))));
    return;
  }
  const params = card.params || {};
  const isRef = String(card.calibration_method || "").startsWith("reference");
  el.append(
    h("div", { class: "pcard-top" },
      h("span", { class: "pcard-key" }, key),
      h("span", { class: "pcard-name", title: card.notes || "" }, card.name || "Physics Card"),
      isRef ? h("span", { class: "ref-chip", title: card.notes || "Textbook law, not measured" }, "REFERENCE") : null,
      card.frozen !== false ? h("span", { class: "lock" + (isRef ? " lock-after" : ""), html: `${LOCK_SVG}FROZEN` }) : null),
    h("div", { class: "params" }, orderedParams(params).map((k) => paramChip(k, params[k], k === "g_mps2" || k === "decel_mps2"))),
    h("div", { class: "pcard-foot" },
      h("span", { class: "pcard-world" }, h("i", { style: `background:${worldColor(card.source_world)}` }), `${card.source_world || "—"} · ${card.law_type || "—"}`),
      h("span", {}, h("b", {}, "R² "), fmt(card.confidence_r2, 3)),
      isRef ? null : h("span", {}, h("b", {}, "px/m "), fmt(card.px_per_meter, 1)),
      card.calibration_method ? h("span", { class: "calib", title: card.calibration_method }, isRef ? "textbook value, not measured" : card.calibration_method) : null),
  );
  if (opts.revealed) el.classList.add("revealed");
}

function renderComposed(bundle, opts = {}) {
  const el = $("#composedBadge");
  const sc = scenarioById(bundle?.scenario_id) || currentScenario();
  const c = bundle?.composed;
  el.innerHTML = "";
  el.classList.toggle("empty", !c || !!opts.locked);
  if (!c || opts.locked) {
    el.append(h("div", { class: "composed-kicker" }, "COMPOSED LAW"),
      h("div", { class: "composed-title", style: "color:var(--dim)" }, opts.locked ? "Waiting for probe…" : (sc?.target?.title || "Not composed yet")),
      h("div", { class: "params" }, h("span", { class: "param" }, opts.locked ? "law unknown" : "no grounded script")));
    el.setAttribute("aria-expanded", "false");
    $("#derivationPop").hidden = true;
    return;
  }
  const exp = c.expected_params || {};
  const params = c.params || {};
  const chips = [];
  for (const k of orderedParams(exp)) chips.push(paramChip(k, exp[k], true));
  for (const k of ["launch_speed_mps", "launch_angle_deg", "restitution_e", "decel_mps2"]) {
    if (k in params && !(k in exp)) chips.push(paramChip(k, params[k]));
  }
  el.append(
    h("div", { class: "composed-kicker" }, h("span", {}, "COMPOSED LAW"), h("span", { class: "more" }, "derivation ▾")),
    h("div", { class: "composed-title" }, sc?.target?.title || c.target_world || "Composed script"),
    h("div", { class: "params" }, chips.slice(0, 5)),
  );
  // derivation popover
  const pop = $("#derivationPop");
  pop.innerHTML = "";
  const tl = c.timeline || {};
  pop.append(
    h("h4", {}, "DERIVATION"),
    (c.derivation || []).length ? h("ol", {}, (c.derivation || []).map((l) => h("li", {}, l))) : h("p", { class: "cap-prompt" }, "No derivation lines."),
    h("h4", {}, "GROUNDED PAN 2 PROMPT"),
    h("div", { class: "prompt" }, c.prompt || "—"),
    Object.keys(tl).length ? h("h4", {}, "TIMELINE") : null,
    Object.keys(tl).length ? h("div", { class: "kv" }, Object.entries(tl).map(([k, v]) => h("span", { class: "param" }, h("b", {}, k), fmt(v)))) : null,
    h("div", { class: "pcard-foot", style: "margin-top:12px" }, `cards: ${(c.card_ids || []).join(" + ") || "—"}`),
  );
}

function renderCards(bundle, opts = {}) {
  const sc = scenarioById(bundle?.scenario_id) || currentScenario();
  if (!bundle) {
    renderCard($("#cardA"), null, "A", { title: sc?.sources?.[0]?.card_name || "Card A", placeholder: sc?.sources?.[0]?.label || "No card" });
    renderCard($("#cardB"), null, "B", { title: sc?.sources?.[1]?.card_name || "Card B", placeholder: sc?.sources?.[1]?.label || "No card" });
    renderComposed(null);
    return;
  }
  if (bundle.kind === "mystery") {
    renderCard($("#cardA"), bundle.strike_card, "A");
    if (opts.hideProbe) renderCard($("#cardB"), null, "B", { hidden: true });
    else renderCard($("#cardB"), bundle.probe_card, "B", { revealed: opts.revealed });
    renderComposed(bundle, { locked: opts.hideProbe });
  } else {
    renderCard($("#cardA"), bundle.card_a, "A", { title: sc?.sources?.[0]?.card_name, placeholder: sc?.sources?.[0]?.label, probe: bundle.probe_a });
    renderCard($("#cardB"), bundle.card_b, "B", { title: sc?.sources?.[1]?.card_name, placeholder: sc?.sources?.[1]?.label, probe: bundle.probe_b });
    renderComposed(bundle);
  }
}

// ------------------------------------------------------------------ probe card gating + Verified Reference Cards
// training_grade: can this clip's measurement be trusted as a PAN-3 label? (null = audited before the gate existed)
function trainingGradeLine(a) {
  if (!a || a.training_grade === null || a.training_grade === undefined) return null;
  const how = a.track_method === "motion" ? "tracked by motion" : "tracked by colour";
  if (a.training_grade) return h("div", { class: "tgrade good", title: "No second ball, no pop-in or teleport, clean fit, confirmed scale" },
    h("b", {}, "Training grade"), ` · ${how}`);
  return h("div", { class: "tgrade bad" }, h("b", {}, "Not training grade"), ` · ${how} — `, (a.quality_issues || []).slice(0, 2).join("; "));
}

// card_gate: "accepted" | "rejected: <why>" | null (not a gated probe)
const gateRejected = (a) => (typeof a?.card_gate === "string" && a.card_gate.startsWith("rejected")) ? a.card_gate : null;
const gateReason = (a) => String(a?.card_gate || "").replace(/^rejected:\s*/, "")
  .replace(/\b([a-z]+_[a-z0-9_]+)\b/g, (m) => (PARAM_META[m] ? PARAM_META[m].sym : m)) || "violates the known law";

// GET /api/reference-card/{scenario}/{key}: Promise<PhysicsCard | null> (null = no known law / unavailable)
const refCardCache = new Map();
function referenceCard(scenarioId, key) {
  const id = `${scenarioId}/${key}`;
  if (!refCardCache.has(id)) {
    const p = api(`/api/reference-card/${encodeURIComponent(scenarioId)}/${encodeURIComponent(key)}`)
      .then((c) => (c && c.params ? c : null))
      .catch((e) => { if (e.status !== 404) refCardCache.delete(id); return null; });
    refCardCache.set(id, p);
  }
  return refCardCache.get(id);
}
const REF_LAW_KEYS = ["g_mps2", "decel_mps2", "restitution_e", "roll_decel_mps2"];
// "Moon g = 1.62 m/s²"
function referenceLawText(card) {
  const world = String(card?.source_world || "");
  const W = world ? world[0].toUpperCase() + world.slice(1) : "";
  const p = card?.params || {};
  const keys = orderedParams(p).filter((k) => REF_LAW_KEYS.includes(k));
  const law = (keys.length ? keys : orderedParams(p)).map((k) => `${paramSym(k)} = ${paramText(k, p[k])}`).join(", ");
  return `${W ? W + " " : ""}${law}`.trim();
}
const referenceButtonLabel = (card) => `Use Verified Reference Card (${referenceLawText(card)})`;

// One row per rejected probe of a compare bundle: reason, PAN-3 export, "use reference card" action.
function gateRows(bundle, { compact = false } = {}) {
  if (!bundle || bundle.kind === "mystery") return [];
  const sc = scenarioById(bundle.scenario_id);
  const rows = [];
  for (const key of ["A", "B"]) {
    const probe = bundle[`probe_${key.toLowerCase()}`];
    if (!gateRejected(probe)) continue;
    const src = sc?.sources?.find((s) => s.key === key);
    const btn = h("button", { class: "btn btn-sm btn-ref", type: "button", disabled: true, title: "Checking for a Verified Reference Card…" }, "Use Verified Reference Card…");
    referenceCard(bundle.scenario_id, key).then((card) => {
      if (!card) { btn.remove(); return; }
      btn.textContent = referenceButtonLabel(card);
      btn.title = `${card.name}: ${card.notes || "textbook law"} — re-runs the compare with source ${key} grounded on it (no new probe)`;
      btn.dataset.ready = "1";
      btn.disabled = state.jobRunning;
      btn.addEventListener("click", () => runLive({ referenceCards: [key], scenarioId: bundle.scenario_id, seed: bundle.seed }));
    });
    rows.push(h("div", { class: "gate-row" + (compact ? " compact" : "") },
      h("div", { class: "gate-text" },
        h("span", { class: "gate-title" }, `Probe ${key}${src ? " (" + src.label + ")" : ""} rejected as Physics Card`),
        h("span", { class: "gate-why", title: probe.card_gate }, gateReason(probe))),
      h("div", { class: "gate-actions" },
        probe.rejected_sample_url
          ? h("a", { class: "btn btn-sm btn-danger", href: probe.rejected_sample_url, download: `pan3_rejected_${probe.run_id}.json` }, "Export as PAN-3 Rejected Sample")
          : null,
        btn)));
  }
  return rows;
}

function renderGate(bundle) {
  const el = $("#gateStrip");
  const rows = gateRows(bundle);
  el.innerHTML = "";
  el.hidden = !rows.length;
  if (rows.length) el.append(...rows);
  fitSoon();
}

// "Ground B on Verified Reference Card" toggle next to Run Live: only when the scenario's B has a known law
async function renderRefToggle() {
  const wrap = $("#refChkWrap");
  const sc = currentScenario();
  wrap.hidden = true;
  if (!sc || sc.kind === "mystery") return;
  const id = sc.id;
  const card = await referenceCard(id, "B");
  if (state.scenarioId !== id) return;
  wrap.hidden = !card;
  if (card) wrap.title = `${card.name}: ${referenceLawText(card)} — textbook law instead of a live probe of source B`;
  else $("#refChk").checked = false;
}

function snapCards() {
  const target = $("#composedBadge").getBoundingClientRect();
  const tcx = target.left + target.width / 2;
  for (const id of ["#cardA", "#cardB"]) {
    const el = $(id);
    const r = el.getBoundingClientRect();
    el.style.setProperty("--dx", `${tcx - (r.left + r.width / 2)}px`);
    el.classList.remove("snap");
    void el.offsetWidth; // restart animation
    el.classList.add("snap");
  }
  const cb = $("#composedBadge");
  cb.classList.remove("snap");
  void cb.offsetWidth;
  cb.classList.add("snap");
  setTimeout(() => { for (const id of ["#cardA", "#cardB", "#composedBadge"]) $(id).classList.remove("snap"); }, 900);
}

// ------------------------------------------------------------------ bottom bar: captions, export, meta
function renderCaptions(bundle) {
  const box = $("#captions");
  box.innerHTML = "";
  if (!bundle) { box.append(h("div", { class: "cap" }, "No bundle loaded.")); return; }
  const items = [];
  if (bundle.kind === "mystery" && bundle.probe) items.push(["CLIP 1 · PROBE", bundle.probe, ""]);
  items.push([bundle.kind === "mystery" ? "VANILLA · BLIND SHOT" : "VANILLA PAN 2", bundle.vanilla, "vanilla"]);
  items.push([bundle.kind === "mystery" ? "TRANSPLANTED · CHAINED SHOT" : "TRANSPLANTED PAN 2", bundle.transplanted, ""]);
  for (const [title, a, cls] of items) {
    const rs = a?.rewrite_status || "unknown";
    box.append(h("div", { class: "cap" },
      h("div", { class: "cap-head" }, h("h5", {}, title),
        h("span", { class: `chip chip-sm ${rs === "ok" ? "chip-verified" : rs === "fallback_raw" ? "chip-violation" : "chip-inconclusive"}` }, `rewrite: ${rs}`)),
      h("div", { class: "cap-label" }, "PAN 2 LLM CAPTION (timed script)"),
      h("div", { class: `cap-caption ${cls}` }, a?.llm_caption || "—"),
      h("div", { class: "cap-label" }, "PROMPT SENT"),
      h("div", { class: "cap-prompt" }, a?.prompt || "—"),
    ));
  }
}

function renderExport(bundle) {
  const btn = $("#exportBtn"), note = $("#exportNote");
  const ok = !!(bundle && bundle.pair_exportable && bundle.pair_id);
  btn.disabled = !ok;
  const n = bundle?.pair_note || (bundle ? (ok ? "" : "Pair not exportable for this bundle.") : "Load or generate a bundle first.");
  note.textContent = n;
  note.title = n;
  btn.title = ok ? `Download pan3_pair_${bundle.pair_id}.json` : n;
}

function renderMeta(bundle) {
  const m = $("#bundleMeta");
  if (!bundle) { m.textContent = ""; return; }
  const when = bundle.created_at ? bundle.created_at.replace("T", " ").replace(/\+00:00$/, "Z") : "—";
  m.textContent = `bundle seed ${bundle.seed ?? "—"} · ${bundle.backend || "—"} · ${when}`;
  m.title = bundle.bundle_id || "";
}

async function exportPair() {
  const b = state.bundle;
  if (!b?.pair_exportable || !b.pair_id) return;
  try {
    let blob;
    if (FIXTURES) {
      const pair = {
        pair_id: b.pair_id, created_at: b.created_at, scenario_id: b.scenario_id, backend: b.backend,
        starting_image: null, composed_cards: [b.card_a || b.strike_card, b.card_b || b.probe_card].filter(Boolean),
        seed: b.seed, vanilla_prompt: b.vanilla?.prompt || "", grounded_prompt: b.composed?.prompt || "",
        rejected_clip: b.vanilla?.clip_url || "", verified_clip: b.transplanted?.clip_url || "",
        rejected_run_id: b.vanilla?.run_id || "", verified_run_id: b.transplanted?.run_id || "",
        rejected_status: b.vanilla?.status, verified_status: b.transplanted?.status,
        violation_timestamp_s: b.vanilla?.first_violation_s ?? null, measured_vs_expected: {},
        conditioning_note: "FIXTURE EXPORT (offline dev)",
      };
      blob = new Blob([JSON.stringify(pair, null, 2)], { type: "application/json" });
    } else {
      const res = await fetch(`/api/export-pair/${encodeURIComponent(b.pair_id)}`, { cache: "no-store" });
      if (!res.ok) {
        let d = `${res.status} ${res.statusText}`;
        try { const j = await res.json(); if (j?.detail) d = j.detail; } catch { /* ignore */ }
        throw new Error(d);
      }
      blob = await res.blob();
    }
    const url = URL.createObjectURL(blob);
    const a = h("a", { href: url, download: `pan3_pair_${b.pair_id}.json` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast(`Exported pan3_pair_${b.pair_id}.json`, "ok", 3000);
  } catch (e) {
    toast(`Export failed: ${e.message}`);
  }
}

// ------------------------------------------------------------------ stage modes
function setMode(mode) {
  if (mode !== state.mode) { cancelFix(); closeFixMenus(); }
  state.mode = mode;
  fitSoon();
  $("#emptyState").hidden = mode !== "empty";
  $("#split").hidden = mode === "empty";
  $("#transport").hidden = mode === "empty";
  $("#split").classList.toggle("single", mode === "probe");
  if (mode === "probe") {
    setSide("R", null, "");
    sides.R.video.pause();
  }
}

function showSplit(bundle) {
  const mystery = bundle.kind === "mystery";
  setMode("split");
  setSide("L", bundle.vanilla, mystery ? "VANILLA · BLIND SHOT" : "VANILLA PAN 2");
  setSide("R", bundle.transplanted, mystery ? "TRANSPLANTED · CHAINED" : "TRANSPLANTED PAN 2");
}

function renderEmpty(sc, loading = false) {
  setMode("empty");
  const box = $("#emptyState");
  box.innerHTML = "";
  if (loading) {
    box.append(h("div", { class: "spinner", style: "width:28px;height:28px;border-width:3px" }), h("p", {}, "Loading cached bundle…"));
    return;
  }
  box.append(
    h("div", { class: "tagline" }, sc?.tagline || ""),
    h("h2", {}, sc?.title || "No scenario"),
    h("p", {}, sc?.description || ""),
    h("button", { class: "btn btn-primary btn-lg", onclick: () => runLive() }, "Generate"),
    h("div", { class: "hint" }, `No cached run yet — this renders PAN 2 clips live (seed ${$("#seedInput").value}).`),
  );
}

// ------------------------------------------------------------------ mystery story
function setBanner(kind, bundle) {
  const el = $("#mysteryBanner");
  document.body.classList.toggle("has-banner", !!kind);
  fitSoon();
  if (!kind) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  el.innerHTML = "";
  el.classList.toggle("solved", kind === "solved");
  const amb = bundle?.ambiguity || {};
  const sc = currentScenario();
  if (kind === "ambiguous" || kind === "probing") {
    el.append(
      h("div", { class: "mb-status" }, amb.status || "AMBIGUOUS — PROBE REQUIRED"),
      h("div", { class: "mb-reason" }, amb.reason || sc?.description || "The world's physics are unknown; a probe clip must measure them first.",
        kind === "probing" ? h("small", {}, "Step 1 / 2 — rendering a drop probe to measure the hidden law…") : null),
      h("div", { class: "mb-actions" },
        kind === "ambiguous" && bundle
          ? h("button", { class: "btn btn-amber", onclick: () => runStory(state.bundle) }, "Run 2-Step Chained Probe → Shot") : null,
        kind === "ambiguous" && bundle ? h("button", { class: "btn btn-ghost", onclick: () => finishStory(state.bundle, false) }, "Skip to result") : null,
        kind === "probing" ? h("button", { class: "btn btn-ghost", onclick: () => fireEnded() }, "Skip ▸") : null,
        kind === "ambiguous" && !bundle ? h("button", { class: "btn btn-amber", onclick: () => runLive() }, "Run 2-Step Chained Probe → Shot") : null),
    );
  } else {
    const g = bundle?.probe_card?.params?.g_mps2;
    const lf = bundle?.chain?.last_frame_url || bundle?.probe?.last_frame_url || "";
    const thumb = h("div", { class: "thumb" }, "last_frame");
    if (lf) {
      const img = h("img", { src: lf, alt: "Clip 1 last frame" });
      img.addEventListener("error", () => img.remove());
      thumb.prepend(img);
    }
    el.append(
      h("div", { class: "mb-status" }, "SOLVED"),
      h("div", { class: "mb-reason" }, `Hidden law identified: g = ${fmt(g)} m/s²`,
        h("small", {}, bundle?.chain?.starting_frame_uploaded === false ? "Chained shot rendered (starting frame upload not confirmed)." : "The shot is scripted with the measured law and rendered from the probe's final frame.")),
      h("div", { class: "chain-thumb" }, thumb, h("div", {}, h("b", {}, "Clip 2 chained"), h("br"), "from Clip 1 last_frame.png")),
      h("div", { class: "mb-actions" }, h("button", { class: "btn btn-ghost", onclick: () => runStory(state.bundle) }, "Replay story")),
    );
  }
}

function showReveal(card) {
  const el = $("#reveal");
  const g = card?.params?.g_mps2;
  el.innerHTML = "";
  el.append(h("div", { class: "reveal-card" },
    h("div", { class: "reveal-kicker" }, "LAW IDENTIFIED"),
    h("div", { class: "reveal-big" }, isNum(g) ? `g = ${fmt(g)} m/s²` : "law extracted"),
    h("div", { class: "reveal-sub" }, `${card?.name || "Physics Card"} · ${card?.source_world || "dome"} · R² ${fmt(card?.confidence_r2, 3)} · frozen`),
    h("div", { class: "params" }, orderedParams(card?.params || {}).map((k) => paramChip(k, card.params[k], k === "g_mps2"))),
  ));
  el.hidden = false;
}
const hideReveal = () => { $("#reveal").hidden = true; };

function enterMysteryReady(bundle) {
  state.story.token++;
  state.story.phase = "ready";
  hideReveal();
  setBanner("ambiguous", bundle);
  renderCards(bundle, { hideProbe: true });
  setMode("probe");
  setSide("L", bundle?.probe || null, "CLIP 1 · PROBE DROP", { sealed: true });
  pause();
  seek(0);
}

async function runStory(bundle) {
  if (!bundle) return;
  const token = ++state.story.token;
  const alive = () => token === state.story.token && state.scenarioId === bundle.scenario_id;
  // a manual tracking fix may have replaced the bundle mid-story: continue with the fresh one
  const fresh = () => state.bundles.get(bundle.scenario_id) || bundle;
  hideReveal();
  // (a) probe clip full width
  state.story.phase = "probe";
  setBanner("probing", bundle);
  renderCards(bundle, { hideProbe: true });
  setMode("probe");
  setSide("L", bundle.probe, "CLIP 1 · PROBE DROP", { sealed: true });
  setLoop(false);
  seek(0);
  await new Promise((resolve) => { clock.onEnded = resolve; play(); });
  if (!alive()) return;
  bundle = fresh();
  pause();
  // (b) reveal the extracted card
  state.story.phase = "reveal";
  unsealSide("L");
  showReveal(bundle.probe_card);
  renderCards(bundle, { revealed: true });
  await sleep(2300);
  if (!alive()) return;
  bundle = fresh();
  // (c) solved + chain thumbnail
  state.story.phase = "solved";
  setBanner("solved", bundle);
  hideReveal();
  await sleep(500);
  if (!alive()) return;
  bundle = fresh();
  finishStory(bundle, true);
}

function finishStory(bundle, animate) {
  if (!bundle) return;
  state.story.token++;
  state.story.phase = "done";
  clock.onEnded = null;
  hideReveal();
  setBanner("solved", bundle);
  renderCards(bundle, {});
  showSplit(bundle);
  setLoop(true);
  seek(0);
  if (animate) { snapCards(); setTimeout(play, 450); }
}

// ------------------------------------------------------------------ bundle loading
// keepView: refresh in place after a manual tracking fix — no card snap, no story restart,
// stay on the probe view if it is showing (unsealed), keep loop/playback time.
function loadBundle(bundle, { animate = true, story = false, keepView = false } = {}) {
  state.bundle = bundle;
  fitSoon();
  if (bundle?.scenario_id) state.bundles.set(bundle.scenario_id, bundle);
  renderExport(bundle);
  renderMeta(bundle);
  renderCaptions(bundle);
  renderGate(bundle);
  if (bundle?.seed != null) $("#seedInput").value = bundle.seed;
  if (keepView && bundle) {
    if (bundle.kind === "mystery" && state.mode === "probe") {
      renderCards(bundle, {});
      setSide("L", bundle.probe || null, "CLIP 1 · PROBE DROP");
    } else {
      renderCards(bundle, {});
      showSplit(bundle);
    }
    return;
  }
  if (bundle?.kind === "mystery") {
    if (story) { runStory(bundle); return; }
    enterMysteryReady(bundle);
    return;
  }
  state.story.token++;
  setBanner(null);
  hideReveal();
  renderCards(bundle);
  showSplit(bundle);
  setLoop(true);
  pause();
  seek(0);
  if (animate) requestAnimationFrame(() => snapCards());
}

async function selectScenario(id) {
  if (!scenarioById(id)) return;
  state.scenarioId = id;
  state.story.token++;
  cancelFix();
  closeFixMenus();
  window.scrollTo(0, 0);
  clock.onEnded = null;
  for (const b of document.querySelectorAll("#scenarioSeg button")) b.classList.toggle("active", b.dataset.id === id);
  const sc = scenarioById(id);
  $("#derivationPop").hidden = true;
  $("#composedBadge").setAttribute("aria-expanded", "false");
  renderRefToggle();
  const cached = state.bundles.get(id);
  if (cached) loadBundle(cached, { animate: true });
  else {
    state.bundle = null;
    renderCards(null);
    renderGate(null);
    renderExport(null);
    renderMeta(null);
    renderCaptions(null);
    setBanner(sc.kind === "mystery" ? "ambiguous" : null, null);
    renderEmpty(sc, true);
  }
  try {
    const b = await api(`/api/scenario/${encodeURIComponent(id)}/latest`);
    if (state.scenarioId !== id) return;
    if (!cached || cached.bundle_id !== b?.bundle_id) loadBundle(b, { animate: true });
  } catch (e) {
    if (state.scenarioId !== id) return;
    if (e.status === 404) {
      if (!cached) {
        if (sc.kind === "mystery") { setBanner("ambiguous", null); renderCards(null); renderCard($("#cardB"), null, "B", { hidden: true }); }
        renderEmpty(sc);
      }
    } else {
      toast(`Could not load ${sc.title}: ${e.message}`);
      if (!cached) renderEmpty(sc);
    }
  }
}

// ------------------------------------------------------------------ jobs
function renderJob(title, job, err) {
  const p = $("#jobPanel");
  p.hidden = false;
  p.innerHTML = "";
  const st = job?.status || "running";
  const head = h("div", { class: "job-head" },
    st === "running" ? h("div", { class: "spinner" }) : h("span", { class: `chip chip-sm ${st === "done" ? "chip-verified" : "chip-violation"}` }, st.toUpperCase()),
    h("h4", {}, title),
    st !== "running" ? h("button", { class: "x", title: "Close", onclick: () => { p.hidden = true; } }, "×") : null);
  const steps = h("ul", { class: "job-steps" }, (job?.steps || []).map((s) =>
    h("li", { class: s.status },
      s.status === "running" ? h("div", { class: "spinner" }) : h("span", { class: "ic" }, s.status === "done" ? "✓" : s.status === "error" ? "!" : ""),
      h("div", {}, s.name, s.detail ? h("span", { class: "detail" }, s.detail) : null))));
  p.append(head, (job?.steps || []).length ? steps : h("div", { class: "job-foot" }, "Waiting for the backend…"));
  if (job?.error || err) p.append(h("div", { class: "job-err" }, job?.error || err));
  // probe card gating on the job result (compare bundle, or a {card, audit} probe result)
  const res = job?.status === "done" ? job.result : null;
  if (res) {
    let gb = res.kind === "compare" ? res : null;
    if (!gb && res.audit && gateRejected(res.audit)) {
      const m = String(res.audit.label || "").match(/^(.+)-probe([AB])$/);
      if (m) gb = { kind: "compare", scenario_id: m[1], seed: res.audit.seed, [`probe_${m[2].toLowerCase()}`]: res.audit };
    }
    const rows = gateRows(gb, { compact: true });
    if (rows.length) p.append(h("div", { class: "job-gate" }, rows));
  }
  if (job?.job_id) p.append(h("div", { class: "job-foot" }, `job ${job.job_id}`));
}

async function pollJob(jobId, title) {
  let misses = 0;
  for (;;) {
    let job;
    try {
      job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
      misses = 0;
    } catch (e) {
      misses++;
      renderJob(title, { job_id: jobId, status: "running", steps: [] }, `poll failed (${misses}): ${e.message}`);
      if (misses >= 5 || e.status === 404) throw e;
      await sleep(1000);
      continue;
    }
    renderJob(title, job);
    if (job.status === "done") return job;
    if (job.status === "error") { const err = new ApiError(500, job.error || "job failed"); err.job = job; throw err; }
    await sleep(1000);
  }
}

function setRunning(on) {
  state.jobRunning = on;
  $("#runBtn").disabled = on;
  $("#runBtn").textContent = on ? "Running…" : "Run Live";
  $("#socialBtn").disabled = on;
  for (const b of document.querySelectorAll(".btn-ref[data-ready]")) b.disabled = on;
  const bb = $("#benchRunBtn");
  if (bb) { bb.disabled = on; bb.textContent = on ? "Running…" : "Run benchmark"; }
}

// opts.referenceCards: ground these sources on Verified Reference Cards (the "use reference card" action;
// forces reuse_cards: true). Without it, the Run Live toggle may add ["B"].
async function runLive(opts = {}) {
  if (state.jobRunning) return;
  if (opts instanceof Event) opts = {};
  const sc = opts.scenarioId ? scenarioById(opts.scenarioId) : currentScenario();
  if (!sc) return;
  const seed = isNum(opts.seed) ? opts.seed : Math.max(0, parseInt($("#seedInput").value, 10) || sc.default_seed || 1000);
  const mystery = sc.kind === "mystery";
  let refs = Array.isArray(opts.referenceCards) ? opts.referenceCards.slice() : null;
  const reuse = refs ? true : !$("#reprobeChk").checked;
  if (!refs && !mystery && !$("#refChkWrap").hidden && $("#refChk").checked) refs = ["B"];
  const refTxt = refs?.length ? ` · reference card ${refs.join("+")}` : "";
  const title = `${mystery ? "Chained probe → shot" : "Compare"} · ${sc.title} · seed ${seed}${reuse ? "" : " · re-probe"}${refTxt}`;
  setRunning(true);
  renderJob(title, { status: "running", steps: [] });
  if (mystery) { setBanner("probing", state.bundle); }
  try {
    const body = { scenario_id: sc.id, seed, reuse_cards: reuse };
    if (refs?.length) body.reference_cards = refs;
    const { job_id } = mystery
      ? await api("/api/run-mystery-chain", { method: "POST", body: { seed, reuse_cards: reuse } })
      : await api("/api/run-compare", { method: "POST", body });
    if (!job_id) throw new ApiError(500, "backend returned no job_id");
    const job = await pollJob(job_id, title);
    if (!job.result) throw new ApiError(500, "job finished without a result");
    if (state.scenarioId === sc.id) loadBundle(job.result, { animate: true, story: mystery });
    else state.bundles.set(sc.id, job.result);
    toast(`${sc.title}: run complete`, "ok", 3000);
    setTimeout(() => { if (!state.jobRunning && !$("#jobPanel .gate-row")) $("#jobPanel").hidden = true; }, 4000);
  } catch (e) {
    toast(`Run failed: ${e.message}`);
    renderJob(title, e.job || { status: "error", steps: [] }, e.job ? null : e.message);
    if (mystery && state.scenarioId === sc.id) setBanner("ambiguous", state.bundle);
  } finally {
    setRunning(false);
  }
}

// ------------------------------------------------------------------ fix tracking (manual repair of messy live clips)
function closeFixMenus(exceptKey = null) {
  for (const s of Object.values(sides)) {
    if (s.key === exceptKey || !s.fixMenu) continue;
    s.fixMenu.hidden = true;
    s.fixBtn.setAttribute("aria-expanded", "false");
  }
}
function toggleFixMenu(key) {
  const s = sides[key];
  const open = s.fixMenu.hidden;
  closeFixMenus(key);
  s.fixMenu.hidden = !open;
  s.fixBtn.setAttribute("aria-expanded", String(open));
}

// role of the run shown on a side (for patching state.bundle when the response has no bundle)
function sideRole(s) {
  if (state.mode === "probe") return "probe";
  return s.key === "L" ? "vanilla" : "transplanted";
}

// Reference length to pre-fill: target ref_m, else 1.0 m scale bar (top views), else 1.0 for probes.
function defaultRefLength(s) {
  if (sideRole(s) === "probe") return 1.0;
  const cal = currentScenario()?.target?.calibration || {};
  if (isNum(cal.ref_m) && cal.ref_m > 0) return cal.ref_m;
  if (cal.view === "top") return 1.0;
  return 2.0; // side views: the 2 m flagstick
}

// display (client) coordinates -> video pixel coordinates, with the same letterbox math as the overlay
function eventToVideo(s, e) {
  const rect = s.canvas.getBoundingClientRect();
  const r = displayRect(s);
  const dx = (e.clientX - rect.left) * (rect.width ? r.w / rect.width : 1);
  const dy = (e.clientY - rect.top) * (rect.height ? r.h / rect.height : 1);
  const x = (dx - r.ox) / r.sc, y = (dy - r.oy) / r.sc;
  return { x, y, inside: x >= 0 && y >= 0 && x <= r.vw && y <= r.vh };
}

function startFix(key, mode) {
  const s = sides[key];
  closeFixMenus();
  if (!s.audit?.run_id) { toast("No run on this side to fix."); return; }
  cancelFix();
  pause();
  if (mode === "calibrate") seek(0);
  Object.assign(fix, { key, mode, pts: [], hover: null, busy: false });
  if (mode === "calibrate") fix.length = defaultRefLength(s);
  s.wrap.classList.add("picking");
  buildFixBar(s);
}

function cancelFix() {
  if (!fix.key) return;
  const s = sides[fix.key];
  s.wrap.classList.remove("picking");
  s.fixBar.hidden = true;
  s.fixBar.innerHTML = "";
  Object.assign(fix, { key: null, mode: null, pts: [], hover: null, busy: false, els: null });
}

function buildFixBar(s) {
  const bar = s.fixBar;
  bar.innerHTML = "";
  bar.hidden = false;
  const step = h("span", { class: "fb-step" });
  const cancel = h("button", { type: "button", class: "fb-cancel", title: "Cancel (Esc)", onclick: () => cancelFix() }, "Cancel");
  if (fix.mode === "calibrate") {
    const inp = h("input", { type: "number", min: "0.01", step: "0.1", value: String(fix.length), "aria-label": "Reference length in metres", class: "mono" });
    inp.addEventListener("input", () => { const v = parseFloat(inp.value); if (isNum(v)) fix.length = v; });
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); });
    bar.append(step, h("span", { class: "fb-text" }, "Click both ends of a reference of known length"),
      h("span", { class: "fb-sep" }, "·"), h("label", { class: "fb-len" }, "length ", inp, " m"),
      h("span", { class: "fb-sep" }, "·"), cancel);
  } else {
    bar.append(step, h("span", { class: "fb-text" }, "Click the centre of the ball"),
      h("span", { class: "fb-sep" }, "·"), h("span", { class: "fb-hint" }, "← → step frames"),
      h("span", { class: "fb-sep" }, "·"), cancel);
  }
  fix.els = { step };
  updateFixBar();
}

function updateFixBar() {
  if (!fix.key || !fix.els) return;
  const s = sides[fix.key];
  s.fixBar.classList.toggle("busy", fix.busy);
  const st = fix.els.step;
  st.innerHTML = "";
  if (fix.busy) st.append(h("span", { class: "spinner" }), "Re-measuring…");
  else st.textContent = fix.mode === "calibrate" ? `${Math.min(fix.pts.length, 2)}/2` : "1 click";
}

function onFixPointer(s, e) {
  if (fix.key !== s.key) return;
  const p = eventToVideo(s, e);
  fix.hover = p.inside ? { x: p.x, y: p.y } : null;
}

function onFixClick(s, e) {
  if (fix.key !== s.key || fix.busy) return;
  e.preventDefault();
  const p = eventToVideo(s, e);
  if (!p.inside) { toast("Click inside the video frame.", "info", 2200); return; }
  const pt = [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10];
  if (fix.mode === "calibrate") {
    if (fix.pts.length >= 2) fix.pts = [];
    fix.pts.push(pt);
    updateFixBar();
    if (fix.pts.length < 2) return;
    const [p1, p2] = fix.pts;
    const dpx = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
    const L = fix.length;
    if (!isNum(L) || L <= 0) { toast("Enter a positive reference length in metres."); fix.pts = [p1]; updateFixBar(); return; }
    if (dpx < 5) { toast("The two points are too close — click both ends of the reference."); fix.pts = [p1]; updateFixBar(); return; }
    submitFix(s, "calibrate", { p1, p2, length_m: L }, { lengthM: L, dpx });
  } else {
    fix.pts = [pt];
    const t = usable(s) ? s.video.currentTime : clock.t;
    submitFix(s, "ball-color", { t: Math.round(t * 1000) / 1000, x: pt[0], y: pt[1], apply_to_future: true }, {});
  }
}

// "g = 1.63 m/s² · VERIFIED"
function auditSummary(a) {
  if (!a) return "";
  const pp = a.primary_param || "";
  const m = a.measured_params?.[pp];
  const si = statusInfo(a);
  const val = a.status !== "INCONCLUSIVE" && isNum(m) ? `${paramSym(pp)} = ${paramText(pp, m)} · ` : "";
  return `${val}${si.label}`;
}

async function submitFix(s, kind, body, info) {
  const runId = s.audit.run_id;
  fix.busy = true;
  updateFixBar();
  try {
    const res = await api(`/api/runs/${encodeURIComponent(runId)}/${kind}`, { method: "POST", body });
    if (fix.key === s.key) cancelFix();
    applyFixResult(s, runId, res);
    const a = res?.audit;
    if (kind === "calibrate") {
      const ppm = isNum(res?.px_per_meter) ? ` → ${fmt(res.px_per_meter, 1)} px/m` : "";
      toast(`Re-measured: ${auditSummary(a)} (manual 2-point, ${+info.lengthM.toFixed(3)} m = ${Math.round(info.dpx)} px${ppm})`,
        a?.status === "INCONCLUSIVE" ? "info" : "ok", 7000);
    } else {
      const hsv = res?.hsv;
      const sv = Array.isArray(hsv?.sampled_hsv) ? hsv.sampled_hsv.map((v) => Math.round(v)) : null;
      const cov = isNum(hsv?.frame_coverage) ? ` · seen in ${Math.round(hsv.frame_coverage * 100)}% of frames` : "";
      toast(`Ball colour set${sv ? ` (H ${sv[0]} S ${sv[1]} V ${sv[2]})` : ""}${hsv?.applies_to_future_runs ? " — also used for future runs" : ""}${cov} · ${auditSummary(a)}`,
        a?.status === "INCONCLUSIVE" ? "info" : "ok", 7000);
      refreshTrackingDefaults();
    }
  } catch (e) {
    toast(`${kind === "calibrate" ? "Calibration" : "Ball colour pick"} failed: ${e.message}`, "error", 7000);
    if (fix.key === s.key) { fix.busy = false; fix.pts = []; updateFixBar(); } // stay in the tool: retry
  }
}

async function resetFix(key) {
  const s = sides[key];
  closeFixMenus();
  if (!s.audit?.run_id) return;
  if (fix.key === key) cancelFix();
  const runId = s.audit.run_id;
  try {
    const res = await api(`/api/runs/${encodeURIComponent(runId)}/reset-tracking`, { method: "POST", body: {} });
    applyFixResult(s, runId, res);
    toast(`Tracking fixes cleared · ${auditSummary(res?.audit)}`, "ok", 5000);
  } catch (e) {
    toast(`Reset failed: ${e.message}`, "error", 7000);
  }
}

function applyFixResult(s, runId, res) {
  const t = clock.t;
  const b = res?.bundle;
  if (b && b.scenario_id) state.bundles.set(b.scenario_id, b);
  if (b && b.scenario_id && b.scenario_id === state.scenarioId) {
    loadBundle(b, { keepView: true });
  } else if (res?.audit && s.audit?.run_id === runId) {
    s.audit = res.audit;
    s.sealed = false; // a manual fix unseals the probe
    renderChip(s);
    renderVerifier(s);
    const role = res.role || sideRole(s);
    if (state.bundle && state.bundle[role]?.run_id === runId) {
      state.bundle[role] = res.audit;
      renderCaptions(state.bundle);
    }
  }
  seek(t);
}

// topbar chip: a custom ball colour is active for new runs
async function refreshTrackingDefaults() {
  const chip = $("#colorChip");
  try {
    const d = await api("/api/tracking-defaults");
    const on = !!(d && typeof d === "object" && "hsv_lo" in d);
    chip.hidden = !on;
    if (on) chip.title = `Custom ball colour for tracking new runs · HSV lo ${JSON.stringify(d.hsv_lo)} hi ${JSON.stringify(d.hsv_hi ?? "?")}`;
  } catch {
    chip.hidden = true; // endpoint missing / offline: no chip
  }
}
async function clearTrackingDefaults() {
  try {
    await api("/api/tracking-defaults", { method: "DELETE" });
    $("#colorChip").hidden = true;
    toast("Custom ball colour cleared — new runs use the default", "ok", 3500);
  } catch (e) {
    toast(`Could not clear the ball colour: ${e.message}`);
  }
}

// ------------------------------------------------------------------ export 20 s X clip
async function exportSocial() {
  if (state.jobRunning) return;
  const sc = currentScenario();
  if (!sc) return;
  const btn = $("#socialBtn");
  const title = `X clip · ${sc.title}`;
  setRunning(true);
  btn.textContent = "Exporting…";
  renderJob(title, { status: "running", steps: [] });
  try {
    const { job_id } = await api("/api/export-social", { method: "POST", body: { scenario_id: sc.id, include_mystery: true } });
    if (!job_id) throw new ApiError(500, "backend returned no job_id");
    const job = await pollJob(job_id, title);
    const r = job.result;
    if (!r?.url) throw new ApiError(500, "export finished without a clip URL");
    const name = String(r.url).split("/").pop() || "x_clip.mp4";
    const a = h("a", { href: r.url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    const dims = isNum(r.width) && isNum(r.height) ? ` · ${r.width}×${r.height}` : "";
    toast(h("span", {}, `X clip ready (${isNum(r.duration_s) ? fmt(r.duration_s, 0) + " s" : "clip"}${dims}) — `,
      h("a", { href: r.url, download: name, class: "toast-link" }, `download ${name}`)), "ok", 12000);
    setTimeout(() => { if (!state.jobRunning) $("#jobPanel").hidden = true; }, 4000);
  } catch (e) {
    toast(`X clip export failed: ${e.message}`);
    renderJob(title, e.job || { status: "error", steps: [] }, e.job ? null : e.message);
  } finally {
    setRunning(false);
    btn.textContent = "Export 20 s X clip";
  }
}

// ------------------------------------------------------------------ freeze first violation
function freezeViolation() {
  if (state.mode === "empty") return;
  const candidates = state.mode === "probe" ? [sides.L.audit] : [sides.L.audit, sides.R.audit];
  let tv = null;
  for (const a of candidates) {
    if (!a || a.status !== "VIOLATION") continue;
    const t = isNum(a.first_violation_s) ? a.first_violation_s : isNum(a.first_violation_frame) ? a.first_violation_frame / (a.fps || 24) : null;
    if (t != null) { tv = t; break; }
  }
  if (tv == null) { toast("No violation detected in either clip — nothing to freeze.", "info", 3000); return; }
  pause();
  seek(tv);
  state.flashUntil = performance.now() + 1800;
}

// ------------------------------------------------------------------ benchmark tab
async function showTab(tab) {
  state.tab = tab;
  if (tab !== "console") { cancelFix(); closeFixMenus(); }
  for (const b of document.querySelectorAll(".tab")) b.classList.toggle("active", b.dataset.tab === tab);
  $("#consoleView").hidden = tab !== "console";
  $("#benchView").hidden = tab !== "benchmark";
  $("#auditView").hidden = tab !== "audit";
  if (tab !== "audit") pauseAuditVideos();
  if (tab === "benchmark") { pause(); await loadBenchmark(); }
  else if (tab === "audit") { pause(); await loadLiveAudit(); }
  else fitSoon();
}

async function loadBenchmark() {
  const v = $("#benchView");
  if (!state.benchmark) { v.innerHTML = ""; v.append(benchHead(null), h("div", { class: "empty-state" }, h("div", { class: "spinner" }), h("p", {}, "Loading benchmark…"))); }
  try {
    state.benchmark = await api("/api/benchmark");
    renderBenchmark(state.benchmark);
  } catch (e) {
    v.innerHTML = "";
    if (e.status === 404) {
      v.append(benchHead(null), h("div", { class: "empty-state" },
        h("h2", {}, "No benchmark yet"),
        h("p", {}, "Run every scenario across its benchmark seeds, vanilla vs transplanted, and score each clip with the physics verifier."),
        h("button", { class: "btn btn-primary btn-lg", onclick: runBenchmark }, "Run benchmark")));
    } else {
      toast(`Benchmark: ${e.message}`);
      v.append(benchHead(null), h("div", { class: "empty-state" }, h("h2", {}, "Benchmark unavailable"), h("p", {}, e.message)));
    }
  }
}

function benchHead(b) {
  return h("div", { class: "bench-head" },
    h("div", {}, h("h2", {}, "Verifier Benchmark"),
      h("div", { class: "sub" }, b ? `backend ${b.backend || "—"} · ${String(b.created_at || "").replace("T", " ")} · ${(b.rows || []).length} clips` : "vanilla vs transplanted, scored by the physics verifier")),
    h("div", { class: "spacer" }),
    h("button", { class: "btn btn-primary", id: "benchRunBtn", onclick: runBenchmark, disabled: state.jobRunning }, state.jobRunning ? "Running…" : "Run benchmark"));
}

function renderBenchmark(b) {
  const v = $("#benchView");
  v.innerHTML = "";
  v.append(benchHead(b));
  const note = b.note || (b.backend === "mock" ? "SYNTHETIC — mock renderer" : "");
  if (note) v.append(h("div", { class: `note-banner ${/synthetic|mock/i.test(note) || b.backend === "mock" ? "amber" : ""}` }, note));
  const arms = b.arms || {};
  const maxErr = Math.max(1, ...Object.values(arms).map((a) => (isNum(a?.mean_error_pct) ? a.mean_error_pct : 0)));
  const armBox = h("div", { class: "arms" });
  for (const key of ["vanilla", "transplanted"]) {
    const a = arms[key];
    const box = h("div", { class: `arm ${key}` }, h("h3", {}, key === "vanilla" ? "VANILLA PAN 2" : "TRANSPLANTED PAN 2", h("small", {}, a ? `n = ${a.n}` : "no data")));
    if (a) {
      box.append(h("div", { class: "stack", title: "verified / violation / inconclusive" },
        h("div", { class: "bg-verified", style: `width:${a.pct_verified || 0}%` }),
        h("div", { class: "bg-violation", style: `width:${a.pct_violation || 0}%` }),
        h("div", { class: "bg-inconclusive", style: `width:${a.pct_inconclusive || 0}%` })));
      const row = (lbl, val, pct, cls, txt) => h("div", { class: "metric-row" },
        h("span", { class: "lbl" }, lbl), h("div", { class: "bar" }, h("i", { class: cls, style: `width:${Math.max(0, Math.min(100, pct || 0))}%` })),
        h("span", { class: "val" }, txt ?? (isNum(val) ? `${fmt(val, 1)}%` : "—")));
      box.append(
        row("% verified", a.pct_verified, a.pct_verified, "bg-verified"),
        row("% violation", a.pct_violation, a.pct_violation, "bg-violation"),
        row("% inconclusive", a.pct_inconclusive, a.pct_inconclusive, "bg-inconclusive"),
        row("mean error", a.mean_error_pct, isNum(a.mean_error_pct) ? (a.mean_error_pct / maxErr) * 100 : 0, "bg-error", isNum(a.mean_error_pct) ? `${fmt(a.mean_error_pct, 1)}%` : "—"));
    }
    armBox.append(box);
  }
  v.append(armBox);
  const rows = b.rows || [];
  const tbody = h("tbody", {}, rows.map((r) => {
    const si = statusInfo({ status: r.status, earth_prior_drift: false });
    const fi = faultInfo({ fault_source: r.fault_source });
    const sym = paramSym(r.primary_param), unit = paramUnit(r.primary_param);
    let err = r.physics_error_pct;
    if (isNum(r.measured) && isNum(r.expected) && r.expected !== 0) err = ((r.measured - r.expected) / r.expected) * 100;
    return h("tr", {},
      h("td", {}, scenarioById(r.scenario_id)?.title || r.scenario_id),
      h("td", { class: "num" }, r.seed ?? "—"),
      h("td", {}, h("span", { class: `arm-tag ${r.arm}` }, String(r.arm || "").toUpperCase())),
      h("td", {}, h("span", { class: `chip chip-sm chip-${si.cls}` }, si.label)),
      h("td", { class: "num" }, r.status === "INCONCLUSIVE" ? "—" : `${sym} ${fmt(r.measured)}`),
      h("td", { class: "num" }, `${fmt(r.expected)} ${unit}`),
      h("td", { class: "num", style: `color:${isNum(err) ? (Math.abs(err) <= TOL_PCT ? "var(--accent)" : "var(--red)") : "var(--dim)"}` },
        r.status === "INCONCLUSIVE" || !isNum(err) ? "—" : `${err >= 0 ? "+" : ""}${fmt(err, 1)}%`),
      h("td", {}, fi ? h("span", { class: `fault fault-${fi.cls}`, "data-tip": fi.tip }, fi.label) : h("span", { style: "color:var(--dim)" }, "—")));
  }));
  v.append(h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, ["Scenario", "Seed", "Arm", "Status", "Measured", "Expected", "Error", "Fault"].map((t, i) =>
      h("th", { class: [1, 4, 5, 6].includes(i) ? "num" : "" }, t)))),
    tbody)));
}

async function runBenchmark() {
  if (state.jobRunning) return;
  const title = "Benchmark · all scenarios";
  setRunning(true);
  renderJob(title, { status: "running", steps: [] });
  try {
    const { job_id } = await api("/api/benchmark/run", { method: "POST", body: {} });
    if (!job_id) throw new ApiError(500, "backend returned no job_id");
    const job = await pollJob(job_id, title);
    if (job.result) { state.benchmark = job.result; if (state.tab === "benchmark") renderBenchmark(job.result); }
    else if (state.tab === "benchmark") await loadBenchmark();
    toast("Benchmark complete", "ok", 3000);
  } catch (e) {
    toast(`Benchmark failed: ${e.message}`);
    renderJob(title, e.job || { status: "error", steps: [] }, e.job ? null : e.message);
  } finally {
    setRunning(false);
  }
}

// ------------------------------------------------------------------ Real FastPAN2 Audit tab
// Live (reactor) clips only, each with its own player. Overlay = the console's drawOverlay():
// measured arc + dashed cyan known-law path (expected_xy) + cyan ghost ball where the known law puts the ball now.
const liveAudit = { runs: null, cards: [], sig: "" };

const PLAIN_FAULT = {
  PERCEPTUAL_MMDIT: { label: "renderer ignored the plan", cls: "mmdit",
    tip: "PAN 2's LLM plan had the right physics; the MMDiT renderer did not follow it." },
  CONCEPTUAL_LLM: { label: "plan was wrong", cls: "llm",
    tip: "PAN 2's LLM plan itself scripted the wrong physics; the renderer drew a wrong plan." },
  TRACKING: { label: "tracking failed", cls: "tracking",
    tip: "The tracker could not measure this clip reliably, so no physics claim is made." },
};
const PLAY_SVG = `<svg class="i-play" viewBox="0 0 24 24" width="18" height="18"><path d="M7 4.5v15l13-7.5z" fill="currentColor"/></svg><svg class="i-pause" viewBox="0 0 24 24" width="18" height="18"><path d="M6 4h4.5v16H6zM13.5 4H18v16h-4.5z" fill="currentColor"/></svg>`;

// primary param, measured, known, SIGNED error % (physics_error_pct is absolute: never shown signed)
function auditNums(a) {
  const pp = a?.primary_param || "";
  const meas = a?.measured_params?.[pp], exp = a?.expected_params?.[pp];
  const err = isNum(meas) && isNum(exp) && exp !== 0 ? ((meas - exp) / exp) * 100 : null;
  return { pp, meas, exp, err };
}
function knownWorldName(pp, v) {
  if (pp !== "g_mps2" || !isNum(v)) return "";
  if (Math.abs(v - 1.62) <= 0.08) return "Moon";
  if (Math.abs(v - 9.81) <= 0.3) return "Earth";
  return "";
}
const runIdAsc = (x, y) => String(x.run_id).localeCompare(String(y.run_id));
function liveRunTitle(r) {
  const label = String(r.label || r.audit?.label || r.run_id || "");
  const m = label.match(/^(.+)-probe([AB])$/);
  const src = m ? scenarioById(m[1])?.sources?.find((s) => s.key === m[2]) : null;
  if (src) return `${src.label} probe`;
  const t = label.replace(/[-_]+/g, " ").trim();
  return t ? t[0].toUpperCase() + t.slice(1) : "Live clip";
}

// Largest overshoot + largest undershoot first (the contrast), then newest first.
function orderLiveRuns(runs) {
  const newest = runs.slice().sort((x, y) => runIdAsc(y, x));
  const errOf = (r) => auditNums(r.audit).err;
  const measured = newest.filter((r) => r.audit?.status === "VIOLATION" && isNum(errOf(r)));
  const over = measured.filter((r) => errOf(r) > 0).sort((x, y) => errOf(y) - errOf(x))[0];
  const under = measured.filter((r) => errOf(r) < 0).sort((x, y) => errOf(x) - errOf(y))[0];
  const lead = [over, under].filter(Boolean);
  return [...lead, ...newest.filter((r) => !lead.includes(r))];
}

// "3 live Moon Drop probes: g = 1.21, 4.87, 0.82 m/s² vs known 1.62 — PAN 2 does not hold lunar gravity even in a drop"
function liveSummary(runs) {
  const groups = new Map();
  for (const r of runs.slice().sort(runIdAsc)) {
    const a = r.audit;
    if (!a || a.status === "INCONCLUSIVE") continue;
    const n = auditNums(a);
    if (!isNum(n.meas) || !isNum(n.exp)) continue;
    const gk = `${n.pp}|${a.law_type}|${n.exp}`;
    if (!groups.has(gk)) groups.set(gk, { ...n, law: a.law_type, runs: [] });
    groups.get(gk).runs.push(r);
  }
  const lines = [];
  const sorted = [...groups.values()].sort((x, y) => y.runs.length - x.runs.length);
  for (const g of sorted) {
    const k = g.runs.length;
    const world = knownWorldName(g.pp, g.exp);
    const kind = `${world ? world + " " : ""}${g.law === "gravity" ? "Drop " : ""}probe${k === 1 ? "" : "s"}`;
    const vals = g.runs.map((r) => fmt(auditNums(r.audit).meas)).join(", ");
    const unit = paramUnit(g.pp);
    const nViol = g.runs.filter((r) => r.audit.status === "VIOLATION").length;
    const nOk = g.runs.filter((r) => r.audit.status === "VERIFIED").length;
    let verdict;
    if (nViol === k) {
      verdict = world === "Moon" && g.law === "gravity" ? "PAN 2 does not hold lunar gravity even in a drop"
        : `PAN 2 misses the known law in ${k === 1 ? "it" : "all " + k}`;
    } else if (nOk === k) verdict = `all within ±${TOL_PCT}% of the known law`;
    else verdict = `${nOk} of ${k} within ±${TOL_PCT}%`;
    lines.push({ text: `${k} live ${kind}: ${paramSym(g.pp)} = ${vals}${unit ? " " + unit : ""} vs known ${fmt(g.exp)} — ${verdict}`, bad: nViol > 0 });
  }
  const inc = runs.filter((r) => r.audit?.status === "INCONCLUSIVE");
  if (inc.length) {
    lines.push({ text: `${inc.length} more live clip${inc.length === 1 ? "" : "s"} inconclusive (${inc.map(liveRunTitle).join(", ")}): tracking failed, no physics claim`, minor: true });
  }
  return lines;
}

function parsePlan(caption) {
  const s = String(caption || "").trim();
  if (!s) return null;
  if (s[0] === "{") {
    try {
      const j = JSON.parse(s);
      if (Array.isArray(j?.events)) return { events: j.events };
    } catch { /* not JSON: plain text */ }
  }
  return { text: s };
}
const rangeText = (r) => String(r ?? "").replace(/\s*to\s*/i, "–").trim() + (r != null && !/s$/.test(String(r)) ? " s" : "");

function liveClipDur(c) {
  const v = c.video, a = c.audit;
  if (isNum(v.duration) && v.duration > 0) return v.duration;
  if (isNum(a?.n_frames) && a.n_frames > 1 && isNum(a.fps) && a.fps > 0) return (a.n_frames - 1) / a.fps;
  return 5;
}

function buildLiveCard(r, idx) {
  const a = r.audit || {};
  const inconclusive = a.status === "INCONCLUSIVE";
  const n = auditNums(a);
  const video = h("video", { muted: true, playsinline: true, preload: "auto", loop: true });
  video.muted = true;
  const canvas = h("canvas", { class: "overlay" });
  const ph = h("div", { class: "vplaceholder", hidden: true });
  const wrap = h("div", { class: "awrap" }, video, ph, canvas);
  const c = { key: `live${idx}`, run: r, audit: a, video, canvas, wrap, ph, inconclusive, flashUntil: 0, dragging: false, failed: false };
  if (a.clip_url) {
    video.addEventListener("error", () => {
      if (!video.getAttribute("src")) return;
      c.failed = true;
      ph.hidden = false;
      ph.textContent = "Clip unavailable — replaying tracked audit data";
    });
    video.src = a.clip_url;
  } else {
    ph.hidden = false;
    ph.textContent = "No clip URL in audit";
  }

  // per-clip transport
  const playBtn = h("button", { class: "btn btn-icon btn-icon-sm", type: "button", title: "Play / Pause", "aria-label": "Play / Pause", html: PLAY_SVG });
  playBtn.addEventListener("click", () => {
    if (video.paused) { for (const o of liveAudit.cards) if (o !== c) o.video.pause(); video.play().catch(() => {}); }
    else video.pause();
  });
  const scr = h("input", { type: "range", min: "0", max: "1000", step: "1", value: "0", "aria-label": "Scrub" });
  scr.addEventListener("input", () => {
    c.dragging = true;
    try { video.currentTime = (Number(scr.value) / 1000) * liveClipDur(c); } catch { /* not loaded */ }
  });
  const endDrag = () => { c.dragging = false; };
  scr.addEventListener("change", endDrag);
  scr.addEventListener("pointerup", endDrag);
  const tc = h("span", { class: "timecode mono" }, "0.00 / 0.00 s");
  const rates = h("div", { class: "seg-mini" }, [0.25, 0.5, 1].map((v) => {
    const b = h("button", { type: "button", class: v === 1 ? "on" : "" }, `${v}×`);
    b.addEventListener("click", () => {
      video.playbackRate = v;
      for (const x of rates.children) x.classList.toggle("on", x === b);
    });
    return b;
  }));
  const fv = !inconclusive && a.status === "VIOLATION" && isNum(a.first_violation_s)
    ? h("button", { class: "btn btn-sm btn-danger", type: "button", title: "Freeze at the first violation" }, `First violation ${fmt(a.first_violation_s)} s`)
    : null;
  fv?.addEventListener("click", () => {
    video.pause();
    try { video.currentTime = a.first_violation_s; } catch { /* ignore */ }
    c.flashUntil = performance.now() + 1800;
  });
  Object.assign(c, { playBtn, scr, tc });

  // chips
  const si = { VIOLATION: "violation", VERIFIED: "verified", INCONCLUSIVE: "inconclusive" }[a.status] || "none";
  const pf = PLAIN_FAULT[a.fault_source];
  const chips = h("div", { class: "achips" },
    h("span", { class: `chip chip-sm chip-${si}` }, a.status || "UNKNOWN"),
    a.earth_prior_drift ? h("span", { class: "chip chip-sm chip-drift", title: "The clip drifted back towards Earth gravity" }, "EARTH-PRIOR DRIFT") : null,
    pf ? h("span", { class: `fault fault-${pf.cls}`, "data-tip": pf.tip, tabindex: "0" }, h("span", { class: "fk" }, "FAULT"), pf.label) : null);

  // headline numbers (signed error)
  let headline = null;
  if (!inconclusive && isNum(n.meas)) {
    const sym = paramSym(n.pp), unit = paramUnit(n.pp);
    const ok = isNum(n.err) && Math.abs(n.err) <= TOL_PCT;
    headline = h("div", { class: "aheadline mono" },
      h("span", { class: "lbl" }, `Measured ${sym} = `), h("b", { class: ok ? "ok" : "bad" }, fmt(n.meas)), unit ? ` ${unit}` : "",
      isNum(n.exp) ? h("span", { class: "sep" }, "·") : null,
      isNum(n.exp) ? h("span", {}, h("span", { class: "lbl" }, "Known "), `${fmt(n.exp)}${unit ? " " + unit : ""}`) : null,
      isNum(n.err) ? h("span", { class: "sep" }, "·") : null,
      isNum(n.err) ? h("span", {}, h("span", { class: "lbl" }, "error "), h("b", { class: ok ? "ok" : "bad" }, `${n.err >= 0 ? "+" : ""}${fmt(n.err, 1)}%`)) : null);
  }

  // card gate
  let gate = null;
  if (gateRejected(a)) gate = h("div", { class: "agate bad" }, h("b", {}, "Rejected as Physics Card"), ` — ${gateReason(a)}`);
  else if (a.card_gate === "accepted") gate = h("div", { class: "agate good" }, h("b", {}, "Accepted"), " as Physics Card");

  const reason = a.violation_reason
    ? h("div", { class: "areason" }, inconclusive ? h("b", {}, "Inconclusive: ") : null, a.violation_reason,
      inconclusive ? " — no physics claim is made for this clip." : null)
    : (inconclusive ? h("div", { class: "areason" }, h("b", {}, "Inconclusive: "), "tracking or calibration failed — no physics claim is made.") : null);

  const grade = trainingGradeLine(a);

  const rej = r.rejected_sample_url || a.rejected_sample_url;
  const exportLink = rej ? h("a", { class: "btn btn-sm btn-danger", href: rej, download: `pan3_rejected_${r.run_id}.json`, title: "Download this clip as a PAN-3 rejected (negative) sample" }, "Export as PAN-3 Rejected Sample") : null;
  const thumbCap = r.starting_frame_composited ? "Frame 0: NASA photo, ball painted in (demo, not training data)" : "Frame 0: shared by both arms";
  const thumb = a.starting_image_url
    ? h("a", { class: "athumb", href: a.starting_image_url, target: "_blank", rel: "noopener", title: "Open frame 0" },
      h("img", { src: a.starting_image_url, alt: thumbCap, loading: "lazy" }), h("span", {}, thumbCap))
    : null;

  const meta = [
    a.calibration_method ? `calibration: ${a.calibration_method}` : null,
    isNum(a.fit_r2) ? `fit R² ${fmt(a.fit_r2, 3)}` : null,
    isNum(a.detection_ratio) ? `detected ${Math.round(a.detection_ratio * 100)}%` : null,
    a.seed != null ? `seed ${a.seed}` : null,
    r.label || a.label ? `run ${r.label || a.label}` : null,
  ].filter(Boolean).join("  ·  ");

  // PAN 2 plan (LLM caption)
  const plan = parsePlan(a.llm_caption);
  let planBox = null;
  if (plan) {
    const body = plan.events
      ? h("ol", { class: "aplan-events" }, plan.events.map((e) => h("li", {},
        h("span", { class: "t mono" }, rangeText(e?.time_range_sec)), String(e?.event_description ?? ""))))
      : h("div", { class: "aplan-text" }, plan.text);
    planBox = h("details", { class: "aplan" },
      h("summary", {}, "PAN 2 plan (LLM caption)", a.rewrite_status ? h("span", { class: "dimmed" }, ` · rewrite: ${a.rewrite_status}`) : null),
      body,
      a.prompt ? h("div", { class: "aplan-prompt" }, h("span", { class: "cap-label" }, "PROMPT SENT"), h("div", { class: "cap-prompt" }, a.prompt)) : null);
  }

  c.el = h("article", { class: `acard acard-${si}`, "data-run": r.run_id },
    h("div", { class: "acard-head" }, h("div", { class: "atitle", title: r.run_id }, liveRunTitle(r)), chips),
    wrap,
    h("div", { class: "amini" }, playBtn, scr, tc, rates, fv),
    headline, gate, grade, reason,
    (exportLink || thumb) ? h("div", { class: "aactions" }, exportLink, thumb) : null,
    meta ? h("div", { class: "ameta mono", title: meta }, meta) : null,
    planBox);
  return c;
}

function renderLiveAudit(runs) {
  const v = $("#auditView");
  pauseAuditVideos();
  for (const c of liveAudit.cards) { c.video.removeAttribute("src"); c.video.load(); }
  liveAudit.cards = [];
  v.innerHTML = "";
  v.append(liveAuditHead(runs));
  if (!runs.length) {
    v.append(h("div", { class: "empty-state" }, h("h2", {}, "No live clips yet"),
      h("p", {}, "Live FastPAN2 (reactor) clips appear here with their physics audits once they have been rendered and tracked.")));
    return;
  }
  const sum = liveSummary(runs);
  if (sum.length) v.append(h("div", { class: "asummary" }, sum.map((l) => h("div", { class: l.minor ? "minor" : l.bad ? "bad" : "good" }, l.text))));
  v.append(h("div", { class: "alegend" },
    h("span", {}, h("i", { class: "sw sw-measured-red" }), "measured arc (tracked ball)"),
    h("span", {}, h("i", { class: "sw sw-law-cyan" }), "known-law path from the measured release"),
    h("span", {}, h("i", { class: "sw-ghost" }), "ghost ball: where the known law puts the ball now")));
  const grid = h("div", { class: "agrid" });
  orderLiveRuns(runs).forEach((r, i) => {
    const c = buildLiveCard(r, i);
    liveAudit.cards.push(c);
    grid.append(c.el);
  });
  v.append(grid);
}

function liveAuditHead(runs) {
  return h("div", { class: "bench-head" },
    h("div", {},
      h("h2", {}, "Real FastPAN2 Physics Audit", h("span", { class: "h2-sub" }, " — live clips from reactor/fast-pan2, measured by the same tracker")),
      h("div", { class: "sub" }, runs ? `${runs.length} live clip${runs.length === 1 ? "" : "s"} · known law vs what PAN 2 rendered` : "loading live clips…")),
    h("div", { class: "spacer" }),
    h("button", { class: "btn", type: "button", onclick: () => loadLiveAudit(true) }, "Refresh"));
}

async function loadLiveAudit(force = false) {
  const v = $("#auditView");
  if (!liveAudit.runs) {
    v.innerHTML = "";
    v.append(liveAuditHead(null), h("div", { class: "empty-state" }, h("div", { class: "spinner" }), h("p", {}, "Loading live audits…")));
  }
  try {
    const d = await api("/api/live-audit");
    const runs = Array.isArray(d?.runs) ? d.runs.filter((r) => r && r.audit) : [];
    const sig = JSON.stringify(runs.map((r) => [r.run_id, r.audit?.status, r.audit?.measured_params, r.audit?.card_gate]));
    if (force || sig !== liveAudit.sig || !liveAudit.cards.length) {
      liveAudit.runs = runs;
      liveAudit.sig = sig;
      renderLiveAudit(runs);
    }
  } catch (e) {
    toast(`Live audit: ${e.message}`);
    if (!liveAudit.runs) {
      v.innerHTML = "";
      v.append(liveAuditHead(null), h("div", { class: "empty-state" }, h("h2", {}, "Live audit unavailable"), h("p", {}, e.message)));
    }
  }
}

function pauseAuditVideos() {
  for (const c of liveAudit.cards) if (!c.video.paused) c.video.pause();
}

function tickAudit(now) {
  const vh = window.innerHeight;
  for (const c of liveAudit.cards) {
    const v = c.video;
    const d = liveClipDur(c);
    const t = v.currentTime || 0;
    c.playBtn.classList.toggle("playing", !v.paused);
    if (!c.dragging) c.scr.value = String(Math.round((t / (d || 1)) * 1000));
    c.tc.textContent = `${fmt(t)} / ${fmt(d)} s`;
    const br = c.wrap.getBoundingClientRect();
    if (br.bottom < 0 || br.top > vh) continue; // off-screen: skip the canvas work
    drawOverlay(c, t, now, {
      // INCONCLUSIVE: no physics claim, so no arc and no ghost
      showMeasured: !c.inconclusive, showPredicted: !c.inconclusive,
      ghost: !c.inconclusive, ghostInRange: true, ghostOnTop: true,
      expStroke: "rgba(56,225,255,0.85)", flashUntil: c.flashUntil,
    });
  }
}

// ------------------------------------------------------------------ top bar
function renderScenarioSeg() {
  const seg = $("#scenarioSeg");
  seg.innerHTML = "";
  state.scenarios.forEach((s, i) => {
    seg.append(h("button", { "data-id": s.id, title: s.tagline || s.title, onclick: () => { showTab("console"); selectScenario(s.id); } },
      h("span", { class: `dot ${s.has_cache ? "cached" : ""}`, title: s.has_cache ? "cached run available" : "no cached run" }),
      s.title, h("span", { class: "kbd" }, String(i + 1))));
  });
}

async function loadHealth() {
  const b = $("#backendBadge");
  try {
    const hl = await api("/api/health");
    state.health = hl;
    if (hl?.backend === "reactor") { b.className = "badge badge-green"; b.textContent = "LIVE FASTPAN2"; }
    else { b.className = "badge badge-amber"; b.textContent = "MOCK · SYNTHETIC"; }
    b.title = `backend ${hl?.backend ?? "?"} · reactor configured: ${hl?.reactor_configured ? "yes" : "no"} · v${hl?.version ?? "?"}`;
  } catch (e) {
    b.className = "badge badge-red";
    b.textContent = "BACKEND OFFLINE";
    toast(`Health check failed: ${e.message}`);
  }
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("#playBtn").addEventListener("click", togglePlay);
  const scr = $("#scrubber");
  scr.addEventListener("input", () => { clock.dragging = true; seek((Number(scr.value) / 1000) * duration()); });
  scr.addEventListener("change", () => { clock.dragging = false; });
  scr.addEventListener("pointerup", () => { clock.dragging = false; });
  for (const b of document.querySelectorAll("#rateSeg button")) b.addEventListener("click", () => setRate(Number(b.dataset.rate)));
  $("#loopBtn").addEventListener("click", () => setLoop(!clock.loop));
  $("#tglMeasured").addEventListener("click", (e) => { state.showMeasured = !state.showMeasured; e.currentTarget.classList.toggle("on", state.showMeasured); });
  $("#tglPredicted").addEventListener("click", (e) => { state.showPredicted = !state.showPredicted; e.currentTarget.classList.toggle("on", state.showPredicted); });
  $("#freezeBtn").addEventListener("click", freezeViolation);
  $("#exportBtn").addEventListener("click", exportPair);
  $("#socialBtn").addEventListener("click", exportSocial);
  $("#colorChipX").addEventListener("click", clearTrackingDefaults);
  for (const s of Object.values(sides)) {
    s.fixBtn.addEventListener("click", () => toggleFixMenu(s.key));
    for (const b of s.fixMenu.querySelectorAll("button[data-act]")) {
      b.addEventListener("click", () => {
        const act = b.dataset.act;
        if (act === "reset") resetFix(s.key);
        else startFix(s.key, act);
      });
    }
    // the overlay canvas only receives pointer events while .vwrap.picking is set (CSS)
    s.canvas.addEventListener("click", (e) => onFixClick(s, e));
    s.canvas.addEventListener("pointermove", (e) => onFixPointer(s, e));
    s.canvas.addEventListener("pointerleave", () => { if (fix.key === s.key) fix.hover = null; });
  }
  document.addEventListener("click", (e) => {
    if (!e.target?.closest?.(".fix-wrap")) closeFixMenus();
  });
  $("#runBtn").addEventListener("click", runLive);
  $("#captionBtn").addEventListener("click", (e) => {
    const box = $("#captions");
    box.hidden = !box.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!box.hidden));
    if (!box.hidden) box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  $("#composedBadge").addEventListener("click", (e) => {
    if (!state.bundle?.composed || $("#composedBadge").classList.contains("empty")) return;
    const pop = $("#derivationPop");
    pop.hidden = !pop.hidden;
    e.currentTarget.setAttribute("aria-expanded", String(!pop.hidden));
  });
  document.addEventListener("click", (e) => {
    const pop = $("#derivationPop");
    if (!pop.hidden && !pop.contains(e.target) && !$("#composedBadge").contains(e.target)) {
      pop.hidden = true;
      $("#composedBadge").setAttribute("aria-expanded", "false");
    }
  });
  for (const t of document.querySelectorAll(".tab")) t.addEventListener("click", () => showTab(t.dataset.tab));

  document.addEventListener("keydown", (e) => {
    // Esc leaves the fix-tracking click mode / menu, even from the length input
    if (e.key === "Escape" && (fix.key || Object.values(sides).some((sd) => !sd.fixMenu.hidden))) {
      e.preventDefault();
      cancelFix();
      closeFixMenus();
      if (document.activeElement?.blur && document.activeElement !== document.body) document.activeElement.blur();
      return;
    }
    const tag = (e.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || e.target?.isContentEditable) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") { $("#derivationPop").hidden = true; $("#composedBadge").setAttribute("aria-expanded", "false"); return; }
    if (["1", "2", "3"].includes(e.key)) {
      const s = state.scenarios[Number(e.key) - 1];
      if (s) { showTab("console"); selectScenario(s.id); }
      return;
    }
    if (state.tab !== "console") return;
    if (e.code === "Space" || e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "f" || e.key === "F") { e.preventDefault(); freezeViolation(); }
    else if (e.key === "ArrowRight" && !clock.playing) { e.preventDefault(); seek(clock.t + FRAME_S); }
    else if (e.key === "ArrowLeft" && !clock.playing) { e.preventDefault(); seek(clock.t - FRAME_S); }
  });
}

// Size the videos so the whole console fits the viewport (projector: no scrolling).
function fitStage() {
  if (state.tab !== "console" || state.mode === "empty") return;
  const wrap = sides.L.wrap;
  const hv = wrap.getBoundingClientRect().height;
  if (!hv) return;
  const cap = $("#captions");
  const capH = cap.hidden ? 0 : cap.getBoundingClientRect().height + 9;
  const nonVideo = document.documentElement.scrollHeight - hv - capH;
  const avail = Math.floor(window.innerHeight - nonVideo - 2);
  document.documentElement.style.setProperty("--video-h", `${Math.max(200, avail)}px`);
}
const fitSoon = () => requestAnimationFrame(() => { fitStage(); requestAnimationFrame(fitStage); });

let resizeTimer = 0;
window.addEventListener("resize", () => {
  fitSoon();
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { for (const sd of Object.values(sides)) renderVerifier(sd); }, 120);
});

async function init() {
  wire();
  requestAnimationFrame(tick);
  if (FIXTURES) toast("Offline fixture mode (?fixtures=1) — no API calls", "info", 3500);
  loadHealth();
  refreshTrackingDefaults();
  try {
    const list = await api("/api/scenarios");
    state.scenarios = Array.isArray(list) ? list : [];
  } catch (e) {
    toast(`Could not load scenarios: ${e.message}`);
    state.scenarios = [];
  }
  renderScenarioSeg();
  if (!state.scenarios.length) {
    renderCards(null);
    setMode("empty");
    $("#emptyState").innerHTML = "";
    $("#emptyState").append(h("h2", {}, "No scenarios"), h("p", {}, "The backend returned no scenarios. Is the server running?"),
      h("button", { class: "btn btn-primary btn-lg", onclick: () => location.reload() }, "Retry"));
    return;
  }
  const first = state.scenarios.find((s) => s.has_cache) || state.scenarios[0];
  const want = new URLSearchParams(location.search).get("scenario");
  await selectScenario(scenarioById(want) ? want : first.id);
}

// Offline-dev hook only (?fixtures=1): lets a tester load a bundle by hand from the console.
if (FIXTURES) window.__ptc = { state, sides, clock, loadBundle };

init();
