"""Live FastPAN2 smoke test: ONE real Moon Drop generation, raw response dump, tracker check.

    python -m scripts.smoke_live              # real call (needs REACTOR_API_KEY in .env)
    python -m scripts.smoke_live --selftest   # same flow against a simulated Reactor API (no key, no cost)

Run this in your first minutes at the venue. It prints:
  * every HTTP call (method, path, status) — never the key, never presigned query strings
  * the raw final GET /generations/{id} body (signed URLs shortened)
  * the files downloaded into data/runs/<run_id>/ with sizes
  * data.clip.caption and data.clip.rewrite_status from result.json
  * the video's real fps / size / frame count vs the expected 24 fps, 1248x704, 121 frames
  * what tracker.py measures (Moon gravity card: g vs 1.62 m/s², detection, camera motion)
and writes smoke_report.json next to the clip. Exit code 0 = API + schema OK, 1 = API/schema problem,
2 = no key. Physics accuracy is reported, not enforced: measuring it is the point of the project.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend import config, tracker
from backend.pan2_client import ReactorPAN2Client, parse_result_json
from backend.scenarios import get_scenario

EXPECT = {"fps": 24.0, "width": 1248, "height": 704, "frames": 121}
SUCCESS = {"succeeded", "completed", "complete", "success", "done", "finished"}


def _short(obj: Any) -> Any:
    """Copy of a JSON body with URLs reduced to host + path (presigned signatures stay private)."""
    if isinstance(obj, dict):
        return {k: _short(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_short(v) for v in obj]
    if isinstance(obj, str) and obj.startswith(("http://", "https://")):
        u = urlparse(obj)
        return f"{u.scheme}://{u.netloc}{u.path}{'?…' if u.query else ''}"
    return obj


def _install_logger(client: ReactorPAN2Client, calls: list) -> None:
    send = client._send

    def logged(method, url, **kw):
        resp = send(method, url, **kw)
        u = urlparse(url)
        line = f"  {method:4s} {u.netloc}{u.path} -> HTTP {resp.status_code}"
        ra = resp.headers.get("Retry-After")
        print(line + (f"  (Retry-After {ra})" if ra else ""))
        calls.append({"method": method, "host": u.netloc, "path": u.path, "status": resp.status_code})
        return resp

    client._send = logged


# ----------------------------------------------------------------- simulated API (--selftest)
def _selftest_client(tmp: Path) -> ReactorPAN2Client:
    import httpx

    from backend.pan2_client import MockPAN2Client

    src = get_scenario("lunar_golf").sources[1]
    old_runs = config.RUNS_DIR
    config.RUNS_DIR = tmp / "render"
    vid = MockPAN2Client().generate(src.prompt, 5, 1000, label="selftest-source")
    config.RUNS_DIR = old_runs
    files = {"output.mp4": Path(vid.video_path).read_bytes(), "last_frame.png": Path(vid.last_frame_path).read_bytes(),
             "result.json": Path(vid.result_json_path).read_bytes()}
    polls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if req.url.host == "api.selftest.local":
            if req.headers.get("Authorization") != "Bearer selftest-key":
                return httpx.Response(401, json={"detail": "bad key"})
            if req.method == "POST" and p == "/generations":
                return httpx.Response(202, json={"id": "gen_selftest", "status": "queued"}, headers={"Retry-After": "0"})
            if req.method == "GET" and p == "/generations/gen_selftest":
                polls["n"] += 1
                if polls["n"] == 1:
                    return httpx.Response(503, headers={"Retry-After": "0"})
                if polls["n"] == 2:
                    return httpx.Response(200, json={"id": "gen_selftest", "status": "running"}, headers={"Retry-After": "0"})
                base = "https://cdn.selftest.local/gen_selftest"
                return httpx.Response(200, json={
                    "id": "gen_selftest", "status": "succeeded",
                    "output": {"video": {"url": f"{base}/output.mp4?X-Sig=abc"},
                               "last_frame": {"url": f"{base}/last_frame.png?X-Sig=abc"},
                               "result": {"url": f"{base}/result.json?X-Sig=abc"}}})
        if req.url.host == "cdn.selftest.local":
            if "Authorization" in req.headers:
                return httpx.Response(400, text="presigned URLs must not carry Authorization")
            name = p.rsplit("/", 1)[-1]
            if name in files:
                return httpx.Response(200, content=files[name])
        return httpx.Response(404, json={"detail": f"no route {req.method} {p}"})

    return ReactorPAN2Client(api_key="selftest-key", base_url="https://api.selftest.local",
                             transport=httpx.MockTransport(handler), sleep=lambda s: None)


# ----------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="simulated Reactor API, no key, no cost")
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args(argv)

    problems: list[str] = []
    warnings: list[str] = []
    calls: list[dict] = []
    tmp = None
    if args.selftest:
        tmp = Path(tempfile.mkdtemp(prefix="smoke_selftest_"))
        client = _selftest_client(tmp)
        config.RUNS_DIR = tmp / "runs"
        print("== SELFTEST: simulated Reactor API (no network, no key) ==")
    else:
        if not config.reactor_api_key():
            print("REACTOR_API_KEY is not set. Copy .env.example to .env, paste the key, and re-run.\n"
                  "(Or run `python -m scripts.smoke_live --selftest` to check the flow without a key.)")
            return 2
        client = ReactorPAN2Client()
        print(f"== LIVE FastPAN2: {client.base_url} model={client.model} ==")
    _install_logger(client, calls)

    src = get_scenario("lunar_golf").sources[1]   # Moon Drop -> Gravity Card
    print(f"\n[1] Generating Moon Drop probe (5 s, seed {args.seed})…")
    try:
        video = client.generate(src.prompt, 5, args.seed, label="smoke-moon-drop")
    except Exception as exc:  # noqa: BLE001
        print(f"\nFAILED: {exc}")
        runs = sorted(Path(config.RUNS_DIR).glob("*smoke-moon-drop*"))
        if runs:
            gen = runs[-1] / "generation.json"
            if gen.exists():
                print("\nLast raw GET /generations body:")
                print(json.dumps(_short(json.loads(gen.read_text(encoding="utf-8"))), indent=1)[:4000])
        return 1
    rd = Path(video.run_dir)

    print("\n[2] Raw final generation response (URLs shortened):")
    gen_body = json.loads((rd / "generation.json").read_text(encoding="utf-8"))
    print(json.dumps(_short(gen_body), indent=1)[:4000])
    status = str(gen_body.get("status", "")).lower() if isinstance(gen_body, dict) else ""
    if status not in SUCCESS:
        warnings.append(f"final status field is {status!r} (client accepted it via a video URL)")

    print("\n[3] Files in", rd)
    files = {p.name: p.stat().st_size for p in sorted(rd.iterdir()) if p.is_file()}
    for name, size in files.items():
        print(f"  {name:22s} {size:>12,d} bytes")
    for need in ("output.mp4", "last_frame.png", "result.json"):
        if need not in files or files[need] == 0:
            problems.append(f"{need} missing after download")

    print("\n[4] result.json → clip_generated message")
    result = json.loads((rd / "result.json").read_text(encoding="utf-8"))
    msgs = result.get("messages") if isinstance(result, dict) else None
    clip_msg = next((m for m in msgs or [] if isinstance(m, dict) and m.get("type") == "clip_generated"), None)
    caption, rewrite = parse_result_json(result)
    print(f"  messages[type=clip_generated] found: {'yes' if clip_msg else 'NO'}")
    print(f"  data.clip.rewrite_status: {rewrite}")
    print(f"  data.clip.caption: {caption[:600] or '(empty)'}")
    if not clip_msg:
        problems.append("result.json has no messages entry with type == 'clip_generated' "
                        f"(top-level keys: {sorted(result) if isinstance(result, dict) else type(result).__name__})")
    if rewrite not in ("ok", "fallback_raw"):
        problems.append(f"rewrite_status is {rewrite!r}, expected 'ok' or 'fallback_raw'")

    print("\n[5] Video properties")
    got = {"fps": video.fps, "width": video.width, "height": video.height, "frames": video.n_frames}
    for k, v in got.items():
        ok = abs(v - EXPECT[k]) <= (1 if k == "frames" else 0.01 * EXPECT[k])
        print(f"  {k:6s} {v!s:>8}  (expected {EXPECT[k]}) {'OK' if ok else 'MISMATCH'}")
        if not ok:
            warnings.append(f"video {k} = {v}, expected {EXPECT[k]}")

    print("\n[6] tracker.py on the clip (Moon Gravity Card, expected g = 1.62 m/s²)")
    track = tracker.track_ball(video.video_path)
    card, audit = tracker.extract_card(video, src, card_id="smoke-card", scenario_id="lunar_golf", track_mode="auto")
    print(f"  ball detected in {audit.detection_ratio:.0%} of frames · camera motion "
          f"{track.camera_motion_px():.2f} px/frame (limit {tracker.CAMERA_MOTION_MAX_PX})")
    print(f"  calibration: {audit.calibration_method or '—'} · px/m {audit.px_per_meter or '—'} · fit R² {audit.fit_r2}")
    print(f"  status: {audit.status} · {audit.violation_reason or 'ok'}")
    if card:
        print(f"  CARD: {card.name} {card.params}")
    else:
        warnings.append("no card extracted — use the UI's 'Fix tracking' (calibrate / pick ball colour) on this run")
    (rd / "audit.json").write_text(audit.model_dump_json(indent=1), encoding="utf-8")

    report = {"mode": "selftest" if args.selftest else "live", "run_id": video.run_id,
              "generation_id": video.generation_id, "http_calls": calls, "final_status": status,
              "files": files, "caption": caption, "rewrite_status": rewrite, "video": got,
              "tracker": {"status": audit.status, "reason": audit.violation_reason,
                          "measured": audit.measured_params, "detection_ratio": audit.detection_ratio,
                          "camera_motion_px": round(track.camera_motion_px(), 3)},
              "problems": problems, "warnings": warnings, "created_at": config.now_iso()}
    (rd / "smoke_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print("\n== RESULT ==")
    for w in warnings:
        print("  WARN ", w)
    for p in problems:
        print("  FAIL ", p)
    print(f"  {'API + schema OK' if not problems else 'API/schema problems found'} · report: {rd / 'smoke_report.json'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
