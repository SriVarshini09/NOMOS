"""Tests for backend/pan2_client.py (no network; all run outputs go to a temp dir)."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend import config
from backend.pan2_client import (
    MockPAN2Client,
    PAN2Error,
    ReactorPAN2Client,
    parse_result_json,
)
from backend.prompt_hints import caption_regime, parse_explicit, phrase
from backend.scene_constants import BALL_HSV_HI, BALL_HSV_LO, SCENES
from backend.video_io import write_mp4

PROMPTS = {
    "golf_earth": ("Static wide-angle tripod camera, zero camera movement. 0.0s–0.8s: A golfer swings smoothly and "
                   "strikes a bright neon-orange golf ball on green grass next to a 2m white flagstick. 0.8s–3.2s: "
                   "The ball launches at 35 degrees, arcs quickly under Earth gravity, bounces once sharply, and "
                   "rolls to a stop by 4.5s."),
    "moon_drop": ("Static wide-angle tripod camera on the lunar surface, zero camera movement. 0.0s–0.5s: An "
                  "astronaut releases a bright neon-orange sphere from 1.5m shoulder height. 0.5s–3.5s: The sphere "
                  "falls very slowly in 1/6 lunar gravity, lands gently in gray lunar dust around 1.4s after "
                  "release, bounces slowly, and settles."),
    "golf_moon": ("Static wide-angle tripod camera on the lunar surface, zero camera movement. A golfer swings and "
                  "hits a bright neon-orange golf ball toward a 2m white flagstick."),
    "dome_drop": ("Static wide-angle tripod camera inside a plain matte-gray indoor dome, zero camera movement. "
                  "0.0s–0.5s: A robotic arm releases a bright neon-orange ball from 1.5m height. 0.5s–4.5s: The "
                  "ball falls and bounces on the gray floor while a golf club and ball wait nearby."),
    "dome_shot": ("Static wide-angle tripod camera inside a plain matte-gray indoor dome, zero camera movement. "
                  "0.0s–0.8s: A golf club strikes a bright neon-orange ball resting on the gray floor. 0.8s–3.0s: "
                  "The ball flies across the dome, lands and rolls."),
    "ice_slide": ("Static overhead camera looking straight down at a smooth ice rink, zero camera movement, a 1m "
                  "white scale bar in the corner. 0.0s–0.5s: A bright neon-orange puck rests on the ice. 0.5s–4.5s: "
                  "A player pushes the puck and it slides across smooth ice, gliding slowly to a stop."),
    "rail_bounce": ("Static overhead camera looking straight down at a smooth ice rink, zero camera movement, a 1m "
                    "white scale bar in the corner. 0.0s–0.5s: A bright neon-orange puck rests on the ice. 0.5s: A "
                    "player pushes the puck diagonally; it glides across the ice, bounces off the top rail and "
                    "slides on."),
    "ice_putt": ("Static overhead camera looking straight down at a smooth ice rink, zero camera movement, a 1m "
                 "white scale bar in the corner. 0.0s–0.5s: A bright neon-orange puck rests on the ice. 0.5s: A "
                 "player pushes the puck so it banks off the top rail into the target circle."),
}


@pytest.fixture(autouse=True)
def tmp_runs(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(config, "RUNS_DIR", runs)
    return runs


@pytest.fixture(scope="module")
def client():
    return MockPAN2Client()


# ----------------------------------------------------------------------------- mock generate
@pytest.mark.parametrize("scene", list(PROMPTS))
def test_mock_generate_every_scene(scene, client, tmp_runs):
    vr = client.generate(PROMPTS[scene], seconds=5, seed=1000, label=f"test_{scene}")
    rd = Path(vr.run_dir)
    assert rd.parent == tmp_runs
    for f in ("output.mp4", "last_frame.png", "result.json", "request.json"):
        assert (rd / f).exists(), f
    assert not (rd / "audit.json").exists()
    cap = cv2.VideoCapture(vr.video_path)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (704, 1248, 3)
        n += 1
    cap.release()
    assert n == 121
    assert (vr.n_frames, vr.width, vr.height, vr.fps, vr.backend) == (121, 1248, 704, 24.0, "mock")
    lf = cv2.imread(vr.last_frame_path)
    assert lf.shape == (704, 1248, 3)
    result = json.loads(Path(vr.result_json_path).read_text(encoding="utf-8"))
    assert result["status"] == "succeeded" and result["mock"] is True
    assert result["mock_truth"]["scene"] == scene
    caption, status = parse_result_json(result)
    assert caption and caption == vr.caption and status == "ok" == vr.rewrite_status
    req = json.loads((rd / "request.json").read_text(encoding="utf-8"))
    assert req["input"]["prompt"] == PROMPTS[scene] and req["input"]["seed"] == 1000


def test_mock_is_fast(client):
    import time

    t = time.time()
    client.generate(PROMPTS["golf_earth"], seed=1)
    assert time.time() - t < 3.0


# ----------------------------------------------------------------------------- determinism
def test_determinism(client):
    a = client.render(PROMPTS["golf_earth"], seed=1234)
    b = client.render(PROMPTS["golf_earth"], seed=1234)
    c = client.render(PROMPTS["golf_earth"], seed=1235)
    assert a.truth == b.truth and a.caption == b.caption
    for i in (0, 30, 120):
        assert np.array_equal(a.frames[i], b.frames[i])
    assert a.truth["jitter"] != c.truth["jitter"]
    assert a.truth["g_mps2"] != c.truth["g_mps2"]
    for k, v in c.truth["jitter"].items():
        assert abs(v - 1.0) <= 0.02 + 1e-9, k


# ----------------------------------------------------------------------------- physics
def test_moon_drop_contact_time(client):
    t = client.simulate(PROMPTS["moon_drop"], seed=1000)["truth"]
    assert t["param_sources"]["g_mps2"] == "keyword"
    expect = math.sqrt(2 * 1.5 / 1.62)
    assert abs(t["first_contact_after_start_s"] - expect) / expect < 0.05
    # stationary (held) before release, at 1.5 m above the contact centre
    sc = SCENES["moon_drop"]
    y_rel = sc["ground_y_px"] - sc["ball_r_px"] - 1.5 * sc["ppm"]
    traj = np.array(t["trajectory_px"])
    assert np.allclose(traj[:12], [sc["drop_x_px"], y_rel])
    assert abs(traj[-1][1] - (sc["ground_y_px"] - sc["ball_r_px"])) < 1e-6


def test_golf_moon_vanilla_earth_prior_and_explicit(client):
    van = client.simulate(PROMPTS["golf_moon"], seed=1000)["truth"]
    assert abs(van["g_mps2"] - 9.81) / 9.81 < 0.025
    prompt = PROMPTS["golf_moon"] + " The ball flies under " + phrase("g_mps2", 1.62) + "."
    exp = client.simulate(prompt, seed=1000)["truth"]
    assert exp["param_sources"]["g_mps2"] == "explicit"
    assert abs(exp["g_mps2"] - 1.62) / 1.62 < 0.025


def test_dome_and_ice_priors(client):
    assert abs(client.simulate(PROMPTS["dome_drop"])["truth"]["g_mps2"] - 3.71) < 0.08
    assert abs(client.simulate(PROMPTS["dome_shot"])["truth"]["g_mps2"] - 9.81) < 0.2
    putt = client.simulate(PROMPTS["ice_putt"])["truth"]
    assert abs(putt["decel_mps2"] - 2.0) < 0.05 and putt["param_sources"]["aim_angle_deg"] == "mirror_geometry"
    assert not any(e["type"] == "rail" for e in putt["events"])      # carpet prior: stops short
    rb = client.simulate(PROMPTS["rail_bounce"])["truth"]
    assert any(e["type"] == "rail" for e in rb["events"])
    explicit = PROMPTS["ice_putt"] + " " + " ".join([phrase("decel_mps2", 0.45), phrase("aim_angle_deg", 50.0),
                                                     phrase("launch_speed_mps", 2.1), phrase("restitution_e", 0.82)])
    t = client.simulate(explicit)["truth"]
    assert t["aim_angle_deg"] == 50.0 and abs(t["decel_mps2"] - 0.45) < 0.01


def test_side_trajectory_is_ballistic(client):
    t = client.simulate(PROMPTS["golf_earth"], seed=7)["truth"]
    sc = SCENES["golf_earth"]
    ppm, t0 = sc["ppm"], sc["launch_time_s"]
    v, th, g = t["launch_speed_mps"], math.radians(t["launch_angle_deg"]), t["g_mps2"]
    land = t["first_contact_time_s"]
    assert abs((land - t0) - 2 * v * math.sin(th) / g) < 1e-5
    for i, (x, y) in enumerate(t["trajectory_px"]):
        tt = i / 24
        if t0 < tt < land:
            dt = tt - t0
            assert abs(x - (sc["tee_x_px"] + v * math.cos(th) * dt * ppm)) < 2e-3
            h = v * math.sin(th) * dt - 0.5 * g * dt * dt
            assert abs(y - (sc["ground_y_px"] - sc["ball_r_px"] - h * ppm)) < 2e-3


def test_matches_composer_simulators(client):
    composer = pytest.importorskip("backend.composer")
    sc = SCENES["golf_earth"]
    t = client.simulate(PROMPTS["golf_earth"], seed=3)["truth"]
    ref = composer.simulate_side(t["launch_speed_mps"], t["launch_angle_deg"], t["g_mps2"], t["restitution_e"],
                                 t["roll_decel_mps2"], sc["launch_time_s"],
                                 (sc["max_x_px"] - sc["tee_x_px"]) / sc["ppm"])
    contacts = [e["t"] for e in t["events"] if e["type"] == "contact"]
    assert len(contacts) == len(ref["landings"])
    assert np.allclose(contacts, [l["t"] for l in ref["landings"]], atol=1e-5)
    stop = [e["t"] for e in t["events"] if e["type"] == "stop"]
    if ref["roll_stop"] <= 5.0:
        assert abs(stop[0] - ref["roll_stop"]) < 1e-5
        assert abs(t["trajectory_px"][-1][0] - (sc["tee_x_px"] + ref["final_x"] * sc["ppm"])) < 5e-3
    sc = SCENES["rail_bounce"]
    t = client.simulate(PROMPTS["rail_bounce"], seed=3)["truth"]
    ref = composer.simulate_top(t["launch_speed_mps"], t["aim_angle_deg"], t["decel_mps2"], t["restitution_e"],
                                sc["start_px"], sc["rail_y_px"], sc["puck_r_px"], sc["ppm"], sc["push_time_s"])
    rail = [e["t"] for e in t["events"] if e["type"] == "rail"]
    assert abs(rail[0] - ref["rail_contact_s"]) < 1e-5


# ----------------------------------------------------------------------------- visuals
@pytest.mark.parametrize("scene", list(PROMPTS))
def test_nothing_but_ball_in_ball_hsv_range(scene, client):
    r = client.render(PROMPTS[scene], seed=1000)
    sc = SCENES[scene]
    rad = sc.get("ball_r_px", sc.get("puck_r_px"))
    for i in (0, 15, 30, 45, 60, 90, 120):
        hsv = cv2.cvtColor(r.frames[i], cv2.COLOR_BGR2HSV)
        hit = cv2.inRange(hsv, BALL_HSV_LO, BALL_HSV_HI)
        x, y = r.truth["trajectory_px"][i]
        disk = np.zeros_like(hit)
        cv2.circle(disk, (int(round(x)), int(round(y))), int(rad + 5), 255, -1)
        outside = int(np.count_nonzero(hit & ~disk))
        inside = int(np.count_nonzero(hit & disk))
        assert outside == 0, f"{scene} frame {i}: {outside} ball-coloured pixels outside the ball"
        if 0 <= y < 704 and 0 <= x < 1248:
            assert inside > 0.6 * math.pi * rad * rad, f"{scene} frame {i}: ball not drawn in range"


def test_flagstick_geometry(client):
    f = client.render(PROMPTS["golf_earth"], seed=1).frames[0]
    sc = SCENES["golf_earth"]
    gy, fx, hpx = sc["ground_y_px"], sc["flag_x_px"], int(sc["flag_height_m"] * sc["ppm"])
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    stick = gray[gy - hpx:gy, fx - 3:fx + 3]
    assert stick.min() > 235
    assert gray[gy - hpx - 3, fx] < 230 and gray[gy + 3, fx] < 230


def test_dome_shot_chained_plate(client, tmp_path):
    drop = client.render(PROMPTS["dome_drop"], seed=1000)
    plate = tmp_path / "last_frame.png"
    cv2.imwrite(str(plate), drop.frames[-1])
    r = client.render(PROMPTS["dome_shot"], seed=1000, starting_image=str(plate))
    assert r.truth["starting_image_used_as_plate"] is True
    rad = SCENES["dome_shot"]["ball_r_px"]
    for i in (0, 40, 120):
        hit = cv2.inRange(cv2.cvtColor(r.frames[i], cv2.COLOR_BGR2HSV), BALL_HSV_LO, BALL_HSV_HI)
        disk = np.zeros_like(hit)
        x, y = r.truth["trajectory_px"][i]
        cv2.circle(disk, (int(round(x)), int(round(y))), rad + 5, 255, -1)
        assert np.count_nonzero(hit & ~disk) == 0


# ----------------------------------------------------------------------------- captions
def test_caption_regimes(client):
    moon = client.render(PROMPTS["golf_moon"], seed=1000)
    assert caption_regime(moon.caption, "strike_bounce") == "low"          # -> PERCEPTUAL_MMDIT
    dome = client.render(PROMPTS["dome_shot"], seed=1000)
    assert "arcs under normal gravity" in dome.caption
    assert caption_regime(dome.caption, "strike_bounce") == "earth"        # -> CONCEPTUAL_LLM
    putt = client.render(PROMPTS["ice_putt"], seed=1000)
    assert "slows quickly" in putt.caption
    assert caption_regime(putt.caption, "friction") == "high"
    assert caption_regime(client.render(PROMPTS["moon_drop"]).caption, "gravity") == "low"
    assert caption_regime(client.render(PROMPTS["dome_drop"]).caption, "gravity") == "low"
    assert caption_regime(client.render(PROMPTS["golf_earth"]).caption, "strike_bounce") == "earth"
    assert caption_regime(client.render(PROMPTS["ice_slide"]).caption, "friction") == "low"
    assert caption_regime(client.render(PROMPTS["rail_bounce"]).caption, "friction") == "low"
    # explicit numbers are restated with the phrase contract
    p = PROMPTS["golf_moon"] + " " + phrase("g_mps2", 1.62) + ", " + phrase("launch_speed_mps", 2.8)
    cap = client.render(p).caption
    assert parse_explicit(cap)["g_mps2"] == 1.62 and parse_explicit(cap)["launch_speed_mps"] == 2.8
    p = PROMPTS["ice_putt"] + " " + phrase("decel_mps2", 0.45)
    assert caption_regime(client.render(p).caption, "friction") == "low"


def test_parse_result_json_defaults():
    assert parse_result_json({}) == ("", "unknown")
    assert parse_result_json({"messages": [{"type": "other"}]}) == ("", "unknown")
    assert parse_result_json(None) == ("", "unknown")
    nested = {"result": {"messages": [{"type": "clip_generated",
                                       "data": {"clip": {"caption": "hi", "rewrite_status": "fallback_raw"}}}]}}
    assert parse_result_json(nested) == ("hi", "fallback_raw")


# ----------------------------------------------------------------------------- reactor client
httpx = pytest.importorskip("httpx")

API = "https://api.test"
KEY = "sk-test-not-a-real-key"


def _media(tmp_path):
    frames = [np.full((704, 1248, 3), (40 + 10 * i, 120, 200), np.uint8) for i in range(6)]
    mp4 = tmp_path / "src.mp4"
    write_mp4(frames, mp4, 24.0)
    ok, png = cv2.imencode(".png", frames[-1])
    result = {"messages": [{"type": "status"},
                           {"type": "clip_generated",
                            "data": {"clip": {"rewrite_status": "ok", "caption": "0.0s–5.0s: ball floats"}}}]}
    return mp4.read_bytes(), png.tobytes(), json.dumps(result).encode()


def _make_handler(tmp_path, *, with_last_frame=True, with_result_url=True):
    mp4, png, res = _media(tmp_path)
    state = {"polls": 0, "calls": [], "put_body": None, "submit": None, "files": None}

    def handler(request: httpx.Request) -> httpx.Response:
        url, path, m = request.url, request.url.path, request.method
        state["calls"].append((m, str(url), request.headers.get("authorization")))
        if url.host == "api.test":
            assert request.headers.get("authorization") == f"Bearer {KEY}"
            if m == "POST" and path == "/files":
                state["files"] = json.loads(request.content)
                return httpx.Response(200, json={"data": {"file_id": "file_1",
                                                          "upload_url": "https://storage.test/up/file_1?sig=a"}})
            if m == "POST" and path == "/generations":
                state["submit"] = json.loads(request.content)
                return httpx.Response(202, json={"id": "gen_1", "status": "queued"}, headers={"Retry-After": "2"})
            if m == "GET" and path == "/generations/gen_1":
                state["polls"] += 1
                if state["polls"] == 1:
                    return httpx.Response(503, text="busy", headers={"Retry-After": "1"})
                if state["polls"] == 2:
                    return httpx.Response(200, json={"id": "gen_1", "status": "running"}, headers={"Retry-After": "3"})
                outputs = {"video": {"url": "https://storage.test/out/abc?X-Sig=1", "type": "video/mp4"}}
                if with_last_frame:
                    outputs["last_frame"] = {"url": "https://storage.test/out/last_frame.png?X-Sig=2"}
                if with_result_url:
                    outputs["result"] = "https://storage.test/out/result.json?X-Sig=3"
                body = {"id": "gen_1", "status": "succeeded", "output": outputs,
                        "input": {"starting_frame_url": "https://storage.test/up/file_1.png"}}
                if not with_result_url:
                    body["result"] = json.loads(res)
                return httpx.Response(200, json=body)
        if url.host == "storage.test":
            assert "authorization" not in request.headers
            if m == "PUT" and path == "/up/file_1":
                state["put_body"] = request.content
                state["put_type"] = request.headers.get("content-type")
                return httpx.Response(200)
            if m == "GET" and path == "/out/abc":
                return httpx.Response(200, content=mp4)
            if m == "GET" and path == "/out/last_frame.png":
                return httpx.Response(200, content=png)
            if m == "GET" and path == "/out/result.json":
                return httpx.Response(200, content=res)
        return httpx.Response(404, text=f"unexpected {m} {url}")

    return handler, state


def _client(handler, sleeps):
    return ReactorPAN2Client(api_key=KEY, base_url=API, model="reactor/fast-pan2",
                             transport=httpx.MockTransport(handler), sleep=sleeps.append)


def test_reactor_full_flow(tmp_path, tmp_runs):
    handler, state = _make_handler(tmp_path)
    sleeps: list[float] = []
    small = tmp_path / "start.png"
    cv2.imwrite(str(small), np.full((360, 640, 3), (90, 90, 90), np.uint8))
    vr = _client(handler, sleeps).generate("a ball floats", seconds=5, seed=42, starting_image=str(small),
                                           label="live_test")
    assert vr.backend == "reactor" and vr.generation_id == "gen_1"
    assert vr.caption == "0.0s–5.0s: ball floats" and vr.rewrite_status == "ok"
    assert (vr.width, vr.height, vr.n_frames) == (1248, 704, 6)
    rd = Path(vr.run_dir)
    for f in ("output.mp4", "last_frame.png", "result.json", "request.json", "generation.json"):
        assert (rd / f).exists(), f
    # upload: resized to 1248x704, size matches, PUT carried the bytes without auth
    up = cv2.imdecode(np.frombuffer(state["put_body"], np.uint8), cv2.IMREAD_COLOR)
    assert up.shape == (704, 1248, 3)
    assert state["files"] == {"name": "starting_frame.png", "size": len(state["put_body"]), "mime_type": "image/png"}
    assert state["put_type"] == "image/png"
    assert state["submit"] == {"model": "reactor/fast-pan2",
                               "input": {"prompt": "a ball floats", "seconds": 5, "seed": 42,
                                         "starting_frame": "file_1"}}
    assert sleeps == [2.0, 1.0, 3.0]      # 202 Retry-After, 503 retry, running Retry-After
    assert state["polls"] == 3
    gen = json.loads((rd / "generation.json").read_text(encoding="utf-8"))
    assert gen["status"] == "succeeded"
    for p in rd.iterdir():
        if p.suffix == ".json":
            assert KEY not in p.read_text(encoding="utf-8")
    # starting-frame URL echoed in the response must not be mistaken for the last frame
    assert not any("file_1.png" in c[1] and c[0] == "GET" for c in state["calls"])


def test_reactor_fallbacks_extract_last_frame_and_inline_result(tmp_path, tmp_runs):
    handler, state = _make_handler(tmp_path, with_last_frame=False, with_result_url=False)
    sleeps: list[float] = []
    vr = _client(handler, sleeps).generate("prompt", seed=1)
    assert "starting_frame" not in state["submit"]["input"]
    assert cv2.imread(vr.last_frame_path).shape == (704, 1248, 3)
    assert vr.caption == "0.0s–5.0s: ball floats"


def test_reactor_requires_key(tmp_runs):
    c = ReactorPAN2Client(api_key="", base_url=API, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(PAN2Error, match="REACTOR_API_KEY"):
        c.generate("x")
    assert KEY not in repr(ReactorPAN2Client(api_key=KEY, base_url=API))


def test_reactor_failed_generation(tmp_runs):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"data": {"generation_id": "g9", "status": "queued"}})
        return httpx.Response(200, json={"status": "FAILED", "error": "content policy"})

    c = ReactorPAN2Client(api_key=KEY, base_url=API, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(PAN2Error, match="content policy"):
        c.generate("x")
