"""Runtime configuration: paths, .env loading, backend selection, run ids.

Owned by the integrator. Agents import from here; they do not edit it.
"""
from __future__ import annotations

import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
CARDS_DIR = DATA_DIR / "cards"
BUNDLES_DIR = DATA_DIR / "bundles"
PAIRS_DIR = DATA_DIR / "pairs"
START_IMAGES_DIR = DATA_DIR / "start_images"
BENCHMARK_SUMMARY = DATA_DIR / "benchmark_summary.json"
FRONTEND_DIR = ROOT / "frontend"

for _d in (RUNS_DIR, CARDS_DIR, BUNDLES_DIR, PAIRS_DIR, START_IMAGES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(ROOT / ".env")


def reactor_api_key() -> str:
    return os.environ.get("REACTOR_API_KEY", "").strip()


def reactor_base_url() -> str:
    return os.environ.get("REACTOR_BASE_URL", "https://api.reactor.inc").rstrip("/")


def reactor_model() -> str:
    return os.environ.get("REACTOR_MODEL", "reactor/fast-pan2")


def backend_name() -> str:
    """'mock' or 'reactor'. PAN2_BACKEND=auto (default) picks reactor when a key is set."""
    choice = os.environ.get("PAN2_BACKEND", "auto").strip().lower()
    if choice == "mock":
        return "mock"
    if choice == "reactor":
        return "reactor"
    return "reactor" if reactor_api_key() else "mock"


def get_client():
    """Return the PAN 2 client for the configured backend."""
    from .pan2_client import MockPAN2Client, ReactorPAN2Client

    return ReactorPAN2Client() if backend_name() == "reactor" else MockPAN2Client()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id(label: str, seed: int) -> str:
    """e.g. 20261213-104501-lunar_golf-vanilla-s1000-a3f9"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:48] or "run"
    return f"{stamp}-{safe}-s{seed}-{secrets.token_hex(2)}"


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def run_dir(run_id: str) -> Path:
    d = RUNS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_url(run_id: str, filename: str) -> str:
    """URL the server exposes for a file inside data/runs/<run_id>/."""
    return f"/runs/{run_id}/{filename}"
