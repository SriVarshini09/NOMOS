"""Export the 20 s X/Twitter clip from cached bundles.

Usage (from the project root):
    python -m scripts.export_social_clip [--scenario lunar_golf] [--no-mystery] [--out path]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from backend.social import export_social_clip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render the 20 s 1280x720 social clip (H.264).")
    ap.add_argument("--scenario", default="lunar_golf", help="scenario id with a cached bundle")
    ap.add_argument("--no-mystery", action="store_true", help="skip the Mystery Dome probe reveal")
    ap.add_argument("--out", default=None, help="output .mp4 path (default data/exports/...)")
    args = ap.parse_args(argv)

    def progress(step: str, status: str, detail: str = "") -> None:
        print(f"  [{status:>7}] {step}  {detail}", flush=True)

    t0 = time.time()
    try:
        res = export_social_clip(args.scenario, include_mystery=not args.no_mystery, out_path=args.out,
                                 progress=progress)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    size_mb = Path(res["path"]).stat().st_size / 1e6
    print(f"path:     {res['path']}")
    print(f"url:      {res['url']}")
    print(f"duration: {res['duration_s']:.1f} s  ({res['frames']} frames, {res['width']}x{res['height']} @ 24 fps)")
    print(f"size:     {size_mb:.2f} MB   (rendered in {time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
