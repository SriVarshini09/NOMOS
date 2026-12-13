"""Browser-playable MP4 writing + frame reading.

Owned by the integrator. Agents import from here; they do not edit it.
OpenCV's 'mp4v' (MPEG-4 Part 2) does NOT play in Chrome, so we write H.264 ('avc1') and verify it.
"""
from __future__ import annotations

import itertools
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np


_CV2_H264_OK: bool | None = None  # cached result of the OpenCV avc1 probe


def _try_cv2(frames: list[np.ndarray], path: Path, fps: float, fourcc: str) -> bool:
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    if not wr.isOpened():
        return False
    for f in frames:
        wr.write(f)
    wr.release()
    return path.exists() and path.stat().st_size > 1000


def _codec_of(path: Path) -> str:
    cap = cv2.VideoCapture(str(path))
    try:
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).lower()
    finally:
        cap.release()


def _ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ffmpeg_stream(exe: str, first: np.ndarray, rest: Iterator[np.ndarray], path: Path, fps: float) -> None:
    """Pipe frames into ffmpeg/libx264 one at a time (constant memory, any clip length)."""
    h, w = first.shape[:2]
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in itertools.chain([first], rest):
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0 or not path.exists():
        raise RuntimeError(f"ffmpeg failed: {err.strip()[:400]}")


def write_mp4(frames: Iterable[np.ndarray], path: str | Path, fps: float = 24.0) -> str:
    """Write BGR uint8 frames (a list or a generator) to a browser-playable H.264 MP4.

    With ffmpeg available the frames are streamed, so a generator never has to fit in memory.
    Returns the codec actually used.
    """
    global _CV2_H264_OK
    it = iter(frames)
    first = next(it, None)
    if first is None:
        raise ValueError("no frames")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer ffmpeg (libx264): OpenCV's avc1 needs an OpenH264 DLL that is usually missing on Windows.
    exe = _ffmpeg_exe()
    if exe:
        _ffmpeg_stream(exe, first, it, path, fps)
        return "h264"
    frames = [first, *it]
    if _CV2_H264_OK is not False:
        ok = _try_cv2(frames, path, fps, "avc1") and _codec_of(path) in ("avc1", "h264")
        _CV2_H264_OK = ok
        if ok:
            return "h264"
    _try_cv2(frames, path, fps, "mp4v")  # last resort: plays in OpenCV, maybe not in browsers
    return "mp4v"


def read_frames(path: str | Path) -> tuple[list[np.ndarray], float]:
    """All frames (BGR) and fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, float(fps)


def save_png(frame: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame)
