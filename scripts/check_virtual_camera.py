"""Verify native virtual-camera output with a synthetic pattern and optional loopback."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))

from privacy_shield.camera.virtual_output import VirtualCameraOutput  # noqa: E402

WIDTH, HEIGHT, FPS = 640, 360, 30
SAMPLES = ((0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75))
COLORS = ((25, 56, 218), (45, 204, 60), (216, 72, 32), (31, 174, 232))


def pattern() -> np.ndarray:
    output = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    half_h, half_w = HEIGHT // 2, WIDTH // 2
    output[:half_h, :half_w] = COLORS[0]
    output[:half_h, half_w:] = COLORS[1]
    output[half_h:, :half_w] = COLORS[2]
    output[half_h:, half_w:] = COLORS[3]
    return output


def inspect_frame(frame: np.ndarray) -> tuple[bool, bool]:
    height, width = frame.shape[:2]
    sampled = np.array([frame[int(y * height), int(x * width)] for y, x in SAMPLES], dtype=int)
    return bool(np.abs(sampled - COLORS).max() <= 42), bool(sampled.max() <= 32)


def receive(index: int) -> int:
    api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, api)
    seen_pattern = False
    seen_cover = False
    try:
        if not capture.isOpened():
            print(json.dumps({"received_pattern": False, "received_cover_after_pattern": False,
                              "receiver_error": "The requested virtual input could not be opened"}))
            return 2
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                time.sleep(0.02)
                continue
            colored, covered = inspect_frame(frame)
            if seen_pattern and covered:
                seen_cover = True
                break
            seen_pattern |= colored
    finally:
        capture.release()
    print(json.dumps({"received_pattern": seen_pattern, "received_cover_after_pattern": seen_cover}))
    return 0 if seen_cover else 2


def send_frames(output: VirtualCameraOutput, frame: np.ndarray, duration: float) -> None:
    until = time.monotonic() + duration
    tick = time.monotonic()
    while tick < until:
        output.send_bgr(frame)
        tick += 1 / FPS
        time.sleep(max(0, tick - time.monotonic()))


def check(backend: str | None, capture_index: int | None) -> tuple[dict, int]:
    result = {"requested_backend": backend or "auto", "native_output_opened": False}
    output = VirtualCameraOutput(WIDTH, HEIGHT, FPS, backend_name=backend)
    reader = None
    try:
        output.open()
        result["native_output_opened"] = True
        result["device"] = output.device_name
        result["backend"] = output.camera.backend
        if capture_index is not None:
            reader = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--receive", str(capture_index)],
                stdout=subprocess.PIPE, text=True,
            )
        sample = pattern()
        send_frames(output, sample, 3.0 if reader is not None else 0.15)
        send_frames(output, np.zeros_like(sample), 1.5 if reader is not None else 0.15)
        result["native_output_sent"] = True
        if reader is None:
            result["receiver"] = "not_checked"
            return result, 0
        reply, _ = reader.communicate(timeout=7)
        result.update(json.loads(reply))
        return result, reader.returncode
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        result["error"] = str(exc) or type(exc).__name__
        return result, 2
    finally:
        if reader is not None and reader.poll() is None:
            reader.kill()
            reader.communicate()
        output.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("obs", "unitycapture", "v4l2loopback"))
    parser.add_argument("--capture-index", type=int, help="Index of the virtual input being tested")
    parser.add_argument("--receive", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.receive is not None:
        return receive(args.receive)
    if args.capture_index is not None and args.capture_index < 0:
        parser.error("--capture-index must point to an existing virtual input")
    result, code = check(args.backend, args.capture_index)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
