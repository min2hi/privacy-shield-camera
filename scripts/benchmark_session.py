"""Measure unique frames and privacy-cover latency through the production camera session."""

from __future__ import annotations

import argparse
import multiprocessing
import queue
import sys
import threading
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import psutil

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))

from privacy_shield.bootstrap import build_pipeline  # noqa: E402
from privacy_shield.camera.capture import DemoVideoCapture  # noqa: E402
from privacy_shield.camera.output_process import CameraBackendError, ProcessVirtualCameraOutput  # noqa: E402
from privacy_shield.camera.session import CameraSession  # noqa: E402
from privacy_shield.camera.virtual_output import fit_processed_frame  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402

SYNC = 0xAD
ROWS, COLS = 6, 8
COVER = 0
UNREADABLE = -1
WINDOW_SECONDS = 10


def mark(frame, sequence):
    data = bytes([SYNC]) + sequence.to_bytes(4, "big")
    word = np.frombuffer(data + bytes([zlib.crc32(data) & 255]), dtype=np.uint8)
    grid = np.unpackbits(word).reshape((ROWS, COLS)) * np.uint8(208) + np.uint8(24)
    height, width = frame.shape[:2]
    patch = cv2.resize(grid, (width // 5, height // 5), interpolation=cv2.INTER_NEAREST)
    frame[:patch.shape[0], :patch.shape[1]] = patch[:, :, None]
    return frame


def read_marker(frame):
    height, width = frame.shape[:2]
    dy, dx = (height // 5) / ROWS, (width // 5) / COLS
    rows = ((np.arange(ROWS) + 0.5) * dy).astype(int)
    columns = ((np.arange(COLS) + 0.5) * dx).astype(int)
    samples = frame[rows[:, None], columns, :].mean(axis=2)
    word = np.packbits(samples > 128).tobytes()
    if word[0] != SYNC or word[-1] != zlib.crc32(word[:-1]) & 255:
        return None
    return int.from_bytes(word[1:-1], "big")


def receive_directshow(index, size, fps, stop, events):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not camera.isOpened():
            events.put(("error", "DirectShow could not open the requested input index"))
            return
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        camera.set(cv2.CAP_PROP_FPS, fps)
        last = None
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.01)
                continue
            seen_at = time.perf_counter()
            received_size = (frame.shape[1], frame.shape[0])
            if received_size != size:
                events.put(("resolution", received_size))
                events.put(("error", f"DirectShow decoded {received_size}, expected {size}"))
                return
            sequence = read_marker(frame)
            if sequence is None:
                sequence = UNREADABLE
            if sequence != last or sequence == COVER:
                if last is None:
                    events.put(("resolution", received_size))
                events.put((sequence, seen_at))
                last = sequence
    finally:
        camera.release()


class MemoryOutput:
    def __init__(self, events):
        self.events = events
        self.last = None

    def open(self):
        pass

    def close(self):
        pass

    def send_bgr(self, frame):
        now = time.perf_counter()
        sequence = read_marker(frame)
        if sequence is None:
            sequence = UNREADABLE
        if sequence != self.last or sequence == COVER:
            self.events.put((sequence, now))
            self.last = sequence


class Profile:
    def __init__(self, capture, output_size):
        self.capture = capture
        self.output_size = output_size
        self.resume = threading.Event()
        self.resume.set()
        self.waiting = threading.Event()
        self.blocked_at = None
        self.captured_at = None
        self.stages = defaultdict(list)
        self.source_timestamps = {}
        self.sequence = 0

    def __getattr__(self, name):
        return getattr(self.capture, name)

    def read(self):
        if not self.resume.is_set():
            self.blocked_at = time.perf_counter()
            self.waiting.set()
            self.resume.wait(5)
        started = time.perf_counter()
        ok, frame = self.capture.read()
        finished = time.perf_counter()
        self.captured_at = getattr(self.capture, "captured_at", None) or finished
        if ok:
            self.stages["capture_read"].append((finished - started) * 1000)
        return ok, frame

    def attach_timer(self, component, method, stage, transform=None):
        original = getattr(component, method)

        def measured(*args, **kwargs):
            start = time.perf_counter()
            value = original(*args, **kwargs)
            self.stages[stage].append((time.perf_counter() - start) * 1000)
            return value if transform is None else transform(value)

        setattr(component, method, measured)

    def tag_live(self, result):
        frame, metrics = result
        if metrics["state"] == "protected":
            self.sequence += 1
            self.source_timestamps[self.sequence] = self.captured_at
            frame = fit_processed_frame(frame, *self.output_size)
            mark(frame, self.sequence)
        return frame, metrics


def percentiles(samples):
    if not samples:
        return None
    p50, p95 = np.percentile(samples, [50, 95])
    return {"p50": round(float(p50), 2), "p95": round(float(p95), 2), "samples": len(samples)}


def unexpected_after_cover(events, timestamps, first_cover, resumed, first_fresh):
    """Count undecodable or old live frames between the cover and confirmed recovery."""
    return sum(
        1 for sequence, seen_at in events
        if first_cover <= seen_at <= first_fresh and sequence != COVER
        and (seen_at < resumed or timestamps.get(sequence, -1) < resumed)
    )


def summarize(events, timestamps, begin, end):
    unique = {}
    for sequence, seen_at in events:
        if sequence != COVER and sequence in timestamps and begin <= seen_at < end:
            unique.setdefault(sequence, seen_at)
    fps = len(unique) / (end - begin)
    arrivals = sorted(unique.values())
    worst_fps = None
    if end - begin >= WINDOW_SECONDS:
        worst_count = bisect_left(arrivals, begin + WINDOW_SECONDS)
        for departed in arrivals[:bisect_left(arrivals, end - WINDOW_SECONDS)]:
            # Counts can fall only just after an arrival leaves the left edge.
            # Include arrivals entering the right edge at that same instant.
            count = bisect_right(arrivals, departed + WINDOW_SECONDS) - bisect_right(arrivals, departed)
            worst_count = min(worst_count, count)
        worst_fps = worst_count / WINDOW_SECONDS
    return {
        "unique_frames_received": len(unique),
        "unique_fps": round(fps, 2),
        "worst_10s_fps": worst_fps,
        "source_to_receiver_ms": percentiles([
            (seen_at - timestamps[seq]) * 1000 for seq, seen_at in unique.items()
        ]),
    }


def run(args, config, source=None, event_loop=None):
    capture = source.inbox if source is not None else DemoVideoCapture()
    pipeline = build_pipeline(config)
    output_size = (int(config.get("camera.width", 640)), int(config.get("camera.height", 480)))
    profile = Profile(capture, output_size)
    raw_screen = pipeline.privacy_screen
    pipeline.privacy_screen = lambda *pos, **kw: mark(raw_screen(*pos, **kw), COVER)
    classes = sorted(pipeline.detector.supported_class_names & config.get("model.class_mask_presets").keys())
    profile.attach_timer(pipeline.detector.model, "detect" if pipeline.detector.engine == "onnxruntime" else "predict", "yolo")
    if pipeline.detector.phone_model is not None:
        profile.attach_timer(pipeline.detector.phone_model, "detect", "phone_reference")
    profile.attach_timer(pipeline.detector, "_detect_qr_and_cards", "qr_and_documents")
    profile.attach_timer(pipeline.face_recognizer, "detect_faces", "yunet")
    profile.attach_timer(pipeline.masker, "apply_masks", "masking")
    profile.attach_timer(pipeline, "process_frame", "pipeline", profile.tag_live)

    context = multiprocessing.get_context("spawn")
    native = args.capture_index is not None
    events = context.Queue() if native else queue.SimpleQueue()
    stop_receiver = context.Event() if native else None
    receiver = None
    output = MemoryOutput(events) if not native else None
    native_errors = []

    def native_output(width, height, fps):
        adapter = ProcessVirtualCameraOutput(width, height, fps, backend_name=args.backend)
        original_open = adapter.open

        def open_output():
            try:
                original_open()
            except CameraBackendError as exc:
                native_errors.append(str(exc))
                raise

        adapter.open = open_output
        profile.attach_timer(adapter, "_send_frame", "native_send_and_ack")
        return adapter

    def preview(frame, metrics):
        if metrics["state"] != "protected":
            return
        started = time.perf_counter()
        np.ascontiguousarray(frame).copy()
        profile.stages["preview_owned_frame_copy"].append((time.perf_counter() - started) * 1000)

    session = CameraSession(
        pipeline, selected_classes=classes, virtual_output=output,
        capture_factory=lambda _: profile, output_factory=native_output, on_frame=preview,
    )
    session.update_config(
        virtual_camera_enabled=True, flip_horizontal=source.default_horizontal_flip if source is not None else False,
    )
    worker = threading.Thread(target=session.run, daemon=True)
    report = {
        "source": "qt_webcam" if source is not None else "synthetic_camera",
        "receiver": "directshow" if native else "in_process",
        "resolution": [session.width, session.height],
        "receiver_resolution": None if native else [session.width, session.height],
        "fps_window_seconds": WINDOW_SECONDS,
        "model": Path(pipeline.detector.model_path).name,
        "model_sha256": pipeline.detector.manifest.model_sha256 if pipeline.detector.manifest else None,
        "qr_backend": pipeline.detector.qr_backend,
        "onnx_threads": config.get("model.cpu_threads", 2),
        "model_device": config.get("model.device", "cpu"),
        "onnx_providers": pipeline.detector.model.session.get_providers() if pipeline.detector.engine == "onnxruntime" else [],
        "requested_seconds": args.duration,
        "thresholds": {"min_unique_fps": args.min_fps, "max_manual_cover_p95_ms": args.max_cover_ms},
    }
    observations = []

    def collect():
        if event_loop is not None:
            event_loop.processEvents()
        while True:
            try:
                sequence, received = events.get_nowait()
            except queue.Empty:
                break
            if sequence == "error":
                raise RuntimeError(received)
            if sequence == "resolution":
                report["receiver_resolution"] = list(received)
            else:
                observations.append((sequence, received))
        state, detail = session.output.status
        if state == "error":
            if native_errors:
                raise CameraBackendError(native_errors[-1])
            raise RuntimeError(detail)

    def wait_for(predicate, seconds, failure):
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            collect()
            match = predicate()
            if match is not None:
                return match
            time.sleep(0.005)
        raise TimeoutError(failure)

    def next_frame(cover, after):
        start_index = bisect_left(observations, after, key=lambda item: item[1])
        for sequence, observed_at in observations[start_index:]:
            if (sequence == COVER) == cover and (cover or profile.source_timestamps.get(sequence, -1) >= after):
                return observed_at
        return None

    worker.start()
    try:
        if source is not None:
            source.start()
        if native:
            wait_for(lambda: True if session.output.status[0] in {"sending", "covering"} else None,
                     8, "Native sender did not open")
            size = (session.width, session.height)
            receiver = context.Process(
                target=receive_directshow,
                args=(args.capture_index, size, config.get("camera.fps", 30), stop_receiver, events),
            )
            receiver.start()
        wait_for(lambda: next_frame(False, 0), 7, "Receiver did not see a marked live frame")
        process = psutil.Process()
        cpu_start = process.cpu_times()
        rss_start = process.memory_info().rss
        start = time.perf_counter()
        prepared_start = profile.sequence
        end = start + args.duration
        wait_for(lambda: True if time.perf_counter() >= end else None, args.duration + 2, "Run timed out")
        report["pipeline_live_frames_prepared"] = profile.sequence - prepared_start
        cpu_end = process.cpu_times()
        report.update(summarize(observations, profile.source_timestamps, start, end))
        cpu_seconds = cpu_end.user - cpu_start.user + cpu_end.system - cpu_start.system
        report["session_process_cpu_cores_mean"] = round(cpu_seconds / args.duration, 2)
        report["process_rss_start_mib"] = round(rss_start / 1024**2, 2)
        report["process_rss_end_mib"] = round(process.memory_info().rss / 1024**2, 2)
        covers = []
        unexpected = 0
        for _ in range(args.cover_trials):
            clicked = time.perf_counter()
            session.update_config(safe_mode=False)
            covered = wait_for(lambda clicked=clicked: next_frame(True, clicked), 3, "Receiver did not see an emergency cover")
            covers.append((covered - clicked) * 1000)
            hold_until = covered + 0.5
            wait_for(lambda until=hold_until: True if time.perf_counter() >= until else None, 2, "Cover hold timed out")
            resumed = time.perf_counter()
            session.update_config(safe_mode=True)
            fresh = wait_for(lambda resumed=resumed: next_frame(False, resumed), 3, "Receiver did not see resumed video")
            unexpected += unexpected_after_cover(observations, profile.source_timestamps, covered, resumed, fresh)
        report["manual_cover_ms"] = percentiles(covers)
        report["unexpected_transitions_after_cover"] = unexpected
        if source is None:
            profile.resume.clear()
            try:
                wait_for(lambda: profile.waiting.is_set() or None, 2, "Could not hold the synthetic source")
                stalled = profile.blocked_at
                covered = wait_for(lambda: next_frame(True, stalled), 3, "No cover on held input")
                report["source_stall_to_cover_ms"] = round((covered - stalled) * 1000, 2)
            finally:
                profile.resume.set()
        sustained_fps = report["worst_10s_fps"] if report["worst_10s_fps"] is not None else report["unique_fps"]
        passed = (sustained_fps >= args.min_fps and report["manual_cover_ms"]["p95"] <= args.max_cover_ms
                  and unexpected == 0)
        report["status"] = "passed" if passed else "threshold_failed"
        return report, 0 if passed else 1
    except CameraBackendError as exc:
        report.update(status="native_backend_unavailable", error=str(exc))
        return report, 2
    except (RuntimeError, OSError) as exc:
        report.update(status="measurement_failed", error=str(exc))
        return report, 1
    finally:
        session.stop()
        profile.resume.set()
        if source is not None:
            source.stop()
        worker.join(6)
        if receiver is not None:
            stop_receiver.set()
            receiver.join(1)
            if receiver.is_alive():
                receiver.kill()
                receiver.join(1)
            receiver.close()
        if native:
            events.close()
        report["stages_ms"] = {stage: percentiles(values) for stage, values in sorted(profile.stages.items())}


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument("--capture-index", type=int, help="Native DirectShow virtual input index (Windows only)")
    parser.add_argument("--backend", choices=("obs", "unitycapture"))
    parser.add_argument("--camera-id", help="Opt in to a physical source. Use a test chart and unplug other inputs.")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--qr-backend", choices=("zxing", "opencv"), help="Override the configured QR detector")
    parser.add_argument("--qr-candidate", dest="qr_backend", action="store_const", const="zxing", help=argparse.SUPPRESS)
    parser.add_argument("--duration", type=float, default=45)
    parser.add_argument("--cover-trials", type=int, default=5)
    parser.add_argument("--min-fps", type=float, default=24)
    parser.add_argument("--max-cover-ms", type=float, default=250)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (0 < args.duration <= 3600 and 1 <= args.cover_trials <= 100 and args.min_fps >= 0 and args.max_cover_ms > 0):
        parser.error("Specify a positive duration up to one hour, 1–100 trials and valid thresholds")
    if args.capture_index is not None and (args.capture_index < 0 or sys.platform != "win32"):
        parser.error("DirectShow capture requires a nonnegative input index on Windows")
    if args.backend and args.capture_index is None:
        parser.error("--backend requires --capture-index")
    if args.camera_id and args.capture_index is None:
        parser.error("--camera-id requires a native receiver")

    qt_app = None
    source = None
    if args.list_cameras or args.camera_id:
        from privacy_shield.desktop.camera_source import QtCameraSource, camera_id
        from PySide6.QtMultimedia import QMediaDevices
        from PySide6.QtWidgets import QApplication

        qt_app = QApplication([])
        devices = {camera_id(device): device for device in QMediaDevices.videoInputs() if bytes(device.id())}
        if args.list_cameras:
            print(json.dumps({key: device.description() for key, device in devices.items()}, ensure_ascii=False))
            qt_app.shutdown()
            return 0
        if args.camera_id not in devices:
            parser.error("Choose a connected source from --list-cameras")

    with TemporaryDirectory() as scratch:
        config = ConfigLoader(args.config)
        config.set("face_recognition.template_path", str(Path(scratch) / "unused-face.npy"))
        if args.qr_backend:
            config.set("model.qr_backend", args.qr_backend)
        if qt_app is not None:
            source = QtCameraSource(devices[args.camera_id], config)
        report, code = run(args, config, source, qt_app)
        if qt_app is not None:
            from PySide6.QtCore import QCoreApplication, QEvent

            source.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            qt_app.shutdown()
    content = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print(content, end="")
    return code


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
