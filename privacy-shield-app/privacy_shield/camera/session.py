"""Run one capture-to-output session independently of the desktop toolkit."""

from __future__ import annotations

import math
import threading
import time
from functools import partial

import cv2
import numpy as np

from privacy_shield.camera.capture import DEMO_DEVICE, open_capture
from privacy_shield.camera.output_process import (
    ProcessVirtualCameraOutput,
    disable_background_throttling,
)
from privacy_shield.camera.output_publisher import OutputPublisher
from privacy_shield.logging_config import get_logger
from privacy_shield.privacy.masking import apply_solid_mask

logger = get_logger(__name__)
_UNSET = object()


def rotate_zone(zone, clockwise_degrees):
    """Map a normalized zone between the camera surface and upright preview."""
    left, top, right, bottom = zone
    if clockwise_degrees == 90:
        return 1 - bottom, left, 1 - top, right
    if clockwise_degrees == 180:
        return 1 - right, 1 - bottom, 1 - left, 1 - top
    if clockwise_degrees == 270:
        return top, 1 - right, bottom, 1 - left
    return zone


def mirror_zone(zone):
    left, top, right, bottom = zone
    return 1 - right, top, 1 - left, bottom


class CameraSession:
    def __init__(
        self,
        pipeline,
        device_index=0,
        selected_classes=None,
        virtual_output=None,
        capture_factory=None,
        sleep_fn=None,
        output_factory=None,
        *,
        on_frame=None,
        on_camera_error=None,
        on_enrollment=None,
        on_enrollment_frame=None,
    ):
        self.pipeline = pipeline
        self.device_index = device_index
        self.selected_classes = list(selected_classes or ())
        self._stopped = threading.Event()
        self.safe_mode_active = True
        self.override_mask_mode = None
        self.fixed_zones: tuple[tuple[float, ...], ...] = ()
        self._flip_horizontal = False
        self.enroll_pose_index = -1
        self.enroll_start_time = 0.0
        self._enrolling = False
        self._last_enroll_preview = 0.0
        self.capture_factory = capture_factory or open_capture
        self.width = int(pipeline.config.get("camera.width", 640))
        self.height = int(pipeline.config.get("camera.height", 480))
        fps = pipeline.config.get("camera.fps", 30)
        self.max_age = pipeline.config.get("camera.max_frame_age_ms", 800) / 1000
        backend = pipeline.config.get("output.virtual_camera.backend")
        factory = output_factory or partial(ProcessVirtualCameraOutput, backend_name=backend)
        opaque = self._fallback("paused_safe", "OUTPUT COVERED")[0]
        self.output = OutputPublisher(
            (lambda: virtual_output) if virtual_output is not None else partial(factory, self.width, self.height, fps),
            opaque, fps, self.max_age,
        )
        self._output_enabled = virtual_output is not None or (
            pipeline.config.get("output.virtual_camera.enabled", False) and device_index != DEMO_DEVICE
        )
        self.sleep_fn = sleep_fn or time.sleep
        self._config_lock = threading.Lock()
        self._pipeline_lock = threading.Lock()
        self._pending = {}
        self._revision = 0
        self._applied_revision = 0
        self._last_preview = 0.0
        self.on_frame = on_frame
        self.on_camera_error = on_camera_error
        self.on_enrollment = on_enrollment
        self.on_enrollment_frame = on_enrollment_frame

    @property
    def running(self):
        return not self._stopped.is_set()

    @property
    def policy_revision(self):
        with self._config_lock:
            return self._revision

    def begin_enrollment(self):
        with self._pipeline_lock:
            with self._config_lock:
                self.pipeline.face_recognizer.begin_enrollment()
                self._enrolling = True
                self._last_enroll_preview = 0.0
                self._revision += 1
                self.output.configure(self._revision, cover=True)

    def finish_enrollment(self, *, save):
        with self._pipeline_lock:
            try:
                success = self.pipeline.face_recognizer.finish_enrollment(save=save)
            except OSError:
                logger.exception("Could not persist local face template")
                success = False
            if save and not success:
                return False
            with self._config_lock:
                self._enrolling = False
                self.enroll_pose_index = -1
                self._revision += 1
                self.output.configure(self._revision, cover=not self.safe_mode_active)
            self.pipeline.reset_tracking()
            return success

    def delete_face_template(self) -> bool:
        with self._pipeline_lock:
            removed = bool(self.pipeline.face_recognizer.delete_registered_faces())
            self.pipeline.reset_tracking()
            return removed

    def request_pose_enrollment(self, pose_index):
        with self._config_lock:
            self.enroll_pose_index = pose_index
            self.enroll_start_time = time.monotonic()
            self._revision += 1
            self.output.configure(self._revision)

    def update_config(
        self, safe_mode=None, override_mask=_UNSET, selected_classes=None,
        confidence=None, mask_owner_face=None, mask_strangers_face=None,
        virtual_camera_enabled=None, default_mask_mode=None, expand_ratio=None,
        hold_frames=None,
        reset_tracking=None, fixed_zones=None, flip_horizontal=None,
    ):
        pending = {
            "confidence": confidence,
            "mask_owner_face": mask_owner_face,
            "mask_strangers_face": mask_strangers_face,
            "default_mask_mode": default_mask_mode,
            "expand_ratio": expand_ratio,
            "hold_frames": hold_frames,
            "reset_tracking": reset_tracking,
        }
        with self._config_lock:
            if safe_mode is not None:
                self.safe_mode_active = safe_mode
            if override_mask is not _UNSET:
                self.override_mask_mode = override_mask
            if selected_classes is not None:
                self.selected_classes = list(selected_classes)
            if fixed_zones is not None:
                self.fixed_zones = tuple(tuple(zone) for zone in fixed_zones)
            orientation_changed = flip_horizontal is not None and flip_horizontal != self._flip_horizontal
            if orientation_changed:
                self._flip_horizontal = flip_horizontal
            self._pending.update({key: value for key, value in pending.items() if value is not None})
            self._revision += 1
            if virtual_camera_enabled is not None:
                self._output_enabled = virtual_camera_enabled
            self.output.configure(
                self._revision, enabled=virtual_camera_enabled, cover=safe_mode is False or orientation_changed,
            )

    def _get_config(self):
        with self._config_lock:
            safe_mode = self.safe_mode_active and not self._enrolling
            config = (safe_mode, self.override_mask_mode, self.selected_classes.copy())
            self._applied_revision = self._revision
            self._applied_zones = self.fixed_zones
            self._applied_flip = self._flip_horizontal
            pending, self._pending = self._pending, {}
        reset = pending.pop("reset_tracking", False)
        if pending or reset:
            with self._pipeline_lock:
                properties = {
                    "confidence": (self.pipeline.detector, "confidence"),
                    "mask_owner_face": (self.pipeline, "mask_owner_face"),
                    "mask_strangers_face": (self.pipeline, "mask_strangers_face"),
                    "default_mask_mode": (self.pipeline.masker, "default_mask_mode"),
                    "expand_ratio": (self.pipeline.masker, "expand_ratio"),
                    "hold_frames": (getattr(self.pipeline, "smoothing", None), "hold_frames"),
                }
                for key, value in pending.items():
                    target, name = properties[key]
                    if target is not None:
                        setattr(target, name, value)
                self.pipeline.reset_tracking()
        return config

    def _fallback(self, state, message, error=None):
        frame = self.pipeline.privacy_screen(
            np.zeros((self.height, self.width, 3), dtype=np.uint8), message
        )
        metrics = {
            "state": state, "fps": 0.0, "latency_ms": 0.0,
            "detected_count": 0, "detections": [],
        }
        if error is not None:
            metrics["error"] = error
        return frame, metrics

    def _publish(self, frame, metrics, captured_at=None):
        with self._config_lock:
            revision = self._revision
            safe_mode = self.running and self.safe_mode_active and not self._enrolling
        now = time.perf_counter()
        timestamp = now if captured_at is None else captured_at
        deadline = timestamp + self.max_age
        if metrics["state"] == "protected":
            if not safe_mode:
                frame, metrics = self._fallback("paused_safe", "OUTPUT COVERED")
            elif revision != self._applied_revision:
                frame, metrics = self._fallback("starting", "APPLYING POLICY")
            elif now >= deadline:
                frame, metrics = self._fallback("degraded", "FRAME TOO OLD", "Xử lý chậm")
        if captured_at is not None:
            metrics["capture_to_preview_ms"] = round((now - captured_at) * 1000, 1)
        live = metrics["state"] == "protected"
        if live:
            metrics["preview_deadline"] = deadline
        self.output.submit(frame if live else None, revision, timestamp)
        metrics["policy_revision"] = revision
        state = metrics["state"]
        if state != getattr(self, "_last_preview_state", None) or now - self._last_preview >= 1 / 30:
            self._last_preview = now
            self._last_preview_state = state
            if self.on_frame is not None:
                self.on_frame(frame, metrics)

    @staticmethod
    def _estimate_pose(recognize, shape, *, mirrored: bool = False):
        try:
            return recognize.estimate_head_pose(shape, mirrored=mirrored)
        except TypeError:
            pose = recognize.estimate_head_pose(shape)
            return pose if mirrored else ((3 - pose) if pose in (1, 2) else pose)

    def _emit_enrollment_guide(self, frame, faces, detected_pose, target_pose=-1, *, liveness_ok: bool = True):
        callback = self.on_enrollment_frame
        if callback is None:
            return
        now = time.monotonic()
        if now - self._last_enroll_preview < 1 / 15:
            return
        self._last_enroll_preview = now
        h, w = frame.shape[:2]
        scale = min(1.0, 320.0 / max(1, w))
        pw, ph = max(1, round(w * scale)), max(1, round(h * scale))
        guide = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame.copy()
        already_mirrored = bool(getattr(self, "_applied_flip", False))
        if not already_mirrored:
            guide = cv2.flip(guide, 1)
        if not faces:
            hint = "Chưa thấy khuôn mặt trong khung hình"
        elif len(faces) > 1:
            hint = "Chỉ để một khuôn mặt trong khung hình"
        else:
            fx, fy, fw, fh = faces[0]["bbox"]
            if already_mirrored:
                gx1, gx2 = round(fx * scale), round((fx + fw) * scale)
            else:
                gx2 = pw - round(fx * scale)
                gx1 = pw - round((fx + fw) * scale)
            gy1, gy2 = round(fy * scale), round((fy + fh) * scale)
            pose_ok = detected_pose == target_pose if target_pose >= 0 else detected_pose in (0, 1, 2)
            ready = min(fw, fh) >= 100 and pose_ok and liveness_ok
            color = (152, 198, 140) if ready else (140, 185, 220)
            cv2.rectangle(guide, (max(0, gx1), max(0, gy1)), (min(pw - 1, gx2), min(ph - 1, gy2)), color, 2)
            if min(fw, fh) < 100:
                hint = "Đưa khuôn mặt lại gần camera hơn"
            elif not liveness_ok:
                hint = "Cải thiện ánh sáng và tránh lóa kính để chụp mẫu"
            elif detected_pose == -2:
                hint = "Giữ đầu ngang tầm mắt, tránh cúi hoặc ngửa quá nhiều"
            elif detected_pose == 1:
                hint = "Đã nhận diện góc nghiêng trái"
            elif detected_pose == 2:
                hint = "Đã nhận diện góc nghiêng phải"
            else:
                hint = "Đã nhận diện góc nhìn thẳng"
        callback(guide, hint)

    def _handle_enrollment(self, frame):
        with self._config_lock:
            enrolling = self._enrolling
            pose, started = self.enroll_pose_index, self.enroll_start_time
        if not enrolling and pose < 0:
            return
        recognize = self.pipeline.face_recognizer
        liveness = getattr(recognize, "liveness_detector", None)
        mirrored = bool(getattr(self, "_applied_flip", False))
        detected_pose = None
        liveness_ok = True
        with self._pipeline_lock:
            faces = recognize.detect_faces(frame)
            if len(faces) == 1:
                face = faces[0]
                _, _, width, height = face["bbox"]
                shape = face["face_object"]
                detected_pose = self._estimate_pose(recognize, shape, mirrored=mirrored)
                if liveness is not None:
                    liveness_ok = bool(liveness.is_live_for_biometrics(frame, face["bbox"], face_object=shape))
                if pose >= 0 and min(width, height) >= 100 and detected_pose == pose and liveness_ok:
                    with self._config_lock:
                        still_active = (pose, started) == (self.enroll_pose_index, self.enroll_start_time)
                    if not still_active:
                        return
                    success = recognize.register_face_pose(frame, face["bbox"], pose, face_object=shape)
                    if success:
                        if enrolling:
                            self._emit_enrollment_guide(frame, faces, detected_pose, pose, liveness_ok=True)
                        self._finish_enrollment(pose, started, True, "Đã lấy mẫu")
                        return
        if enrolling:
            self._emit_enrollment_guide(frame, faces, detected_pose, pose, liveness_ok=liveness_ok)
        if pose >= 0 and time.monotonic() - started > 5:
            self._finish_enrollment(pose, started, False, "Cần đúng một khuôn mặt thật rõ nét, ở đúng góc")

    def _finish_enrollment(self, pose, started, success, message):
        with self._config_lock:
            if (pose, started) != (self.enroll_pose_index, self.enroll_start_time):
                return
            self.enroll_pose_index = -1
        if self.on_enrollment is not None:
            self.on_enrollment(success, message)

    def _process(self, frame, safe_mode, override_mask, classes, rotation=0):
        if not safe_mode:
            return self._fallback("paused_safe", "OUTPUT COVERED")
        face_on = self.pipeline.face_rec_enabled and (
            self.pipeline.mask_owner_face or self.pipeline.mask_strangers_face
        )
        if not classes and not self._applied_zones and not face_on:
            return self._fallback("degraded", "NO ACTIVE RULE", "Bật một quy tắc hoặc thêm vùng che.")
        with self._pipeline_lock:
            self.pipeline.masker.override_mask_mode = override_mask
            processed, metrics = self.pipeline.process_frame(frame, selected_classes=classes)
        if metrics.get("unsupported_classes"):
            return self._fallback("degraded", "RULE NOT AVAILABLE", "Có quy tắc chưa khả dụng")
        if metrics.get("state") != "protected":
            return self._fallback("error", "PROCESSING ERROR", "Không xử lý được khung hình")
        h, w = processed.shape[:2]
        for zone in self._applied_zones:
            left, top, right, bottom = rotate_zone(zone, rotation)
            x1, x2 = math.floor(left * w), math.ceil(right * w)
            if self._applied_flip:
                # Keep the previously covered edge as well as the reflected zone boundary.
                x1, x2 = w - x2 - 1, w - x1
            apply_solid_mask(processed, (x1, math.floor(top * h), x2, math.ceil(bottom * h)))
        metrics["fixed_zone_count"] = len(self._applied_zones)
        metrics["source_rotation"] = rotation
        metrics["source_flipped"] = self._applied_flip
        return processed, metrics

    def run(self):
        disable_background_throttling()
        config = self.pipeline.config
        fps = config.get("camera.fps", 30)
        max_failures = config.get("camera.max_read_failures", 30)
        retry_delay = config.get("camera.read_retry_delay_ms", 30) / 1000
        failed_reads = 0
        capture = None
        previous_orientation = None

        try:
            with self._config_lock:
                self.output.configure(self._revision, enabled=self._output_enabled, cover=not self.safe_mode_active)
            if hasattr(self.pipeline, "reset_tracking"):
                self.pipeline.reset_tracking()
            capture = self.capture_factory(self.device_index)
            if not capture.isOpened():
                raise RuntimeError("Không mở được nguồn camera")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, fps)
            while self.running:
                safe_mode, override, classes = self._get_config()
                ok, frame = capture.read()
                captured_at = getattr(capture, "captured_at", None) or time.perf_counter()
                if not self.running:
                    break
                if not ok or frame is None:
                    failed_reads += 1
                    self._publish(*self._fallback("error", "CAMERA DISCONNECTED", "camera disconnected"))
                    if failed_reads >= max_failures:
                        self._report_camera_error("Camera mất kết nối")
                        break
                    self.sleep_fn(retry_delay)
                    continue
                rotation = getattr(capture, "rotation", 0)
                orientation = (rotation, self._applied_flip)
                orientation_changed = previous_orientation is not None and orientation != previous_orientation
                if orientation_changed:
                    with self._config_lock:
                        self.output.configure(self._revision, cover=True)
                if (failed_reads or orientation_changed) and hasattr(self.pipeline, "reset_tracking"):
                    with self._pipeline_lock:
                        self.pipeline.reset_tracking()
                previous_orientation = orientation
                failed_reads = 0
                try:
                    if self._applied_flip:
                        frame = cv2.flip(frame, 1)
                    self._handle_enrollment(frame)
                    processed, metrics = self._process(frame, safe_mode, override, classes, rotation)
                except Exception:
                    logger.exception("Frame processing failed")
                    processed, metrics = self._fallback("error", "PROCESSING ERROR", "Không xử lý được khung hình")
                metrics.setdefault("source_rotation", rotation)
                metrics.setdefault("source_flipped", self._applied_flip)
                self._publish(processed, metrics, captured_at)
        except Exception:
            logger.exception("Camera session failed")
            self._publish(*self._fallback("error", "CAMERA ERROR", "Không mở được camera"))
            self._report_camera_error("Không mở được camera. Hãy kiểm tra quyền truy cập và nguồn đang chọn.")
        finally:
            self.stop()
            if capture is not None:
                capture.release()
            self.output.wait_closed(5)

    def _report_camera_error(self, message):
        if self.on_camera_error is not None:
            self.on_camera_error(message)

    def stop(self):
        self._stopped.set()
        self.output.shutdown()
