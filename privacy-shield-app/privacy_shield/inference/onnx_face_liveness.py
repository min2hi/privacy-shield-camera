"""Passive 3D face liveness & 2D artwork/poster filter via MiniFASNetV2 ONNX (Apache-2.0)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import ModelManifest
from privacy_shield.inference.onnx_session import create_onnx_session, validate_onnx_device

_INPUT_SIZE = 80
_CONTEXT_SCALE = 2.7
_YUNET_LIVE_MIN_SCORE = 0.68
_DEFAULT_MIN_LIVE_PROB = 0.50
_ARTWORK_HARD_REJECT_PROB = 0.04
_POSTER_TEXT_VETO_PROB = 0.10
_MIN_EYE_SEPARATION_RATIO = 0.22


class OnnxFaceLiveness:
    """Distinguish live 3D human faces from 2D wall paintings, framed photos, and posters."""

    def __init__(
        self,
        model_path: Path,
        manifest_path: Path,
        threads: int = 2,
        device: str = "cpu",
        *,
        min_live_prob: float = _DEFAULT_MIN_LIVE_PROB,
    ) -> None:
        validate_onnx_device(device)
        manifest = ModelManifest.load(manifest_path)
        manifest.validate_asset(model_path)
        self.session = create_onnx_session(model_path, threads=threads, device=device)

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Expected single float32 input and 3-class output for MiniFASNetV2")
        in_shape = inputs[0].shape
        out_shape = outputs[0].shape
        if len(in_shape) != 4 or in_shape[1:] != [3, _INPUT_SIZE, _INPUT_SIZE]:
            raise ValueError(f"Unsupported MiniFASNetV2 input shape: {in_shape}")
        if len(out_shape) != 2 or out_shape[1] != 3:
            raise ValueError(f"Unsupported MiniFASNetV2 output shape: {out_shape}")

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.min_live_prob = float(min_live_prob)

    @staticmethod
    def crop_context_patch(
        frame: np.ndarray,
        bbox: Sequence[int],
        scale: float = _CONTEXT_SCALE,
        *,
        face_object: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Crop 2.7x context around [x, y, w, h] (with optional roll alignment) and resize to 80x80."""
        fh, fw = frame.shape[:2]
        x, y, w, h = (int(bbox[0]), int(bbox[1]), max(1, int(bbox[2])), max(1, int(bbox[3])))
        cx = x + w * 0.5
        cy = y + h * 0.5

        working = frame
        if face_object is not None and len(face_object) >= 14:
            dx = float(face_object[6]) - float(face_object[4])
            dy = float(face_object[7]) - float(face_object[5])
            if math.hypot(dx, dy) >= _MIN_EYE_SEPARATION_RATIO * max(w, h):
                angle_deg = math.degrees(math.atan2(dy, dx))
                if abs(angle_deg) > 12.0:
                    rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
                    working = cv2.warpAffine(frame, rot, (fw, fh), borderMode=cv2.BORDER_REPLICATE)

        eff_scale = min((fh - 1) / float(h), min((fw - 1) / float(w), float(scale)))
        new_w = w * eff_scale
        new_h = h * eff_scale
        box_side = max(2.0, min(new_w, new_h))

        x1 = int(round(cx - box_side * 0.5))
        y1 = int(round(cy - box_side * 0.5))
        x2 = int(round(x1 + box_side))
        y2 = int(round(y1 + box_side))

        if x1 < 0:
            x2 -= x1
            x1 = 0
        if y1 < 0:
            y2 -= y1
            y1 = 0
        if x2 > fw - 1:
            x1 = max(0, x1 - (x2 - (fw - 1)))
            x2 = fw - 1
        if y2 > fh - 1:
            y1 = max(0, y1 - (y2 - (fh - 1)))
            y2 = fh - 1

        crop = working[y1 : y2 + 1, x1 : x2 + 1]
        if crop.size == 0:
            return np.zeros((_INPUT_SIZE, _INPUT_SIZE, 3), dtype=np.uint8)
        return cv2.resize(crop, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_LINEAR)

    def predict_proba(
        self,
        frame: np.ndarray,
        bbox: Sequence[int],
        *,
        face_object: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """Return (p_paper_print, p_live_human, p_screen_or_artwork) probabilities."""
        patch = self.crop_context_patch(frame, bbox, face_object=face_object)
        tensor = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        shifted = logits - float(np.max(logits))
        exp_scores = np.exp(shifted)
        probs = exp_scores / float(np.sum(exp_scores))
        return float(probs[0]), float(probs[1]), float(probs[2])

    @staticmethod
    def _has_valid_landmark_anatomy(face_object: Sequence[float] | np.ndarray | None) -> bool:
        """Verify YuNet confidence >= 0.68 and roll-invariant eye -> nose -> mouth topology."""
        if face_object is None or len(face_object) < 15:
            return True
        if float(face_object[14]) < _YUNET_LIVE_MIN_SCORE:
            return False
        ex1, ey1 = float(face_object[4]), float(face_object[5])
        ex2, ey2 = float(face_object[6]), float(face_object[7])
        nx, ny = float(face_object[8]), float(face_object[9])
        mx = 0.5 * (float(face_object[10]) + float(face_object[12]))
        my = 0.5 * (float(face_object[11]) + float(face_object[13]))
        eye_mx, eye_my = 0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2)

        # In YuNet, point 0 is right eye (viewer's left, smaller x) and point 1 is left eye (larger x);
        # 90-degree clockwise normal (-ey_vec_y, ey_vec_x) points toward nose & mouth at ANY head roll angle.
        w_box = max(1.0, float(face_object[2]))
        h_box = max(1.0, float(face_object[3]))
        vx, vy = ex2 - ex1, ey2 - ey1
        norm_len = math.hypot(vx, vy)
        if norm_len < _MIN_EYE_SEPARATION_RATIO * max(w_box, h_box):
            # Side-profile yaw foreshortens 2D eye separation; verify upright eye-above-mouth order.
            return eye_my < my
        down_x, down_y = -vy / norm_len, vx / norm_len
        nose_proj = (nx - eye_mx) * down_x + (ny - eye_my) * down_y
        mouth_proj = (mx - nx) * down_x + (my - ny) * down_y
        return nose_proj > 0.0 and mouth_proj > 0.0

    def is_live_for_biometrics(
        self,
        frame: np.ndarray,
        bbox: Sequence[int],
        *,
        face_object: Sequence[float] | np.ndarray | None = None,
    ) -> bool:
        """Strict liveness check for owner enrollment & owner verification (blocks 2D photo spoofing)."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        if not self._has_valid_landmark_anatomy(face_object):
            return False
        _, p_live, _ = self.predict_proba(frame, bbox, face_object=face_object)
        return p_live >= self.min_live_prob

    def is_live_human_face(
        self,
        frame: np.ndarray,
        bbox: Sequence[int],
        *,
        face_object: Sequence[float] | np.ndarray | None = None,
        text_detector: Any | None = None,
    ) -> bool:
        """Fail-closed artwork gate: reject 2D wall paintings/posters while keeping masked/tilted humans."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        if not self._has_valid_landmark_anatomy(face_object):
            return False

        _, p_live, _ = self.predict_proba(frame, bbox, face_object=face_object)
        if p_live < _ARTWORK_HARD_REJECT_PROB:
            return False

        # Tier 3: Reject printed advertising posters where low liveness (< 0.32) co-occurs
        # with printed masthead typography above/around the upper portrait (never below the chin,
        # where real humans wear lanyards, shirt logos, or hold ID cards).
        if text_detector is not None and p_live < _POSTER_TEXT_VETO_PROB:
            fh, fw = frame.shape[:2]
            x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            px, py_top, py_mid = round(w * 0.65), round(h * 1.00), round(h * 0.15)
            poster_header_roi = (
                max(0, x - px),
                max(0, y - py_top),
                min(fw, x + w + px),
                min(fh, y + py_mid),
            )
            if text_detector.has_printed_text(frame, poster_header_roi):
                return False

        return True
