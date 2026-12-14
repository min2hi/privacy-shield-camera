"""ONNX Runtime wrapper for the project's checked YuNet face detector (CPU & CUDA)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import sha256_file
from privacy_shield.inference.onnx_session import create_onnx_session, validate_onnx_device

STRIDES = (8, 16, 32)
OUTPUTS = [f"{kind}_{stride}" for kind in ("cls", "obj", "bbox", "kps") for stride in STRIDES]
SCORE_THRESHOLD = 0.68
NMS_THRESHOLD = 0.30
TOP_K = 50


class YuNetOnnx:
    def __init__(self, path: Path, sha256: str, threads: int = 1, device: str = "cpu") -> None:
        validate_onnx_device(device)
        if sha256_file(path) != sha256.lower():
            raise ValueError("ONNX YuNet SHA-256 mismatch")
        self.session = create_onnx_session(path, threads=threads, device=device)

        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)" or len(inputs[0].shape) != 4:
            raise ValueError("Expected a single float32 YuNet image input")
        if inputs[0].shape[:2] != [1, 3] or any(isinstance(dim, int) for dim in inputs[0].shape[2:]):
            raise ValueError("Expected YuNet with dynamic height and width")
        if set(OUTPUTS) != {output.name for output in self.session.get_outputs()}:
            raise ValueError("Unexpected YuNet detector outputs")
        self.input_name = inputs[0].name

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        padded = cv2.copyMakeBorder(
            frame, 0, (-height) % 32, 0, (-width) % 32, cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        outputs = self.session.run(OUTPUTS, {self.input_name: tensor})
        boxes_by_stride = []
        for level, stride in enumerate(STRIDES):
            # YuNet combines class and objectness scores by geometric mean.
            cls = np.clip(outputs[level][0, :, 0], 0, 1)
            obj = np.clip(outputs[level + 3][0, :, 0], 0, 1)
            scores = np.sqrt(cls * obj)
            selected = np.flatnonzero(scores >= SCORE_THRESHOLD)
            if not selected.size:
                continue
            rows, columns = np.divmod(selected, padded.shape[1] // stride)
            anchors = np.column_stack((columns, rows)).astype(np.float32)
            boxes = outputs[level + 6][0, selected].copy()
            boxes[:, :2] = (boxes[:, :2] + anchors) * stride
            boxes[:, 2:] = np.exp(boxes[:, 2:]) * stride
            boxes[:, :2] -= boxes[:, 2:] * 0.5
            landmarks = outputs[level + 9][0, selected].reshape(-1, 5, 2)
            landmarks = (landmarks + anchors[:, None, :]) * stride
            boxes_by_stride.append(np.column_stack((boxes, landmarks.reshape(-1, 10), scores[selected])))
        if not boxes_by_stride:
            return None
        faces = np.concatenate(boxes_by_stride)
        if len(faces) > 1:
            kept = cv2.dnn.NMSBoxes(
                faces[:, :4].astype(int).tolist(), faces[:, 14].tolist(), SCORE_THRESHOLD, NMS_THRESHOLD, top_k=TOP_K,
            )
            faces = faces[np.asarray(kept, dtype=np.intp).reshape(-1)]
        return faces
