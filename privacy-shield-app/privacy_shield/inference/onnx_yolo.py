"""Local ONNX inference for Ultralytics YOLO detection exports."""

from __future__ import annotations

import ast
from collections.abc import Collection
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class OnnxYolo:
    def __init__(self, path: Path, image_size: int, threads: int, device: str = "cpu") -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if device not in ("cpu", "cuda"):
            raise ValueError("ONNX device must be cpu or cuda")
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Requested ONNX provider {provider} is unavailable.")
        if device == "cuda" and callable(getattr(ort, "preload_dlls", None)):
            ort.preload_dlls()
        providers = [provider, "CPUExecutionProvider"] if device == "cuda" else [provider]
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Could not initialize requested ONNX provider {provider}.")
        if device == "cuda":
            self.session.disable_fallback()
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Expected one float32 image input and one YOLO detection output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        shape = inputs[0].shape
        if len(shape) != 4 or shape[0] not in (1, "batch", None) or shape[1] != 3:
            raise ValueError(f"Unsupported YOLO image input: {shape}")
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = self._class_names(metadata.get("names", ""))
        if metadata.get("task") != "detect":
            raise ValueError("Expected a YOLO detection model")
        arguments = ast.literal_eval(metadata.get("args", "{}"))
        self.has_nms = bool(arguments.get("nms", False) or arguments.get("end2end", False))
        self.stride = int(metadata.get("stride", 32))
        if self.stride < 1:
            raise ValueError("YOLO stride must be positive")
        self.image_size = ((int(image_size) + self.stride - 1) // self.stride) * self.stride
        self.static_size = tuple(shape[2:]) if all(isinstance(dim, int) for dim in shape[2:]) else None

    @staticmethod
    def _class_names(raw: str) -> dict[int, str]:
        try:
            parsed = ast.literal_eval(raw)
            names = dict(enumerate(parsed)) if isinstance(parsed, (list, tuple)) else parsed
            if not isinstance(names, dict):
                raise ValueError
            names = {int(key): value for key, value in names.items()}
            if set(names) != set(range(len(names))) or not names or not all(
                isinstance(value, str) and value for value in names.values()
            ):
                raise ValueError
            return names
        except (TypeError, ValueError, SyntaxError) as exc:
            raise ValueError("YOLO ONNX metadata requires a contiguous class map") from exc

    def _preprocess(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        input_h, input_w = self.static_size or (self.image_size, self.image_size)
        gain = min(input_h / height, input_w / width)
        resized_w, resized_h = round(width * gain), round(height * gain)
        delta_x, delta_y = input_w - resized_w, input_h - resized_h
        if self.static_size is None:
            delta_x %= self.stride
            delta_y %= self.stride
        left, top = delta_x // 2, delta_y // 2
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, delta_y - top, left, delta_x - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        tensor *= 1 / 255
        return tensor[None], gain, left, top

    def detect(
        self, frame: np.ndarray, classes: Collection[int] | None, confidence: float, iou: float
    ) -> list[dict]:
        if classes is not None and not classes:
            return []
        tensor, gain, left, top = self._preprocess(frame)
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError(f"Unexpected YOLO output shape {output.shape}")
        if self.has_nms:
            if output.shape[2] != 6:
                raise ValueError("YOLO output with NMS must have six columns")
            rows = output[0]
            rows = rows[rows[:, 4] > confidence]
            boxes = rows[:, :4].copy()
            scores, labels = rows[:, 4], rows[:, 5].astype(np.intp)
            if classes is not None:
                keep = np.isin(labels, list(classes))
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        else:
            if output.shape[1] != 4 + len(self.names):
                raise ValueError(f"YOLO class count does not match output shape {output.shape}")
            boxes, scores, labels = self._decode_raw(output[0], classes, confidence, iou)

        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / gain, 0, frame.shape[1])
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / gain, 0, frame.shape[0])
        boxes[:, :2] = np.floor(boxes[:, :2])
        boxes[:, 2:] = np.ceil(boxes[:, 2:])
        return [
            {"class_name": self.names[int(label)], "confidence": float(score),
             "bbox": tuple(int(coordinate) for coordinate in box)}
            for box, score, label in zip(boxes, scores, labels, strict=True)
            if box[2] > box[0] and box[3] > box[1]
        ]

    @staticmethod
    def _decode_raw(output, classes, confidence, iou):
        class_scores = output[4:]
        if classes is None:
            viable = np.max(class_scores, axis=0) > confidence
        else:
            viable = np.max(class_scores[list(classes)], axis=0) > confidence
        scores_by_class = class_scores[:, viable]
        labels = np.argmax(scores_by_class, axis=0)
        scores = scores_by_class[labels, np.arange(len(labels))]
        xywh = output[:4, viable].T.copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        if classes is not None:
            keep = np.isin(labels, list(classes))
            xywh, scores, labels = xywh[keep], scores[keep], labels[keep]
        indexes = []
        for label in np.unique(labels):
            group = np.flatnonzero(labels == label)
            kept = cv2.dnn.NMSBoxes(
                xywh[group].tolist(), scores[group].tolist(), confidence, iou, top_k=300,
            )
            indexes.extend(group[i] for i in kept)
        indexes.sort(key=lambda index: scores[index], reverse=True)
        boxes = xywh[indexes]
        boxes[:, 2:] += boxes[:, :2]
        return boxes, scores[indexes], labels[indexes]
