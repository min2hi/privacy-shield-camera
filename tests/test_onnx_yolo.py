"""Check the local ONNX decoder without relying on a trained model prediction."""

from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
from privacy_shield.inference.onnx_yolo import OnnxYolo


def test_explicit_cuda_does_not_silently_fall_back(monkeypatch, tmp_path):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        OnnxYolo(tmp_path / "model.onnx", 320, 2, "cuda")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "preload_dlls", lambda: None, raising=False)
    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
    ))
    with pytest.raises(RuntimeError, match="initialize"):
        OnnxYolo(tmp_path / "model.onnx", 320, 2, "cuda")


def test_raw_outputs_match_yolo_class_filter_and_class_aware_nms():
    # Box 2 duplicates box 1. Box 3 overlaps both and has a different winning class.
    raw = np.array([
        [20, 20, 20, 50],
        [20, 20, 20, 50],
        [12, 12, 12, 10],
        [12, 12, 12, 10],
        [0.9, 0.8, 0.6, 0.25],
        [0.1, 0.2, 0.95, 0.3],
    ], dtype=np.float32)
    boxes, _, labels = OnnxYolo._decode_raw(raw, None, 0.5, 0.5)
    assert labels.tolist() == [1, 0]
    np.testing.assert_array_equal(boxes, [[14, 14, 26, 26], [14, 14, 26, 26]])
    _, _, selected = OnnxYolo._decode_raw(raw, {0}, 0.5, 0.5)
    assert selected.tolist() == [0]


def test_letterbox_tensor_and_output_coordinates_use_the_same_padding():
    model = object.__new__(OnnxYolo)
    model.static_size = None
    model.image_size = 320
    model.stride = 32
    model.input_name = "images"
    model.output_name = "detections"
    model.names = {0: "cell phone"}
    model.has_nms = False

    def run(outputs, feeds):
        assert outputs == ["detections"]
        tensor = feeds["images"]
        assert tensor.shape == (1, 3, 192, 320)
        np.testing.assert_allclose(tensor[0, :, 6, 1], [200 / 255, 100 / 255, 0.0])
        return [np.array([[[80], [66], [40], [40], [0.9]]], dtype=np.float32)]

    model.session = SimpleNamespace(run=run)
    frame = np.full((720, 1280, 3), (0, 100, 200), dtype=np.uint8)
    assert model.detect(frame, [0], 0.25, 0.45)[0]["bbox"] == (240, 160, 400, 320)
