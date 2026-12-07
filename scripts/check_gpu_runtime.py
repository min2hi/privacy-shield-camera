"""Require real CUDA inference using the local default ONNX model."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))
from privacy_shield.bootstrap import detector_assets  # noqa: E402
from privacy_shield.inference.onnx_yolo import OnnxYolo  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402


def main():
    config = ConfigLoader(APP / "configs/default.yaml")
    model, _ = detector_assets(config)
    if model.suffix != ".onnx":
        raise RuntimeError("Build the local ONNX export before checking CUDA.")
    detector = OnnxYolo(model, config.get("model.image_size"), config.get("model.cpu_threads", 2), "cuda")
    frame = np.zeros((config.get("camera.height"), config.get("camera.width"), 3), np.uint8)
    detector.detect(frame, None, config.get("model.confidence"), config.get("model.iou"))
    print(json.dumps({"runtime_version": ort.__version__, "providers": detector.session.get_providers(),
                      "inference_completed": True}, indent=2))


if __name__ == "__main__":
    main()
