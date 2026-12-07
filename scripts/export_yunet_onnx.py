"""Export the verified YuNet weights with dynamic image dimensions."""

import argparse
import hashlib
import sys
from pathlib import Path

import onnx

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))

from privacy_shield.inference.face_recognizer import FaceRecognizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = APP / "models/face_detection_yunet.onnx"
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != FaceRecognizer._MODEL_CHECKSUMS[source.name]:
        raise ValueError("Bundled YuNet weights failed integrity validation")

    model = onnx.load_model_from_string(data)
    shape = model.graph.input[0].type.tensor_type.shape
    for index, name in enumerate(("height", "width"), start=2):
        shape.dim[index].dim_param = name
    for output in model.graph.output:
        stride = output.name.rsplit("_", maxsplit=1)[1]
        output.type.tensor_type.shape.dim[1].dim_param = f"locations_{stride}"
    del model.graph.value_info[:]
    converted = model.SerializeToString()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file() and args.output.read_bytes() == converted:
        print(hashlib.sha256(converted).hexdigest())
        return 0
    with args.output.open("xb") as stream:
        stream.write(converted)
    print(hashlib.sha256(converted).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
