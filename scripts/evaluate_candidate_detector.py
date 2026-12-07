"""Measure learned detections on an audited validation or held-out test split."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_privacy_detector import read_dataset, write_data_spec  # noqa: E402


def evaluate(dataset, checkpoint, manifest, split, image_size, device):
    names, paths, audit = read_dataset(dataset.resolve())
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    with checkpoint.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if metadata.get("model_sha256") != model_hash:
        raise ValueError("Candidate model hash mismatch.")
    if metadata.get("dataset_sha256") != audit["dataset_sha256"]:
        raise ValueError("Candidate was trained with a different dataset snapshot.")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO

    model = YOLO(str(checkpoint.resolve()))
    if [model.names[i] for i in sorted(model.names)] != names:
        raise ValueError("Candidate class map differs from the dataset.")
    with TemporaryDirectory() as scratch:
        run = Path(scratch)
        spec = write_data_spec(run, names, paths)
        metrics = model.val(data=str(spec), split=split, imgsz=image_size, device=device,
                            workers=0, plots=False, project=str(run), name="validation")
    scores = dict.fromkeys(names)
    keys = ("precision", "recall", "map50", "map50_95")
    for index, class_id in enumerate(metrics.ap_class_index):
        scores[names[int(class_id)]] = dict(zip(keys, map(float, metrics.class_result(index)), strict=True))
    return {"dataset_sha256": audit["dataset_sha256"], "model_sha256": model_hash,
            "split": split, "images": len(paths[split]), "image_size": image_size,
            "mean": dict(zip(keys, map(float, metrics.mean_results()), strict=True)),
            "by_class": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.image_size < 32:
        parser.error("Use a new output file and an image size of at least 32.")
    report = evaluate(args.dataset, args.checkpoint, args.manifest, args.split,
                      args.image_size, args.device)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
