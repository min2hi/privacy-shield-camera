"""Screen the published Credit Card V0.3 validation images using local privacy masks."""

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_card_rules import APP, ConfigLoader, build_pipeline, opaque_regions  # noqa: E402

BASE = "https://huggingface.co/datasets/lambdaWalker/creditCardDetectionDS/resolve/main/"
LICENSE = "Apache-2.0 (as declared by the dataset publisher)"


def fetch(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def download(destination, per_side):
    destination.mkdir(parents=True, exist_ok=False)
    metadata = fetch(BASE + "images/val/val.jsonl")
    rows = [json.loads(line) for line in metadata.splitlines() if line.strip()]
    rng = random.Random(42)
    chosen = []
    for side in (0, 1):
        matches = [row for row in rows if row["objects"]["category"].count(side) == 1
                   and len(set(row["objects"]["category"]) & {0, 1}) == 1]
        chosen.extend(rng.sample(matches, per_side))

    def get_image(row):
        name = row["file_name"]
        if Path(name).name != name or Path(name).suffix.lower() != ".jpg":
            raise ValueError("Unexpected public image filename")
        data = fetch(BASE + "images/val/" + name)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (800, 800):
            raise ValueError("Unexpected image dimensions")
        (destination / name).write_bytes(data)
        return {"file": name, "sha256": hashlib.sha256(data).hexdigest(), "objects": row["objects"]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(get_image, chosen))
    manifest = {"source": BASE, "license": LICENSE, "kind": "published_synthetic",
                "split": "val", "seed": 42, "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                "images": images}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def measure(folder, config):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    pipeline = build_pipeline(config)
    all_rules = sorted(pipeline.detector.supported_class_names & config.get("model.class_mask_presets").keys())
    results = []
    for item in manifest["images"]:
        raw = (folder / item["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Public image checksum mismatch")
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        height, width = frame.shape[:2]
        objects = item["objects"]
        targets = [(category, list(map(float, box)))
                   for category, box in zip(objects["category"], objects["bbox"], strict=True)]
        for mode, classes in (("card_only", ["credit_card"]), ("all_rules", all_rules)):
            pipeline.reset_tracking()
            pipeline.mask_owner_face = pipeline.mask_strangers_face = mode == "all_rules"
            output, metrics = pipeline.process_frame(frame, classes)
            if metrics["state"] != "protected":
                raise RuntimeError("Public image pipeline failed")
            opaque = opaque_regions(pipeline.masker, output, metrics["detections"])
            fractions = []
            for category, (x, y, w, h) in targets:
                if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                    raise ValueError("Invalid source bounding box")
                fractions.append((category, float(opaque[int(y):int(np.ceil(y+h)), int(x):int(np.ceil(x+w))].mean())))
            card = next((category, coverage) for category, coverage in fractions if category in (0, 1))
            text = [coverage for category, coverage in fractions if category == 2]
            results.append({"file": item["file"], "side": "front" if card[0] == 0 else "back", "mode": mode,
                            "card_coverage": card[1], "text_regions": len(text),
                            "fully_covered_text_regions": sum(value == 1 for value in text),
                            "all_text_covered": bool(text) and all(value == 1 for value in text),
                            "masked_frame_fraction": float(opaque.mean())})
    return {"kind": manifest["kind"], "source": manifest["source"], "split": manifest["split"],
            "metadata_sha256": manifest["metadata_sha256"], "images": len(manifest["images"]), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", type=int, metavar="IMAGES_PER_SIDE")
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.download is not None and not 1 <= args.download <= 100):
        parser.error("Use a new report and between 1 and 100 images per card side.")
    if args.download is not None:
        download(args.folder, args.download)
    with TemporaryDirectory() as scratch:
        config = ConfigLoader(args.config)
        config.set("face_recognition.template_path", str(Path(scratch) / "unused.npy"))
        report = measure(args.folder, config)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    for mode in ("card_only", "all_rules"):
        rows = [row for row in report["results"] if row["mode"] == mode]
        print(mode, "full cards", sum(row["card_coverage"] == 1 for row in rows), "/", len(rows),
              "all text", sum(row["all_text_covered"] for row in rows), "/", len(rows))
