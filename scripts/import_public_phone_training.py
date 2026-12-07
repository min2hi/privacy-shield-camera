"""Create a train-only phone pool from Open Images' published photos and boxes."""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_public_card_images import fetch  # noqa: E402
from scripts.prepare_webcam_dataset import NAMES, annotation_lines  # noqa: E402

GROUP = "open-images-phone-specimen-families-unknown"
SOURCE = "https://storage.googleapis.com/openimages/web/download_v7.html"
DOWNLOAD = "https://open-images-dataset.s3.amazonaws.com/validation/"
IMAGE_LICENSE = "https://creativecommons.org/licenses/by/2.0/"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def import_pool(source_folder, destination, count):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    classes_path = source_folder / "classes.csv"
    boxes_path = source_folder / "boxes.csv"
    metadata_path = source_folder / "image-metadata.csv"
    phone = next(row["LabelName"] for row in csv_rows(classes_path) if row["DisplayName"] == "Mobile phone")
    boxes = defaultdict(list)
    for row in csv_rows(boxes_path):
        if row["LabelName"] == phone:
            boxes[row["ImageID"]].append(row)
    eligible = []
    for row in csv_rows(metadata_path):
        image_id = row["ImageID"]
        annotations = boxes.get(image_id)
        if (not annotations or row["License"] != IMAGE_LICENSE or row["Rotation"] != "0.0"
                or not row["OriginalLandingURL"] or not row["Author"]):
            continue
        if any(b["Confidence"] != "1" or b["IsGroupOf"] != "0" or b["IsDepiction"] != "0"
               for b in annotations):
            continue
        eligible.append((row, annotations))
    chosen = random.Random(42).sample(eligible, count)
    metadata = b"".join((json.dumps({"image": row, "boxes": annotations}, sort_keys=True) + "\n").encode()
                        for row, annotations in chosen)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary) / "pool"
        (root / "images/train").mkdir(parents=True)
        (root / "labels/train").mkdir(parents=True)
        (root / "source-metadata.jsonl").write_bytes(metadata)

        def get_image(item):
            row, annotations = item
            image_id = row["ImageID"]
            if not re.fullmatch(r"[a-f0-9]{16}", image_id):
                raise ValueError("Invalid Open Images identifier.")
            raw = fetch(DOWNLOAD + image_id + ".jpg")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 32:
                raise ValueError("Unreadable or tiny public image.")
            relative = Path("images/train") / (image_id + ".jpg")
            labels = [{"class": "cell phone", "track_id": str(index), "specimen_id": GROUP,
                       "box": [float(b[k]) for k in ("XMin", "YMin", "XMax", "YMax")]}
                      for index, b in enumerate(annotations)]
            lines, _ = annotation_lines(labels)
            encoded = "".join(lines).encode("utf-8")
            (root / relative).write_bytes(raw)
            (root / "labels/train" / (image_id + ".txt")).write_bytes(encoded)
            return {"image": relative.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                    "label_sha256": hashlib.sha256(encoded).hexdigest(),
                    "source": row["OriginalLandingURL"], "license": row["License"],
                    "author": row["Author"], "title": row["Title"],
                    "download_url": DOWNLOAD + image_id + ".jpg", "instances": len(labels)}

        with ThreadPoolExecutor(max_workers=6) as executor:
            items = list(executor.map(get_image, chosen))
        if len({item["sha256"] for item in items}) != len(items):
            raise ValueError("Source pool contains duplicate image bytes.")
        (root / "classes.json").write_text(json.dumps(NAMES), encoding="utf-8")
        with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "split", "group", "source", "license", "session_id", "specimen_ids"])
            for item in items:
                writer.writerow([item["image"], "train", GROUP, item["source"], item["license"],
                                 GROUP, json.dumps([GROUP])])
        report = {"kind": "published_real_photo_train_pool", "source": SOURCE,
                  "annotation_license": "CC BY 4.0 (Open Images annotations)",
                  "license_status": "Per-image publisher metadata; review originals before distribution",
                  "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                  "upstream_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (classes_path, boxes_path, metadata_path)},
                  "upstream_split": "validation", "project_split": "train", "group": GROUP,
                  "review_status": "preliminary_needs_visual_review",
                  "classes": NAMES, "images": items, "standalone_training_ready": False}
        (root / "source-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        root.rename(destination)
    return {"images": len(items), "instances": sum(item["instances"] for item in items),
            "eligible_images": len(eligible), "standalone_training_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Count must be positive.")
    print(json.dumps(import_pool(args.source_folder, args.destination, args.count), indent=2))
