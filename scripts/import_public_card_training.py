"""Import a provenance-preserving train-only pool of public synthetic card images."""

import argparse
import csv
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_public_card_images import BASE, LICENSE, fetch  # noqa: E402
from scripts.prepare_webcam_dataset import NAMES, annotation_lines  # noqa: E402

GROUP = "public-creditcard-v03-template-families-unknown"


def import_pool(destination, per_side, existing=None):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    metadata = fetch(BASE + "images/train/train.jsonl")
    rows = [json.loads(line) for line in metadata.splitlines() if line.strip()]
    existing_items = {}
    if existing is not None:
        existing = existing.resolve()
        audit = json.loads((existing / "source-audit.json").read_text(encoding="utf-8"))
        if (audit.get("kind") != "published_synthetic_train_pool" or audit.get("group") != GROUP
                or audit.get("source") != BASE or audit.get("license") != LICENSE
                or audit.get("metadata_sha256") != hashlib.sha256(metadata).hexdigest()):
            raise ValueError("Existing pool does not match the current source metadata.")
        existing_items = {Path(item["image"]).name: item for item in audit["images"]}
        if len(existing_items) != len(audit["images"]):
            raise ValueError("Existing pool has duplicate filenames.")
    rng = random.Random(42)
    chosen = []
    for side in (0, 1):
        eligible = [row for row in rows if row["objects"]["category"].count(side) == 1
                    and len(set(row["objects"]["category"]) & {0, 1}) == 1]
        known = [row for row in eligible if row["file_name"] in existing_items]
        side_name = "front" if side == 0 else "back"
        if any(existing_items[row["file_name"]]["side"] != side_name for row in known):
            raise ValueError("Existing pool card side differs from the source label.")
        if len(known) > per_side:
            raise ValueError("The expanded pool may not omit previously imported images.")
        remaining = [row for row in eligible if row["file_name"] not in existing_items]
        chosen.extend((side, row) for row in known + rng.sample(remaining, per_side - len(known)))
    if not existing_items.keys() <= {row["file_name"] for _, row in chosen}:
        raise ValueError("Some existing images are missing from the current source.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "pool"
        (root / "images/train").mkdir(parents=True)
        (root / "labels/train").mkdir(parents=True)
        (root / "source-metadata.jsonl").write_bytes(metadata)

        def get_image(item):
            side, row = item
            name = row["file_name"]
            if Path(name).name != name or Path(name).suffix.lower() != ".jpg":
                raise ValueError("Unexpected source image filename")
            old = existing_items.get(name)
            data = (existing / "images/train" / name).read_bytes() if old else fetch(BASE + "images/train/" + name)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (800, 800):
                raise ValueError("Unexpected source image dimensions")
            digest = hashlib.sha256(data).hexdigest()
            if old and digest != old["sha256"]:
                raise ValueError("Existing pool image hash mismatch.")
            stem = Path(name).stem
            boxes = [box for category, box in zip(row["objects"]["category"], row["objects"]["bbox"], strict=True)
                     if category == side]
            x, y, width, height = boxes[0]
            labels = [{"class": "credit_card", "track_id": "card", "specimen_id": GROUP,
                       "box": [x / 800, y / 800, (x + width) / 800, (y + height) / 800]}]
            lines, _ = annotation_lines(labels)
            relative = Path("images", "train", name)
            (root / relative).write_bytes(data)
            label_bytes = "".join(lines).encode("utf-8")
            if old:
                old_label = (existing / "labels/train" / (stem + ".txt")).read_bytes()
                if (hashlib.sha256(old_label).hexdigest() != old["label_sha256"]
                        or old_label.decode("utf-8").splitlines() != label_bytes.decode("utf-8").splitlines()):
                    raise ValueError("Existing pool label hash mismatch.")
            (root / "labels/train" / (stem + ".txt")).write_bytes(label_bytes)
            return {"image": relative.as_posix(), "sha256": digest,
                    "label_sha256": hashlib.sha256(label_bytes).hexdigest(),
                    "side": "front" if side == 0 else "back"}

        with ThreadPoolExecutor(max_workers=8) as pool:
            items = list(pool.map(get_image, chosen))
        if len({item["sha256"] for item in items}) != len(items):
            raise ValueError("Source pool contains duplicated image bytes.")
        (root / "classes.json").write_text(json.dumps(NAMES), encoding="utf-8")
        with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "split", "group", "source", "license", "session_id", "specimen_ids"])
            for item in items:
                writer.writerow([item["image"], "train", GROUP, BASE + item["image"], LICENSE,
                                 GROUP, json.dumps([GROUP])])
        report = {"kind": "published_synthetic_train_pool", "source": BASE, "license": LICENSE,
                  "seed": 42, "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                  "classes": NAMES, "group": GROUP, "images": items,
                  "front": per_side, "back": per_side, "standalone_training_ready": False}
        (root / "source-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        root.rename(destination)
    return {"images": len(items), "front": per_side, "back": per_side, "reused_images": len(existing_items),
            "imported": True, "standalone_training_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--per-side", type=int, default=32)
    parser.add_argument("--extend", type=Path, help="Reuse a verified earlier pool; keep the original unchanged.")
    args = parser.parse_args()
    if not 1 <= args.per_side <= 1500:
        parser.error("--per-side must be between 1 and 1500")
    print(json.dumps(import_pool(args.destination, args.per_side, args.extend), indent=2))
