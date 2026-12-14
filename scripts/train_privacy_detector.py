"""Audit a labeled privacy dataset and optionally fine-tune a local detector."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

APP_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CLASSES = {
    "cell phone", "smartphone_screen", "id_card", "credit_card", "receipt", "document", "qr_code",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_dataset(root):
    names = json.loads((root / "classes.json").read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("classes.json must be a nonempty ordered JSON array.")
    if len(names) != len(set(names)) or not set(names) <= CLASSES:
        raise ValueError(f"Class names must be unique and chosen from {sorted(CLASSES)}.")

    paths = {split: [] for split in SPLITS}
    instances = {split: dict.fromkeys(names, 0) for split in SPLITS}
    groups = {}
    specimen_splits = {}
    session_splits = {}
    image_hashes = set()
    snapshot = hashlib.sha256(json.dumps(names).encode())
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"image", "split", "group", "source", "license"}
        if not expected <= set(reader.fieldnames or []):
            raise ValueError(f"manifest.csv requires the fields {sorted(expected)}.")
        webcam_fields = {"session_id", "specimen_ids"}
        has_webcam_metadata = bool(webcam_fields.intersection(reader.fieldnames))
        if has_webcam_metadata and not webcam_fields.issubset(reader.fieldnames):
            raise ValueError("Webcam manifests need both session_id and specimen_ids.")
        rows = sorted(reader, key=lambda row: row["image"] or "")
    for row in rows:
        if not all((row.get(field) or "").strip() for field in expected):
            raise ValueError("Each manifest row needs image, split, group, source and license.")
        split = row["split"].strip()
        rel = Path(row["image"])
        if split not in SPLITS or rel.parts[:2] != ("images", split) or rel.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Invalid split or image path: {rel}")
        label_rel = Path("labels", *rel.parts[1:]).with_suffix(".txt")
        path, labels = (root / rel).resolve(), (root / label_rel).resolve()
        if not path.is_relative_to(root) or not labels.is_relative_to(root):
            raise ValueError(f"Dataset file escapes its root: {rel}")
        if groups.setdefault(row["group"].strip(), split) != split:
            raise ValueError(f"Group {row['group']} appears in multiple splits.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in image_hashes:
            raise ValueError(f"Duplicate image content: {rel}")
        image_hashes.add(digest)
        label_bytes = labels.read_bytes()
        if has_webcam_metadata:
            session = (row["session_id"] or "").strip()
            if not session or session_splits.setdefault(session, split) != split:
                raise ValueError(f"Missing or cross-split session_id in {rel}.")
            specimens = json.loads(row["specimen_ids"] or "null")
            if not isinstance(specimens, list) or not all(isinstance(s, str) and s.strip() for s in specimens):
                raise ValueError(f"specimen_ids must be a JSON array of nonempty identifiers in {rel}.")
            if not specimens and label_bytes.strip():
                raise ValueError(f"Labeled objects need specimen_ids in {rel}.")
            for specimen in specimens:
                if specimen_splits.setdefault(specimen.strip(), split) != split:
                    raise ValueError(f"Specimen {specimen!r} appears in multiple splits.")
        for line in label_bytes.decode("utf-8").splitlines():
            if not line.strip():
                continue
            column = line.split()
            if len(column) != 5:
                raise ValueError(f"Expected YOLO xywh box in {label_rel}: {line!r}")
            index = int(column[0])
            x, y, width, height = map(float, column[1:])
            if (
                not 0 <= index < len(names)
                or not (0 < width <= 1 and 0 < height <= 1)
                or not width / 2 - 1e-6 <= x <= 1 - width / 2 + 1e-6
                or not height / 2 - 1e-6 <= y <= 1 - height / 2 + 1e-6
            ):
                raise ValueError(f"Invalid normalized box or class in {label_rel}.")
            instances[split][names[index]] += 1
        snapshot.update(json.dumps([rel.as_posix(), row, digest], sort_keys=True).encode())
        snapshot.update(hashlib.sha256(label_bytes).digest())
        paths[split].append(path)
    for split in SPLITS:
        if not paths[split] or not all(instances[split].values()):
            raise ValueError(f"The {split} split needs examples of every chosen class.")
    return names, paths, {
        "dataset_sha256": snapshot.hexdigest(),
        "split_images": {split: len(files) for split, files in paths.items()},
        "class_instances": instances,
        "webcam_metadata_checked": has_webcam_metadata,
    }


def write_data_spec(run, names, paths):
    data = {"path": run.as_posix(), "names": names}
    for split, images in paths.items():
        listing = run / f"{split}.txt"
        listing.write_text("".join(f"{image.as_posix()}\n" for image in images), encoding="utf-8")
        data[split] = listing.as_posix()
    spec = run / "data.yaml"
    spec.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return spec


def train(args, names, paths, audit):
    base = args.base.resolve()
    if not base.is_file() or base.suffix.lower() != ".pt":
        raise ValueError("Supply a trusted local PyTorch checkpoint with --base.")
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    spec = write_data_spec(run, names, paths)
    (run / "dataset-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(APP_ROOT / "privacy-shield-app"))
    from privacy_shield.inference.object_detector import HYBRID_PRIVACY_CLASSES
    from ultralytics import YOLO

    model = YOLO(str(base))
    cache_mode: bool | str = args.cache if args.cache in ("ram", "disk") else False
    model.train(
        data=str(spec), epochs=args.epochs, imgsz=args.image_size, device=args.device,
        project=str(run), name="training", seed=args.seed, workers=args.workers, plots=False,
        amp=args.amp, pretrained=True, batch=args.batch, cache=cache_mode,
    )
    best = Path(model.trainer.best)
    candidate = run / "privacy-detector.pt"
    shutil.copy2(best, candidate)
    learned = YOLO(str(candidate)).names
    if [learned[i] for i in sorted(learned)] != names:
        raise ValueError("Candidate class map differs from the audited dataset.")
    manifest = {
        "schema_version": 1,
        "model_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "supported_privacy_classes": sorted(set(names) | HYBRID_PRIVACY_CLASSES),
        "learned_classes": names,
        "status": "candidate",
        "source": "Local fine-tuning on a provenance-audited YOLO dataset",
        "dataset_sha256": audit["dataset_sha256"],
        "base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path = run / "privacy-detector.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    config = yaml.safe_load((APP_ROOT / "privacy-shield-app/configs/default.yaml").read_text(encoding="utf-8"))
    config["model"].update({
        "path": candidate.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "optimized_path": (run / "privacy-detector.onnx").as_posix(),
        "optimized_manifest_path": (run / "privacy-detector.onnx.manifest.json").as_posix(),
        "learned_confidence": {},
    })
    config["model"].pop("phone_reference", None)
    (run / "candidate.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    print(f"Candidate saved to {candidate}. Evaluate the held-out test split before release.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--base", type=Path, default=APP_ROOT / "privacy-shield-app/models/yolov8n.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4, help="Image batch size; start small for a 6 GB GPU.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable mixed-precision Tensor Core training on CUDA.")
    parser.add_argument("--cache", choices=("false", "ram", "disk"), default="false", help="Cache training images.")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes.")
    args = parser.parse_args()
    if args.train and (args.output is None or args.epochs < 1 or args.image_size < 32 or args.batch < 1):
        parser.error("Training requires a new --output directory and positive parameters.")
    names, paths, audit = read_dataset(args.dataset.resolve())
    print(json.dumps(audit, indent=2), flush=True)
    if args.train:
        train(args, names, paths, audit)


if __name__ == "__main__":
    main()
