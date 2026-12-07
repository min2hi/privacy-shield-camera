"""Export reviewed webcam frames and annotations as an audited YOLO dataset."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_privacy_detector import APP_ROOT, SPLITS, read_dataset  # noqa: E402

NAMES = ["id_card", "credit_card", "cell phone"]
RESERVED = APP_ROOT / "packaging/card-regression-videos.json"
FIELDS = ["image", "split", "group", "source", "license", "session_id", "specimen_ids", "video_sha256", "frame"]


def validate_clip_splits(clips):
    sessions, specimens, hashes = {}, {}, set()
    for clip in clips:
        split, session, digest = clip.get("split"), clip.get("session_id"), clip.get("video_sha256")
        if split not in SPLITS or not isinstance(session, str) or not session.strip():
            raise ValueError("Each clip requires a split and session_id.")
        if (
            not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest) or digest in hashes
        ):
            raise ValueError("Each clip requires a unique video hash.")
        hashes.add(digest)
        if sessions.setdefault(session.strip(), split) != split:
            raise ValueError("Session appears in multiple splits.")
        identities = {obj.get("specimen_id") for labels in clip["frames"] if labels for obj in labels}
        if "review_specimen" in clip:
            identities.add(clip["review_specimen"])
        for specimen in identities:
            if not isinstance(specimen, str) or not specimen.strip():
                raise ValueError("Every object requires a specimen_id.")
            if specimens.setdefault(specimen.strip(), split) != split:
                raise ValueError("Specimen appears in multiple splits.")


def annotation_lines(labels):
    if not isinstance(labels, list):
        raise ValueError("Use null for an unreviewed frame or a list of reviewed objects.")
    lines = []
    tracks = set()
    specimens = set()
    for obj in labels:
        name, track, specimen = obj["class"], obj["track_id"], obj["specimen_id"]
        if name not in NAMES or not all(isinstance(s, str) and s.strip() for s in (track, specimen)):
            raise ValueError("Each annotation needs a supported class, track_id and specimen_id.")
        if track.strip() in tracks:
            raise ValueError("Duplicate track_id in frame.")
        tracks.add(track.strip())
        specimens.add(specimen.strip())
        x1, y1, x2, y2 = obj["box"]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("Expected four numeric normalized coordinates.")
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Invalid normalized xyxy box.")
        xywh = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        lines.append(f"{NAMES.index(name)} " + " ".join(f"{v:.9f}" for v in xywh) + "\n")
    return lines, sorted(specimens)


def intake_audit(spec, media_root):
    """Check readiness before decoding or exporting private source frames."""
    if spec.get("schema") != 1 or spec.get("kind") != "webcam" or not spec.get("clips"):
        raise ValueError("Expected a version-1 webcam manifest with clips.")
    clips = spec["clips"]
    validate_clip_splits(clips)
    reserved = set(json.loads(RESERVED.read_text(encoding="utf-8")).values())
    counts = {split: dict.fromkeys(NAMES, 0) for split in SPLITS}
    sessions = {split: set() for split in SPLITS}
    specimens = {split: {name: set() for name in NAMES} for split in SPLITS}
    rows = []
    blockers = []
    review_status = spec.get("review_status", "")
    if review_status.startswith("preliminary_permission"):
        blockers.append("Manifest requires permission and independent dataset review.")
    elif review_status.startswith("preliminary"):
        blockers.append("Manifest requires full-resolution label and permission review.")
    for clip in clips:
        split = clip["split"]
        sessions[split].add(clip["session_id"].strip())
        path = (media_root / clip["file"]).resolve()
        if not path.is_relative_to(media_root.resolve()):
            raise ValueError("Clip must be inside the manifest directory.")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != clip["video_sha256"]:
            raise ValueError("Annotations refer to a different video.")
        if digest in reserved:
            raise ValueError("Reserved regression video cannot enter this dataset.")
        if not clip.get("source", "").strip() or not clip.get("permission", "").strip():
            raise ValueError("Each clip needs source and permission.")
        reviewed = negative = positive = 0
        for labels in clip["frames"]:
            if labels is None:
                continue
            annotation_lines(labels)
            reviewed += 1
            if not labels:
                negative += 1
                continue
            positive += 1
            for obj in labels:
                name = obj["class"]
                counts[split][name] += 1
                specimens[split][name].add(obj["specimen_id"].strip())
        if not reviewed:
            blockers.append(f"{clip['file']}: no reviewed frames.")
        rows.append({"file": clip["file"], "split": split, "frames": len(clip["frames"]),
                     "reviewed": reviewed, "positive_frames": positive, "negative_frames": negative,
                     "unreviewed": len(clip["frames"]) - reviewed})
    for split, classes in counts.items():
        missing = [name for name, count in classes.items() if count == 0]
        if missing:
            blockers.append(f"The {split} split needs examples of every chosen class: {', '.join(missing)}")
    return {"ready_for_export": not blockers, "blockers": blockers, "clips": rows,
            "class_instances": counts, "sessions": {split: len(ids) for split, ids in sessions.items()},
            "specimens_by_class": {split: {name: len(ids) for name, ids in classes.items()}
                                   for split, classes in specimens.items()}}


def export_clip(clip, media_root, output, writer, seen, reserved):
    split, session, source, permission = (clip[key].strip() for key in ("split", "session_id", "source", "permission"))
    if split not in SPLITS or not all((session, source, permission)):
        raise ValueError("Each clip needs a split, session_id, source and permission.")
    media = (media_root / clip["file"]).resolve()
    if not media.is_relative_to(media_root):
        raise ValueError("Clip must be inside the manifest directory.")
    with media.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest in reserved:
        raise ValueError("Reserved regression video cannot enter this dataset.")
    if digest != clip["video_sha256"]:
        raise ValueError("Annotations refer to a different video.")
    if digest in seen:
        raise ValueError("Duplicate source video.")
    seen.add(digest)
    if not isinstance(clip["frames"], list) or not clip["frames"]:
        raise ValueError("Expected a nonempty frame list in decoding order.")
    camera = cv2.VideoCapture(str(media))
    reviewed = 0
    try:
        for index, labels in enumerate(clip["frames"]):
            ok, frame = camera.read()
            if not ok:
                raise ValueError(f"{media.name}: unable to decode frame {index}.")
            if labels is None:
                continue
            lines, specimens = annotation_lines(labels)
            stem = f"{digest}-{index}"
            image = Path("images", split, stem + ".png")
            if not cv2.imwrite(str(output / image), frame):
                raise OSError(f"Could not write frame {index}.")
            (output / "labels" / split / (stem + ".txt")).write_text("".join(lines), encoding="utf-8")
            writer.writerow([image.as_posix(), split, session, source, permission, session,
                             json.dumps(specimens), digest, index])
            reviewed += 1
        if camera.read()[0]:
            raise ValueError(f"{media.name}: frame list ends before the video.")
        if not reviewed:
            raise ValueError(f"{media.name}: no reviewed frames.")
    finally:
        camera.release()


def append_training_pool(pool, output, writer):
    """Merge an audited public source only into train, preserving its group."""
    pool = pool.resolve()
    audit = json.loads((pool / "source-audit.json").read_text(encoding="utf-8"))
    kind = audit.get("kind")
    if kind not in {"published_synthetic_train_pool", "published_real_photo_train_pool"}:
        raise ValueError("Expected an audited train-only public pool.")
    if kind == "published_real_photo_train_pool" and audit.get("review_status") != "approved_for_development_training":
        raise ValueError("Public photos must be visually reviewed before training export.")
    if json.loads((pool / "classes.json").read_text(encoding="utf-8")) != NAMES:
        raise ValueError("Public pool class order differs from webcam dataset.")
    metadata = (pool / "source-metadata.jsonl").read_bytes()
    if hashlib.sha256(metadata).hexdigest() != audit["metadata_sha256"]:
        raise ValueError("Public source metadata hash mismatch.")
    items = {item["image"]: item for item in audit["images"]}
    with (pool / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(items) or {row["image"] for row in rows} != items.keys():
        raise ValueError("Public pool manifest differs from source audit.")
    for row in rows:
        rel = Path(row["image"])
        item = items[row["image"]]
        expected_source = item.get("source", audit["source"] + row["image"])
        expected_license = item.get("license", audit.get("license"))
        if (row["split"] != "train" or rel.parts[:2] != ("images", "train") or len(rel.parts) != 3
                or rel.suffix.lower() != ".jpg"
                or row["group"] != audit["group"] or row["session_id"] != audit["group"]
                or json.loads(row["specimen_ids"]) != [audit["group"]]
                or row["license"] != expected_license or row["source"] != expected_source):
            raise ValueError("Public source pool must stay in its audited training group.")
        source = (pool / rel).resolve()
        label_path = (pool / "labels" / "train" / rel.with_suffix(".txt").name).resolve()
        if not source.is_relative_to(pool) or not label_path.is_relative_to(pool):
            raise ValueError("Public pool path escapes its root.")
        image_data, label_data = source.read_bytes(), label_path.read_bytes()
        if (hashlib.sha256(image_data).hexdigest() != item["sha256"]
                or hashlib.sha256(label_data).hexdigest() != item["label_sha256"]):
            raise ValueError("Public pool asset hash mismatch.")
        name = item["sha256"] + rel.suffix
        relative = Path("images", "train", name)
        with (output / relative).open("xb") as handle:
            handle.write(image_data)
        with (output / "labels/train" / Path(name).with_suffix(".txt")).open("xb") as handle:
            handle.write(label_data)
        writer.writerow([relative.as_posix(), "train", row["group"], row["source"], row["license"],
                         row["session_id"], row["specimen_ids"], "", ""])


def prepare(manifest, destination, training_pools=()):
    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    audit = intake_audit(spec, manifest.resolve().parent)
    if not audit["ready_for_export"]:
        raise ValueError(" ".join(audit["blockers"]))
    reserved = set(json.loads(RESERVED.read_text(encoding="utf-8")).values())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp, "dataset")
        for split in SPLITS:
            for folder in ("labels", "images"):
                (output / folder / split).mkdir(parents=True)
        (output / "classes.json").write_text(json.dumps(NAMES), encoding="utf-8")
        with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            seen = set()
            for clip in spec["clips"]:
                export_clip(clip, manifest.resolve().parent, output, writer, seen, reserved)
            for pool in training_pools:
                append_training_pool(pool, output, writer)
        _, _, audit = read_dataset(output.resolve())
        output.rename(destination)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--audit-only", action="store_true", help="Report readiness without exporting images.")
    parser.add_argument("--training-pool", type=Path, action="append", default=[],
                        help="Add an audited public source to train only. Repeat for additional pools.")
    args = parser.parse_args()
    if args.audit_only:
        spec = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        report = intake_audit(spec, args.manifest.resolve().parent)
        print(json.dumps(report, indent=2))
        raise SystemExit(not report["ready_for_export"])
    if args.destination is None:
        parser.error("Specify destination or --audit-only.")
    print(json.dumps(prepare(args.manifest, args.destination, args.training_pool), indent=2))
