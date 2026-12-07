"""Export a reviewed public photo subset without altering the source pool."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review(source, decisions, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    audit_path = source / "source-audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    decisions = json.loads(decisions.read_text(encoding="utf-8"))
    if (audit.get("kind") != "published_real_photo_train_pool"
            or audit.get("review_status") != "preliminary_needs_visual_review"
            or audit.get("project_split") != "train"
            or decisions.get("source_audit_sha256") != digest(audit_path)):
        raise ValueError("Review must identify the exact preliminary train-only pool.")
    items = {item["image"]: item for item in audit["images"]}
    accepted, excluded = decisions["accepted"], decisions["excluded"]
    if (not accepted or len(set(accepted)) != len(accepted) or set(accepted) & excluded.keys()
            or set(accepted) | excluded.keys() != items.keys()
            or any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values())):
        raise ValueError("Every source image needs one review decision.")
    if digest(source / "source-metadata.jsonl") != audit["metadata_sha256"]:
        raise ValueError("Source metadata hash mismatch.")
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if len(rows) != len(items) or {row["image"] for row in rows} != items.keys():
        raise ValueError("Manifest differs from source audit.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary) / "pool"
        (root / "images/train").mkdir(parents=True)
        (root / "labels/train").mkdir(parents=True)
        for row in rows:
            rel = Path(row["image"])
            item = items[row["image"]]
            if (rel.parts[:2] != ("images", "train") or len(rel.parts) != 3
                    or rel.suffix != ".jpg" or row["split"] != "train"):
                raise ValueError("Only reviewed train images are allowed.")
            label = Path("labels/train") / rel.with_suffix(".txt").name
            for path, expected in ((rel, item["sha256"]), (label, item["label_sha256"])):
                candidate = (source / path).resolve()
                if not candidate.is_relative_to(source) or digest(candidate) != expected:
                    raise ValueError("Source asset hash mismatch.")
                if row["image"] in accepted:
                    shutil.copyfile(candidate, root / path)
        for name in ("classes.json", "source-metadata.jsonl"):
            shutil.copyfile(source / name, root / name)
        with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for row in rows if row["image"] in accepted)
        audit["images"] = [item for item in audit["images"] if item["image"] in accepted]
        audit["review_status"] = "approved_for_development_training"
        audit["review_decisions"] = decisions
        (root / "source-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        root.rename(destination)
    return {"accepted": len(accepted), "excluded": len(excluded),
            "instances": sum(item["instances"] for item in audit["images"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.source, args.decisions, args.destination), indent=2))
