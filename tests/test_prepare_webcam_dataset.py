import csv
import hashlib
import json

import cv2
import numpy as np
import pytest

from scripts import import_public_card_training as public_cards
from scripts import prepare_webcam_dataset as webcam
from scripts import review_public_photo_pool as photo_review


@pytest.fixture
def recording_manifest(tmp_path):
    clips = []
    for number, split in enumerate(webcam.SPLITS):
        path = tmp_path / f"{split}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        assert writer.isOpened()
        for frame in range(3):
            writer.write(np.full((48, 64, 3), 20 * (3 * number + frame), dtype=np.uint8))
        writer.release()
        objects = [{"class": name, "track_id": str(i), "specimen_id": f"{split}-{i}",
                    "box": [0.1, 0.2, 0.7, 0.8]} for i, name in enumerate(webcam.NAMES)]
        clips.append({"split": split, "session_id": split, "source": "unit test", "permission": "test",
                      "file": path.name, "video_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "frames": [objects, None, []]})
    return {"schema": 1, "kind": "webcam", "clips": clips}


@pytest.mark.parametrize("problem", [None, "reserved", "specimen", "missing_frame", "wrong_video"])
def test_webcam_export(tmp_path, recording_manifest, problem, monkeypatch):
    spec = recording_manifest
    first, _, last = spec["clips"]
    if problem == "reserved":
        reserved = tmp_path / "reserved.json"
        reserved.write_text(json.dumps({"pilot": last["video_sha256"]}))
        monkeypatch.setattr(webcam, "RESERVED", reserved)
    if problem == "specimen":
        last["frames"][0][0]["specimen_id"] = first["frames"][0][0]["specimen_id"]
    if problem == "missing_frame":
        last["frames"].pop()
    if problem == "wrong_video":
        last["video_sha256"] = "0" * 64
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(spec))
    out = tmp_path / "prepared"
    if problem:
        message = {"reserved": "Reserved regression", "specimen": "multiple splits",
                   "missing_frame": "ends before", "wrong_video": "different video"}[problem]
        with pytest.raises(ValueError, match=message):
            webcam.prepare(manifest, out)
        assert not out.exists()
        return
    audit = webcam.prepare(manifest, out)
    assert audit["split_images"] == dict.fromkeys(webcam.SPLITS, 2)
    assert audit["class_instances"]["test"] == dict.fromkeys(webcam.NAMES, 1)
    for split in webcam.SPLITS:
        files = sorted((out / "labels" / split).glob("*.txt"))
        assert files[0].read_text().splitlines()[0] == "0 0.400000000 0.500000000 0.600000000 0.600000000"
        assert files[1].read_text() == ""
        assert not list((out / "images" / split).glob("*-1.png"))
    with pytest.raises(FileExistsError):
        webcam.prepare(manifest, out)


def test_preliminary_single_session_is_not_exportable(tmp_path, recording_manifest):
    spec = recording_manifest
    spec["clips"] = spec["clips"][:1]
    spec["review_status"] = "preliminary_sampled_annotations_pending_full_resolution_review"
    audit = webcam.intake_audit(spec, tmp_path)
    assert not audit["ready_for_export"]
    assert audit["sessions"] == {"train": 1, "val": 0, "test": 0}
    assert len(audit["blockers"]) == 3
    assert audit["clips"][0]["unreviewed"] == 1
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(spec))
    dest = tmp_path / "prepared"
    with pytest.raises(ValueError, match="full-resolution label"):
        webcam.prepare(manifest, dest)
    assert not dest.exists()


def test_public_pool_stays_in_train_and_checks_label_hash(tmp_path, recording_manifest, monkeypatch):
    rows = [{"file_name": f"card-{side}.jpg",
             "objects": {"category": [side], "bbox": [[100, 100, 400, 250]]}} for side in (0, 1)]
    data = {"train.jsonl": "\n".join(json.dumps(row) for row in rows).encode()}
    for side in (0, 1):
        ok, image = cv2.imencode(".jpg", np.full((800, 800, 3), 100 + side * 30, np.uint8))
        assert ok
        data[f"card-{side}.jpg"] = image.tobytes()
    monkeypatch.setattr(public_cards, "fetch", lambda url: data[url.rsplit("/", 1)[-1]])
    pool = tmp_path / "pool"
    assert public_cards.import_pool(pool, 1)["images"] == 2
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(recording_manifest))
    result = webcam.prepare(manifest, tmp_path / "dataset", [pool])
    assert result["split_images"] == {"train": 4, "val": 2, "test": 2}
    assert result["class_instances"]["train"]["credit_card"] == 3
    next((pool / "labels/train").glob("*.txt")).write_text("0 0.5 0.5 0.3 0.2\n")
    with pytest.raises(ValueError, match="asset hash mismatch"):
        webcam.prepare(manifest, tmp_path / "rejected", [pool])


def test_real_photo_pool_requires_complete_review(tmp_path, recording_manifest):
    pool = tmp_path / "source"
    (pool / "images/train").mkdir(parents=True)
    (pool / "labels/train").mkdir(parents=True)
    (pool / "classes.json").write_text(json.dumps(webcam.NAMES))
    (pool / "source-metadata.jsonl").write_text("{}\n")
    items = []
    for index in range(2):
        image = f"images/train/phone-{index}.jpg"
        label = pool / f"labels/train/phone-{index}.txt"
        assert cv2.imwrite(str(pool / image), np.full((64, 64, 3), 80 + index * 10, np.uint8))
        label.write_text("2 0.5 0.5 0.4 0.4\n")
        items.append({"image": image, "sha256": photo_review.digest(pool / image),
                      "label_sha256": photo_review.digest(label), "source": "public photo",
                      "license": "test license", "instances": 1})
    audit_path = pool / "source-audit.json"
    audit_path.write_text(json.dumps({"kind": "published_real_photo_train_pool",
                                     "project_split": "train", "group": "phone-source",
                                     "source": "public source", "classes": webcam.NAMES,
                                     "review_status": "preliminary_needs_visual_review",
                                     "metadata_sha256": photo_review.digest(pool / "source-metadata.jsonl"),
                                     "images": items}))
    with (pool / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "split", "group", "source", "license", "session_id", "specimen_ids"])
        for item in items:
            writer.writerow([item["image"], "train", "phone-source", item["source"], item["license"],
                             "phone-source", json.dumps(["phone-source"])])
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(recording_manifest))
    with pytest.raises(ValueError, match="visually reviewed"):
        webcam.prepare(manifest, tmp_path / "unreviewed", [pool])
    decision_path = tmp_path / "review.json"
    decisions = {"source_audit_sha256": photo_review.digest(audit_path),
                 "accepted": [items[0]["image"]], "excluded": {}}
    decision_path.write_text(json.dumps(decisions))
    approved = tmp_path / "reviewed"
    with pytest.raises(ValueError, match="Every source image"):
        photo_review.review(pool, decision_path, approved)
    decisions["excluded"][items[1]["image"]] = "wrong device"
    decision_path.write_text(json.dumps(decisions))
    assert photo_review.review(pool, decision_path, approved) == {"accepted": 1, "excluded": 1, "instances": 1}
    assert webcam.prepare(manifest, tmp_path / "prepared", [approved])["split_images"] == {"train": 3, "val": 2, "test": 2}
