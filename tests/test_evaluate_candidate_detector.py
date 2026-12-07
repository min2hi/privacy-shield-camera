import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import evaluate_candidate_detector as evaluation


def test_candidate_evaluation_checks_dataset_snapshot_and_reports_class_metrics(tmp_path, monkeypatch):
    names = ["id_card", "credit_card"]
    paths = {split: [tmp_path / "images" / split / "sample.png"] for split in ("train", "val", "test")}
    monkeypatch.setattr(evaluation, "read_dataset", lambda _: (names, paths, {"dataset_sha256": "snapshot"}))
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"test")
    manifest = tmp_path / "candidate.manifest.json"
    metadata = {"model_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "dataset_sha256": "other"}
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different dataset"):
        evaluation.evaluate(tmp_path, checkpoint, manifest, "val", 320, "cpu")

    metadata["dataset_sha256"] = "snapshot"
    manifest.write_text(json.dumps(metadata))

    def validate(**kwargs):
        assert kwargs["split"] == "test"
        return SimpleNamespace(ap_class_index=[1], class_result=lambda i: [0.8, 0.9, 0.7, 0.6],
                               mean_results=lambda: [0.8, 0.9, 0.7, 0.6])

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(
        YOLO=lambda _: SimpleNamespace(names=dict(enumerate(names)), val=validate),
    ))
    report = evaluation.evaluate(tmp_path, checkpoint, manifest, "test", 320, "cpu")
    assert report["by_class"]["id_card"] is None
    assert report["by_class"]["credit_card"]["recall"] == 0.9
    assert report["split"] == "test"
