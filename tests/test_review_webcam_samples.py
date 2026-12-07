import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import review_webcam_samples as review


@pytest.mark.parametrize("continuous,processed", [(False, 2), (True, 3)])
def test_unreviewed_frames_never_count_as_covered(tmp_path, monkeypatch, continuous, processed):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for value in (0, 40, 80):
        writer.write(np.full((48, 64, 3), value, np.uint8))
    writer.release()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "kind": "sampled_webcam_review", "preview_size": [64, 48], "session": "test",
        "clips": [{"file": path.name, "video_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "class": "id_card", "samples": [[0, None], [2, [10, 10, 20, 20]]]}],
    }))

    class Config:
        def set(self, key, value):
            pass

        def get(self, key):
            return {"id_card": "solid_mask"} if key == "model.class_mask_presets" else {}

    detector = SimpleNamespace(supported_class_names={"id_card"}, detect=lambda *a, **k: [])
    pipeline = SimpleNamespace(detector=detector, masker=None, reset_tracking=lambda: None,
                               process_frame=lambda frame, selected: (
                                   frame, {"state": "protected", "detections": []}))
    monkeypatch.setattr(review, "ConfigLoader", lambda _: Config())
    monkeypatch.setattr(review, "build_pipeline", lambda _: pipeline)
    monkeypatch.setattr(review, "opaque_regions", lambda _, output, __: output[:, :, 0] > 0)
    result = review.measure(manifest, tmp_path, ["high_all"], continuous)["reports"][0]
    assert result["processed_frames"] == processed
    assert result["reviewed_frames"] == 2
    assert result["unreviewed_frames"] == 1
    assert result["fully_covered"] == 1
    assert result["positive_samples"] == 1
    assert result["negative_samples_with_mask"] == 0
