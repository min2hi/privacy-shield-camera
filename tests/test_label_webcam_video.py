from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.label_webcam_video import annotation, open_clip, save_manifest


def test_resume_partial_review_without_treating_unreviewed_as_negative(tmp_path):
    video = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    assert writer.isOpened()
    for i in range(3):
        writer.write(np.full((48, 64, 3), 50 * i, dtype=np.uint8))
    writer.release()
    args = SimpleNamespace(manifest=tmp_path / "manifest.json", video=video, split="test",
                           session="session-a", source="test", permission="test",
                           condition="front", class_name="id_card", specimen="sample-a")
    manifest, data, clip = open_clip(args)
    assert clip["frames"] == [None, None, None]
    clip["frames"][0] = annotation((10, 10, 20, 30), (100, 100), args.class_name, args.specimen)
    clip["frames"][1] = []
    save_manifest(manifest, data)
    _, _, reopened = open_clip(args)
    assert reopened["frames"] == clip["frames"]
    assert reopened["frames"][0][0]["box"] == [0.1, 0.1, 0.3, 0.4]
    assert len(reopened["frames"][0][0]["sensitive_polygon"]) == 4
    args.split = "train"
    with pytest.raises(ValueError, match="metadata changed"):
        open_clip(args)
