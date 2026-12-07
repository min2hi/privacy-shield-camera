import csv
import json

import pytest

from scripts.train_privacy_detector import read_dataset


@pytest.mark.parametrize("repeat", [None, "session_id", "specimen_ids"])
def test_independent_webcam_sessions_and_specimens(tmp_path, repeat):
    (tmp_path / "classes.json").write_text('["credit_card"]')
    rows = []
    for index, split in enumerate(("train", "val", "test")):
        image = tmp_path / "images" / split / "card.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(bytes([index]))
        label = tmp_path / "labels" / split / "card.txt"
        label.parent.mkdir(parents=True)
        label.write_text("0 .5 .5 .3 .2\n")
        rows.append({
            "image": image.relative_to(tmp_path).as_posix(), "split": split, "group": split,
            "source": "fixture", "license": "fixture", "session_id": f"session-{index}",
            "specimen_ids": json.dumps([f"card-{index}"]),
        })
    if repeat:
        rows[-1][repeat] = rows[0][repeat]
    with (tmp_path / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if repeat:
        with pytest.raises(ValueError, match="cross-split|multiple splits"):
            read_dataset(tmp_path)
    else:
        assert read_dataset(tmp_path)[2]["webcam_metadata_checked"]
