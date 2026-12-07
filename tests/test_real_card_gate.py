import pytest

from scripts.check_real_card_gate import check


@pytest.mark.parametrize("kind,gaps,unscored,expected", [
    ("webcam", [], 0, True),
    ("webcam", [3], 0, False),
    ("webcam", [], 1, False),
    ("synthetic", [], 0, False),
])
def test_gate_requires_complete_presentations(kind, gaps, unscored, expected):
    report = {"dataset_kind": kind, "dataset_split": "test", "pipeline_errors": 0, "card_presentations": [
        {"class": name, "incomplete_frames": gaps, "unscored_frames": unscored}
        for name in ("id_card", "credit_card")
    ]}
    assert check(report, 1)["passed"] is expected
    assert not check(report, 2)["passed"]
    assert not check(dict(report, dataset_split="val"), 1)["passed"]
