"""Measurement regressions that could otherwise produce false passing reports."""

import json
import sys
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from privacy_shield.privacy.masking import Masker

from scripts import evaluate_privacy_video
from scripts.benchmark_session import (
    COVER,
    MemoryOutput,
    Profile,
    mark,
    read_marker,
    receive_directshow,
    summarize,
    unexpected_after_cover,
)
from scripts.evaluate_privacy_video import CASES, PROPS, make_prop, opaque_regions, synthetic_frame


def test_receiver_records_a_fresh_timestamp_when_already_covered():
    events = SimpleQueue()
    receiver = MemoryOutput(events)
    frame = mark(np.zeros((100, 160, 3), dtype=np.uint8), COVER)

    receiver.send_bgr(frame)
    receiver.send_bgr(frame)

    first, second = events.get_nowait(), events.get_nowait()
    assert first[0] == second[0] == COVER
    assert first[1] <= second[1]


def test_cover_rejects_replayed_and_undecodable_frames_before_fresh_video():
    events = [(1, 1.0), (0, 2.0), (1, 2.1), (-1, 2.2), (0, 2.3), (1, 3.1), (2, 3.3)]
    timestamps = {1: 0.9, 2: 3.2}
    assert unexpected_after_cover(events, timestamps, 2.0, 3.0, 3.3) == 3
    assert unexpected_after_cover([events[1], events[-1]], timestamps, 2.0, 3.0, 3.3) == 0


def test_sensitive_field_detects_exposed_digit_even_with_high_total_coverage():
    mask = np.ones((100, 100), dtype=bool)
    field = [(0.5, 0.4), (0.7, 0.5), (0.6, 0.7), (0.4, 0.6)]
    mask[40, 40] = False  # Inside the bounding box but outside the rotated field.
    assert evaluate_privacy_video.field_is_covered(mask, field)
    mask[55, 55] = False
    assert mask.mean() > 0.98
    assert not evaluate_privacy_video.field_is_covered(mask, field)


def test_card_presentations_track_one_frame_gap_and_separate_reentry():
    events, latest = [], {}
    for i, covered in [(0, True), (1, False), (2, True), (4, None)]:
        evaluate_privacy_video.record_card_frame(events, latest, "scene", "A", "id_card", i, covered)
    assert len(events) == 2
    assert events[0]["incomplete_frames"] == [1]
    assert events[0]["last_frame"] == 2
    assert events[1]["first_frame"] == 4
    assert events[1]["unscored_frames"] == 1


def test_gap_evidence_keeps_partial_and_wrong_class_matches():
    detections = [("receipt", (4, 4, 6, 6)), ("id_card", (0, 0, 10, 10)), ("credit_card", (10, 0, 20, 10))]
    matches = evaluate_privacy_video.overlapping_boxes((0, 0, 10, 10), detections)
    assert [(m["class"], m["iou"]) for m in matches] == [("id_card", 1.0), ("receipt", 0.04)]


def test_receiver_reads_resized_marker_and_does_not_treat_black_as_covered():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert read_marker(frame) is None
    assert read_marker(mark(frame, 0)) == 0
    assert read_marker(cv2.resize(mark(frame, 127_000), (640, 360))) == 127_000


def test_benchmark_marks_the_final_canvas_when_source_is_portrait():
    profile = Profile(None, (1280, 720))
    profile.captured_at = 2.0
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)

    tagged, _ = profile.tag_live((frame, {"state": "protected"}))

    assert tagged.shape == (720, 1280, 3)
    assert read_marker(tagged) == 1
    assert profile.source_timestamps[1] == 2.0


def test_throughput_counts_only_distinct_marked_live_frames_inside_window():
    result = summarize(
        [(0, 1.0), (1, 2.0), (1, 2.2), (2, 3.0), (3, 15.0), (4, 30.0)],
        {1: 1.5, 2: 2.5, 3: 14.5, 4: 29.5},
        0.0, 20.0,
    )
    assert result["unique_frames_received"] == 3
    assert result["unique_fps"] == 0.15
    assert result["worst_10s_fps"] == 0.0
    assert result["source_to_receiver_ms"]["p95"] == 500.0


def test_throughput_detects_a_gap_across_aligned_window_boundaries():
    arrivals = [(1, 1.0), (2, 19.0)]
    result = summarize(arrivals, dict(arrivals), 0.0, 20.0)
    assert result["worst_10s_fps"] == 0
    assert summarize(arrivals, dict(arrivals), 0.0, 9.0)["worst_10s_fps"] is None


def test_throughput_keeps_arrivals_at_the_edges_of_adjacent_windows():
    arrivals = [(1, 0.0), (2, 10.0)]
    assert summarize(arrivals, dict(arrivals), 0.0, 20.0)["worst_10s_fps"] == 0.1


def test_directshow_rejects_a_driver_that_delivers_a_different_resolution(monkeypatch):
    from queue import SimpleQueue
    from threading import Event

    negotiated = []
    released = []
    camera = SimpleNamespace(
        isOpened=lambda: True,
        set=lambda prop, value: negotiated.append((prop, value)),
        read=lambda: (True, mark(np.zeros((480, 640, 3), dtype=np.uint8), 1)),
        release=lambda: released.append(True),
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: camera)
    events = SimpleQueue()
    receive_directshow(1, (1280, 720), 30, Event(), events)
    assert negotiated == [(cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)]
    assert events.get_nowait() == ("resolution", (640, 480))
    assert events.get_nowait()[0] == "error"
    assert events.empty() and released == [True]


def test_generated_clip_regions_are_in_bounds_and_negatives_have_no_labels():
    props = [make_prop(name, 1) for name in PROPS]
    for case in CASES:
        _, labels = synthetic_frame(case, 1, 15, props)
        if case == "negative":
            assert not labels
            continue
        expected = [*PROPS, "qr_code"] if case == "mixed_qr" else list(PROPS)
        assert [label["class"] for label in labels] == expected
        assert len({label["track_id"] for label in labels}) == len(expected)
        for label in labels:
            x1, y1, x2, y2 = label["box"]
            assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


def test_dark_source_pixels_do_not_count_as_applied_opaque_masks():
    masker = Masker(expand_ratio=0)
    frame = np.zeros((48, 48, 3), dtype=np.uint8)
    qr = {"class_name": "qr_code", "bbox": (4, 4, 13, 13)}
    mosaic = {"class_name": "cell phone", "bbox": (22, 22, 42, 42)}
    assert not opaque_regions(masker, frame, []).any()
    mask = opaque_regions(masker, frame, [qr, mosaic])
    assert mask.sum() == 100 and mask[4:14, 4:14].all()
    frame[8, 8] = 255
    assert not opaque_regions(masker, frame, [qr])[8, 8]


def test_quality_gate_rejects_missing_evidence_and_readable_output():
    policy = evaluate_privacy_video.load_quality_policy(Path("packaging/privacy-release-gate.json"))
    report = {
        "pipeline_errors": 0,
        "results_by_class": {"qr_code": {"instances": 256, "below_coverage_threshold": 0}},
        "qr_initially_readable": 119,
        "qr_still_readable": 1,
        "negative_frames": 31,
        "negative_frames_with_mask": 1,
        "unlabelled_mask_percentage_p95": 99.0,
        "unlabelled_mask_percentage_max": 99.0,
    }
    outcome = evaluate_privacy_video.quality_gate(report, policy)
    assert outcome["status"] == "failed"
    assert {check["metric"] for check in outcome["checks"] if not check["passed"]} == {
        "credit_card.instances", "qr_initially_readable", "qr_still_readable", "negative_frames",
        "negative_frames_with_mask", "unlabelled_mask_percentage_p95", "unlabelled_mask_percentage_max",
        "id_card.instances", "receipt.instances", "document.instances",
        "id_card.field_instances", "credit_card.field_instances", "receipt.field_instances", "document.field_instances",
    }


@pytest.mark.parametrize(("defects", "maximum_spill", "field_defects", "expected_exit"), [
    (0, 0, 0, 0), (1, 0, 0, 1), (0, 16, 0, 1), (0, 0, 1, 1),
])
def test_cli_writes_quality_evidence_and_returns_gate_status(
    monkeypatch, tmp_path, defects, maximum_spill, field_defects, expected_exit,
):
    def assess_fixture(_manifest, config, threshold):
        assert threshold == 0.98
        assert config.get("model.qr_backend") == "zxing"
        return {
            "pipeline_errors": 0,
            "results_by_class": {
                "credit_card": {"instances": 224, "below_coverage_threshold": defects},
                "qr_code": {"instances": 256, "below_coverage_threshold": 0},
                **{name: {"instances": 224, "below_coverage_threshold": 0}
                   for name in ("id_card", "receipt", "document")},
            },
            "sensitive_fields_by_class": {
                name: {"instances": 224, "incompletely_covered": field_defects if name == "id_card" else 0}
                for name in ("id_card", "credit_card", "receipt", "document")
            },
            "qr_initially_readable": 120,
            "qr_still_readable": 0,
            "negative_frames": 32,
            "negative_frames_with_mask": 0,
            "unlabelled_mask_percentage_p95": 0.0,
            "unlabelled_mask_percentage_max": maximum_spill,
        }

    monkeypatch.setattr(evaluate_privacy_video, "assess", assess_fixture)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_privacy_video.py", "--manifest", "fixture.json", "--output", str(output),
        "--quality-gate", "packaging/privacy-release-gate.json",
    ])
    assert evaluate_privacy_video.main() == expected_exit
    evidence = json.loads(output.read_text(encoding="utf-8"))
    assert evidence["quality_gate"]["status"] == ("failed" if expected_exit else "passed")


