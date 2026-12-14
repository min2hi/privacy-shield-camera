import cv2
import numpy as np
from privacy_shield.privacy.temporal_smoothing import TemporalSmoothing, calculate_iou


def detection(bbox=(10, 10, 20, 20), class_name="document", mask_mode="mosaic"):
    return {
        "class_name": class_name,
        "bbox": bbox,
        "confidence": 0.9,
        "mask_mode": mask_mode,
    }


def test_iou_known_overlap():
    assert calculate_iou((0, 0, 10, 10), (5, 0, 15, 10)) == 1 / 3


def test_detection_is_held_then_expires():
    smoothing = TemporalSmoothing(hold_frames=2)
    assert len(smoothing.update([detection()])) == 1
    assert len(smoothing.update([])) == 1
    assert smoothing.update([]) == []


def test_different_classes_do_not_merge():
    smoothing = TemporalSmoothing(hold_frames=3)
    smoothing.update([detection(class_name="document")])
    output = smoothing.update([detection(class_name="receipt")])
    assert {item["class_name"] for item in output} == {"document", "receipt"}


def test_reset_drops_all_tracks():
    smoothing = TemporalSmoothing(hold_frames=3)
    smoothing.update([detection()])
    smoothing.reset()
    assert smoothing.update([]) == []


def test_motion_tracking_covers_previous_and_moved_region_during_detector_miss():
    frame = np.zeros((150, 200, 3), np.uint8)
    frame[45:95, 40:120] = np.random.default_rng(7).integers(10, 255, (50, 80, 3), dtype=np.uint8)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 20], [0, 1, 8]]), (200, 150))
    smoothing = TemporalSmoothing(hold_frames=3, motion_tracking=True)
    smoothing.update([detection((40, 45, 120, 95), "credit_card")], frame=frame)
    region = smoothing.update([], frame=shifted)[0]["bbox"]
    assert region[0] <= 40 and region[1] <= 45
    assert region[2] >= 139 and region[3] >= 102
    observed = (60, 53, 140, 103)
    assert smoothing.update([detection(observed, "credit_card")], frame=shifted)[0]["bbox"] == observed


def test_motion_without_features_preserves_last_observed_mask_and_expires():
    frame = np.zeros((150, 200, 3), np.uint8)
    smoothing = TemporalSmoothing(hold_frames=2, motion_tracking=True)
    region = (40, 45, 120, 95)
    smoothing.update([detection(region, "credit_card")], frame=frame)
    assert smoothing.update([], frame=frame)[0]["bbox"] == region
    assert smoothing.update([], frame=frame) == []
    smoothing.reset()
    assert smoothing.update([], frame=frame) == []


def test_stationary_micro_jitter_is_damped_while_covering_current_observation():
    smoothing = TemporalSmoothing(hold_frames=4)
    jitter_sequence = [
        (100, 100, 280, 300),
        (104, 97, 284, 297),
        (99, 102, 279, 302),
        (103, 98, 283, 298),
    ]
    emitted = []
    for obs in jitter_sequence:
        box = smoothing.update([detection(obs, "face", "solid_mask")])[0]["bbox"]
        assert box[0] <= obs[0] and box[1] <= obs[1] and box[2] >= obs[2] and box[3] >= obs[3]
        emitted.append(box)

    # Raw left edge swung 100 -> 104 -> 99 -> 103 (total travel = 4 + 5 + 4 = 13 px);
    # stabilized left edge must damp inward oscillation sharply (< 6 px total travel).
    left_travel = sum(abs(emitted[i][0] - emitted[i - 1][0]) for i in range(1, len(emitted)))
    assert left_travel < 6, f"Expected stationary mask edge jitter to be damped, got {emitted}"

