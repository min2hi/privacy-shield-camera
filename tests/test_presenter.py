"""Pure presentation logic for the desktop studio (no Qt needed)."""

import pytest
from privacy_shield.desktop import presenter


@pytest.mark.parametrize(
    ("preset", "mode", "expected"),
    [(2, 0, "solid_mask"), (2, 3, "solid_mask"), (1, 0, None), (1, 1, "solid_mask"), (0, 2, "gaussian_blur"), (1, 3, "mosaic")],
)
def test_mask_override(preset, mode, expected):
    assert presenter.mask_override(preset, mode) == expected


def test_preset_changes_maps_config_keys():
    presets = {"high": {"mask_mode": "solid_mask", "expand_bbox_ratio": 0.25, "hold_frames": 8, "other": 1}}
    assert presenter.preset_changes(presets, 2) == {
        "default_mask_mode": "solid_mask", "expand_ratio": 0.25, "hold_frames": 8,
    }
    assert presenter.preset_changes(presets, 0) == {}
    assert presenter.preset_changes(presets, 7) == {}


@pytest.mark.parametrize(("value", "suffix"), [(70, "bỏ sót"), (5, "che nhầm"), (25, None)])
def test_confidence_hint(value, suffix):
    text = presenter.confidence_hint(value)
    assert text.startswith(f"{value / 100:.2f}")
    assert (suffix in text) if suffix else ("·" not in text)


def test_owner_policies_fall_back_until_template_exists():
    assert presenter.effective_face_policy((False, True), has_registered_face=False) == (True, True)
    assert presenter.effective_face_policy((False, True), has_registered_face=True) == (False, True)
    assert presenter.effective_face_policy((False, False), has_registered_face=False) == (False, False)
    assert presenter.effective_face_policy(None, has_registered_face=True) == (True, True)


def test_detection_summary_lists_active_masks_only_when_protected():
    metrics = {
        "state": "protected", "detected_count": 2, "fixed_zone_count": 1, "fps": 29.94, "latency_ms": 12.04,
        "detections": [{"class_name": "face"}, {"class_name": "qr_code"}],
    }
    pill, text = presenter.detection_summary(metrics)
    assert pill == "2 vùng phát hiện  ·  1 vùng cố định"
    assert text.startswith("29.9 FPS xử lý\n12.0 ms")
    assert text.endswith("Đang che: Khuôn mặt, Mã QR, Vùng che cố định")
    pill, text = presenter.detection_summary({**metrics, "state": "degraded"})
    assert pill == "" and "Đang che" not in text


def test_zone_from_percent_rejects_inverted_rectangles():
    assert presenter.zone_from_percent((10, 20, 60, 80)) == pytest.approx((0.1, 0.2, 0.6, 0.8))
    assert presenter.zone_from_percent((60, 20, 60, 80)) is None
    assert presenter.zone_from_percent((10, 90, 60, 80)) is None
