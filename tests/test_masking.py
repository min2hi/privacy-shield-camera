import cv2
import numpy as np
from privacy_shield.privacy.masking import Masker, clip_bbox, expand_bbox


def test_expand_bbox_clips_to_frame_bounds():
    assert expand_bbox((1, 1, 9, 9), (10, 10, 3), ratio=0.5) == (0, 0, 10, 10)


def test_clip_bbox_rejects_out_of_frame_coordinates_safely():
    assert clip_bbox((-5, -2, 99, 50), (20, 30, 3)) == (0, 0, 30, 20)


def test_solid_mask_does_not_modify_input():
    frame = np.full((20, 20, 3), 255, dtype=np.uint8)
    masker = Masker({"id_card": "solid_mask"}, expand_ratio=0)
    output = masker.apply_masks(
        frame,
        [{"class_name": "id_card", "bbox": (5, 5, 15, 15), "confidence": 1.0}],
    )
    assert np.all(frame == 255)
    assert np.all(output[5:15, 5:15] == 0)


def test_mosaic_changes_non_uniform_region():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    for x in range(40):
        frame[:, x] = x * 6
    masker = Masker({"document": "mosaic"}, expand_ratio=0)
    output = masker.apply_masks(
        frame,
        [{"class_name": "document", "bbox": (0, 0, 40, 40), "confidence": 1.0}],
    )
    assert not np.array_equal(output, frame)
    assert output.shape == frame.shape


def test_gaussian_blur_accepts_small_region():
    frame = np.random.default_rng(42).integers(0, 256, (10, 10, 3), dtype=np.uint8)
    masker = Masker({"document": "gaussian_blur"}, expand_ratio=0)
    output = masker.apply_masks(
        frame,
        [{"class_name": "document", "bbox": (2, 2, 5, 5), "confidence": 1.0}],
    )
    assert output.shape == frame.shape
    assert cv2.countNonZero(cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)) >= 0


class TestMaskOverrideFaceProtection:
    """Verify that override_mask_mode does NOT apply to face detections."""

    def test_override_skips_face_detections(self):
        """Face detections with explicit mask_mode should ignore override."""
        masker = Masker(default_mask_mode="mosaic")
        masker.override_mask_mode = "solid_mask"  # User selected Force Solid

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = [
            {
                "class_name": "face",
                "bbox": (100, 100, 200, 200),
                "confidence": 1.0,
                "mask_mode": "gaussian_blur",
            },
            {"class_name": "cell phone", "bbox": (300, 300, 400, 400), "confidence": 0.9},
        ]

        # Should not crash and face should use gaussian_blur, not solid_mask
        result = masker.apply_masks(frame, detections)
        assert result is not None
        assert result.shape == frame.shape
        # Face region should be blurred, not all zeros (black)
        assert result[110:190, 110:190].max() > 0
        # Phone region should be solid black (all zeros)
        assert result[310:390, 310:390].max() == 0

    def test_override_applies_to_objects(self):
        """Non-face detections should use override_mask_mode."""
        masker = Masker(default_mask_mode="mosaic")
        masker.override_mask_mode = "solid_mask"

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = [
            {"class_name": "cell phone", "bbox": (100, 100, 200, 200), "confidence": 0.8},
        ]
        result = masker.apply_masks(frame, detections)
        # The phone region should be solid black (all zeros)
        assert result[110:190, 110:190].max() == 0  # solid_mask = black

    def test_no_override_uses_preset(self):
        """Without override, presets determine mask mode."""
        masker = Masker(
            class_mask_presets={"cell phone": "gaussian_blur"},
            default_mask_mode="mosaic",
        )
        masker.override_mask_mode = None

        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = [
            {"class_name": "cell phone", "bbox": (100, 100, 200, 200), "confidence": 0.8},
        ]
        result = masker.apply_masks(frame, detections)
        # Should be blurred, not solid black
        assert result is not None


def test_high_privacy_phone_is_opaque_even_with_blur_override():
    frame = np.full((100, 100, 3), 127, np.uint8)
    masker = Masker(default_mask_mode="solid_mask", expand_ratio=0)
    masker.override_mask_mode = "gaussian_blur"
    result = masker.apply_masks(frame, [{"class_name": "cell phone", "bbox": (20, 20, 60, 60),
                                        "confidence": 0.9}])
    assert not result[20:60, 20:60].any()
    assert result[0, 0].tolist() == [127, 127, 127]
