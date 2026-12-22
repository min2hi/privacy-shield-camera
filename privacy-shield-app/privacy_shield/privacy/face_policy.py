"""Pick opaque face masks using only evidence from the current frame."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from privacy_shield.contracts import BBox, Detection
from privacy_shield.logging_config import get_logger

logger = get_logger(__name__)


def face_masks_with_owners(
    recognizer,
    frame: np.ndarray,
    mask_owner: bool,
    mask_strangers: bool,
    *,
    faces: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[Detection], list[BBox], list[BBox]]:
    """Return ``(masks, observed_boxes, verified_unmasked_owner_boxes)``."""
    if faces is None:
        faces = recognizer.detect_faces(frame)
    boxes: list[BBox] = []
    for face in faces:
        x, y, width, height = face["bbox"]
        boxes.append((x, y, x + width, y + height))

    if not mask_owner and not mask_strangers:
        return [], boxes, []

    has_template = any(sample is not None for sample in recognizer.registered_embeddings)
    verified_owners: list[BBox] = []
    if not has_template or (mask_owner and mask_strangers):
        masked = boxes
    else:
        matches = []
        uncertain = set()
        for index, face in enumerate(faces):
            try:
                matched, distance, failed = recognizer.verify_face_region(frame, face)
            except Exception:
                logger.exception("Verification failed for a detected face")
                uncertain.add(index)
                continue
            if failed:
                uncertain.add(index)
            elif matched:
                matches.append((distance, index))
        owner = min(matches)[1] if matches else None
        if owner is not None and owner not in uncertain and not mask_owner:
            verified_owners.append(boxes[owner])
        masked = [
            box for index, box in enumerate(boxes)
            if index in uncertain or (mask_owner if index == owner else mask_strangers)
        ]

    return [
        {"class_name": "face", "bbox": box, "confidence": 1.0, "mask_mode": "solid_mask"}
        for box in masked
    ], boxes, verified_owners


def face_masks(
    recognizer,
    frame: np.ndarray,
    mask_owner: bool,
    mask_strangers: bool,
    *,
    faces: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[Detection], list[BBox]]:
    """Return masks in ``(x1, y1, x2, y2)`` plus every observed face box."""
    masks, boxes, _ = face_masks_with_owners(
        recognizer, frame, mask_owner, mask_strangers, faces=faces,
    )
    return masks, boxes
