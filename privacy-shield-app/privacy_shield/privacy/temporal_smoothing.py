from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil, floor
from typing import Any

import cv2
import numpy as np

MOTION_CLASSES = frozenset({"id_card", "credit_card", "document", "receipt",
                            "cell phone", "smartphone_screen", "qr_code"})
MOTION_INPUT_SIDE = 480


def motion_image(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if height < 1 or width < 1:
        return np.zeros((1, 1), dtype=np.uint8)
    factor = min(1.0, MOTION_INPUT_SIDE / max(width, height))
    resized = cv2.resize(frame, (max(1, round(width * factor)), max(1, round(height * factor))),
                         interpolation=cv2.INTER_AREA) if factor < 1 else frame
    return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)


def estimate_motion_box(previous, current, bbox, frame_shape):
    """Track local image features; return None when correspondence is unreliable."""
    height, width = frame_shape[:2]
    gray_h, gray_w = previous.shape
    sx, sy = gray_w / width, gray_h / height
    left, top, right, bottom = bbox
    x1, y1 = max(0, floor(left * sx)), max(0, floor(top * sy))
    x2, y2 = min(gray_w, ceil(right * sx)), min(gray_h, ceil(bottom * sy))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    points = cv2.goodFeaturesToTrack(previous[y1:y2, x1:x2], maxCorners=24,
                                     qualityLevel=0.01, minDistance=3)
    if points is None or len(points) < 4:
        return None
    points += np.array([x1, y1], dtype=np.float32)
    options = {"winSize": (21, 21), "maxLevel": 2}
    shifted, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)  # type: ignore[call-overload]
    if shifted is None or forward is None:
        return None
    valid = forward.reshape(-1).astype(bool) & np.isfinite(shifted.reshape(-1, 2)).all(axis=1)
    points, shifted = points[valid], shifted[valid]
    if len(points) < 4:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, shifted, None, **options)  # type: ignore[call-overload]
    if returned is None or backward is None:
        return None
    error = np.linalg.norm((points - returned).reshape(-1, 2), axis=1)
    valid = backward.reshape(-1).astype(bool) & (error <= 1.5)
    points, shifted = points[valid], shifted[valid]
    if len(points) < 4:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(points, shifted, method=cv2.RANSAC,
                                                    ransacReprojThreshold=2.0)
    if transform is None or inliers is None or int(inliers.sum()) < max(4, ceil(len(points) * 0.6)):
        return None
    if not np.isfinite(transform).all() or not 0.5 <= np.linalg.norm(transform[:, 0]) <= 2.0:
        return None
    corners = np.array([[[left * sx, top * sy], [right * sx, top * sy],
                         [right * sx, bottom * sy], [left * sx, bottom * sy]]], dtype=np.float32)
    mapped = cv2.transform(corners, transform)[0]
    x1, y1 = max(0, floor(float(mapped[:, 0].min()) / sx)), max(0, floor(float(mapped[:, 1].min()) / sy))
    x2, y2 = min(width, ceil(float(mapped[:, 0].max()) / sx)), min(height, ceil(float(mapped[:, 1].max()) / sy))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def union_bbox(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _stabilize_bbox(
    prev: Sequence[float | int],
    current: Sequence[float | int],
    iou: float,
) -> tuple[int, int, int, int]:
    nx1, ny1, nx2, ny2 = int(current[0]), int(current[1]), int(current[2]), int(current[3])
    if iou < 0.85:
        return (nx1, ny1, nx2, ny2)
    px1, py1, px2, py2 = int(prev[0]), int(prev[1]), int(prev[2]), int(prev[3])
    min_side = max(1, min(nx2 - nx1, ny2 - ny1))
    jitter_limit = max(3, min(8, round(min_side * 0.04)))
    if max(abs(nx1 - px1), abs(ny1 - py1), abs(nx2 - px2), abs(ny2 - py2)) > jitter_limit:
        return (nx1, ny1, nx2, ny2)
    return (
        min(nx1, round(0.80 * px1 + 0.20 * nx1)),
        min(ny1, round(0.80 * py1 + 0.20 * ny1)),
        max(nx2, round(0.80 * px2 + 0.20 * nx2)),
        max(ny2, round(0.80 * py2 + 0.20 * ny2)),
    )


def calculate_iou(box1: Sequence[float | int], box2: Sequence[float | int]) -> float:
    """
    Tính toán chỉ số Intersection over Union (IoU) giữa 2 bounding box.
    Định dạng box: (x1, y1, x2, y2)
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Tìm tọa độ vùng giao nhau
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    # Tính diện tích từng box
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

    union_area = box1_area + box2_area - inter_area
    if union_area == 0:
        return 0.0

    return inter_area / union_area


class TemporalSmoothing:
    hold_frames: int
    iou_threshold: float
    active_boxes: list[dict[str, Any]]

    def __init__(self, hold_frames: int = 5, iou_threshold: float = 0.3, motion_tracking: bool = False) -> None:
        """
        hold_frames: Số lượng frame giữ lại mask khi bị mất dấu (TTL).
        iou_threshold: Ngưỡng IoU tối thiểu để coi 2 bbox ở 2 frame liên tiếp là cùng 1 vật thể.
        """
        self.hold_frames = hold_frames
        self.iou_threshold = iou_threshold
        # Mỗi active_box là một dict: { 'class_name': ..., 'bbox': (x1, y1, x2, y2), 'ttl': ..., 'confidence': ... }
        self.active_boxes = []
        self.motion_tracking = motion_tracking
        self._previous_gray: np.ndarray | None = None
        self._previous_shape: tuple[int, ...] | None = None

    def reset(self) -> None:
        """Drop all tracks at session boundaries."""
        self.active_boxes = []
        self._previous_gray = None
        self._previous_shape = None

    def update(
        self, new_detections: list[dict[str, Any]], *, discard: Callable[[dict[str, Any]], bool] | None = None,
        frame: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """
        new_detections: Danh sách bbox phát hiện mới từ detector ở frame hiện tại:
                        [{'class_name': ..., 'bbox': (x1, y1, x2, y2), 'confidence': ...}]
        Trả về: Danh sách bbox sau khi đã được làm mịn (bao gồm cả các bbox đang được giữ lại do bị miss).
        """
        if discard is not None:
            new_detections = [box for box in new_detections if not discard(box)]
            self.active_boxes = [box for box in self.active_boxes if not discard(box)]

        previous_gray = self._previous_gray
        current_gray = motion_image(frame) if self.motion_tracking and frame is not None else None
        same_geometry = frame is not None and self._previous_shape == frame.shape
        self._previous_gray = current_gray
        self._previous_shape = frame.shape if frame is not None else None

        # 1. Giảm TTL của tất cả các box hiện có
        for box in self.active_boxes:
            box["ttl"] -= 1

        matched_new_indices: set[int] = set()

        # 2. So khớp các phát hiện mới với các box đang theo dõi
        for active_box in self.active_boxes:
            best_iou = 0.0
            best_idx = -1

            for i, new_det in enumerate(new_detections):
                if i in matched_new_indices:
                    continue
                # Chỉ so khớp nếu cùng class
                if new_det["class_name"] != active_box["class_name"]:
                    continue

                iou = calculate_iou(active_box["bbox"], new_det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            # Nếu tìm thấy so khớp tốt hơn ngưỡng
            if best_iou >= self.iou_threshold and best_idx != -1:
                observed_prev = active_box["ttl"] == self.hold_frames - 1
                next_bbox = new_detections[best_idx]["bbox"]
                stabilized = (
                    _stabilize_bbox(active_box["bbox"], next_bbox, best_iou)
                    if observed_prev
                    else next_bbox
                )
                active_box["bbox"] = stabilized
                active_box["observed_bbox"] = stabilized
                active_box["confidence"] = new_detections[best_idx]["confidence"]
                active_box["ttl"] = self.hold_frames  # Reset TTL
                active_box["mask_mode"] = new_detections[best_idx].get("mask_mode")  # Cập nhật mask_mode
                active_box["source"] = new_detections[best_idx].get("source")
                matched_new_indices.add(best_idx)
            elif (active_box["ttl"] > 0 and active_box["class_name"] in MOTION_CLASSES
                  and previous_gray is not None and current_gray is not None and frame is not None
                  and same_geometry):
                predicted = estimate_motion_box(previous_gray, current_gray, active_box["bbox"], frame.shape)
                if predicted is not None:
                    active_box["bbox"] = predicted

        # 3. Loại bỏ các box hết hạn (ttl <= 0)
        self.active_boxes = [box for box in self.active_boxes if box["ttl"] > 0]

        # 4. Thêm các phát hiện mới chưa được khớp vào danh sách theo dõi
        for i, new_det in enumerate(new_detections):
            if i not in matched_new_indices:
                self.active_boxes.append({
                    "class_name": new_det["class_name"],
                    "bbox": new_det["bbox"],
                    "observed_bbox": new_det["bbox"],
                    "confidence": new_det["confidence"],
                    "ttl": self.hold_frames,
                    "mask_mode": new_det.get("mask_mode"),
                    "source": new_det.get("source"),
                })

        # 5. Trả về danh sách bbox làm mịn
        return [
            {
                "class_name": box["class_name"],
                # Keep the last observed region covered even when motion
                # estimation is imperfect or no longer sees the object.
                "bbox": union_bbox(box["bbox"], box["observed_bbox"]),
                "confidence": box["confidence"],
                "mask_mode": box.get("mask_mode")  # Giữ trường mask_mode đầu ra
            }
            for box in self.active_boxes
        ]
