"""Find QR regions without retaining decoded content."""

from collections.abc import Iterator

import cv2
import numpy as np
import zxingcpp

Box = tuple[int, int, int, int]
SCAN_SIDE = 960
MAX_RECOVERY_REGIONS = 4


def _scan(gray: np.ndarray) -> list[Box]:
    results = zxingcpp.read_barcodes(
        gray, formats=zxingcpp.BarcodeFormat.QRCode, try_downscale=False, return_errors=True,
    )
    regions = []
    for result in results:
        position = result.position
        points = (position.top_left, position.top_right, position.bottom_left, position.bottom_right)
        left, right = min(p.x for p in points), max(p.x for p in points)
        top, bottom = min(p.y for p in points), max(p.y for p in points)
        if right > left and bottom > top:
            regions.append((left, top, right, bottom))
    return regions


def _recovery_regions(gray: np.ndarray, detected: list[Box]) -> Iterator[Box]:
    height, width = gray.shape
    peak = cv2.minMaxLoc(gray)[1]
    if peak < 50:
        return
    _, bright = cv2.threshold(gray, min(150, peak * 0.65), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 42 or max(w, h) > min(width, height) * 0.63 or not 0.65 <= w / h <= 1.54:
            continue
        if cv2.contourArea(contour) < 0.55 * w * h:
            continue
        center_x, center_y = x + w // 2, y + h // 2
        if any(left <= center_x <= right and top <= center_y <= bottom for left, top, right, bottom in detected):
            continue
        margin = int(min(w, h) * 0.11)
        interior = gray[y + margin:y + h - margin, x + margin:x + w - margin].astype(np.int16)
        # Text lines and blank sheets have little contrast in at least one direction.
        detail = min(np.mean(np.abs(np.diff(interior, axis=axis)) > 10) for axis in (0, 1))
        if detail >= 0.10:
            candidates.append((detail, (x, y, x + w, y + h)))
    for _, box in sorted(candidates, reverse=True)[:MAX_RECOVERY_REGIONS]:
        yield box


def _restore_rows(gray: np.ndarray, length: int) -> np.ndarray:
    """Apply a regularized inverse for constant-velocity, one-axis motion."""
    padded = cv2.copyMakeBorder(gray, 0, 0, length, length, cv2.BORDER_REFLECT_101)
    frequencies = np.fft.rfftfreq(padded.shape[1])
    response = np.sinc(length * frequencies) / np.sinc(frequencies)
    inverse = response / (response**2 + 0.02)
    restored = np.fft.irfft(np.fft.rfft(padded, axis=1) * inverse, n=padded.shape[1], axis=1)
    return restored[:, length:-length].clip(0, 255).astype(np.uint8)


def _recover(gray: np.ndarray, region: Box) -> Iterator[Box]:
    height, width = gray.shape
    left, top, right, bottom = region
    side = min(right - left, bottom - top)
    pad = max(7, round(max(right - left, bottom - top) * 0.13))
    x, y = max(0, left - pad), max(0, top - pad)
    crop = gray[y:min(height, bottom + pad), x:min(width, right + pad)]
    lengths = dict.fromkeys(min(23, round(side * ratio) | 1) for ratio in (0.09, 0.07, 0.11, 0.13))
    for length in lengths:
        for vertical in (False, True):
            restored = _restore_rows(crop.T if vertical else crop, length)
            found = [
                (a, b, c, d) for a, b, c, d in _scan(np.ascontiguousarray(restored.T if vertical else restored))
                if min(c - a, d - b) >= 0.45 * side
            ]
            for a, b, c, d in found:
                yield x + a, y + b, x + c, y + d
            if found:
                return


def find_qr_regions(frame: np.ndarray) -> list[Box]:
    height, width = frame.shape[:2]
    factor = min(1.0, SCAN_SIDE / max(width, height))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if factor < 1.0:
        gray = cv2.resize(gray, (max(1, round(width * factor)), max(1, round(height * factor))))
    boxes = _scan(gray)
    for region in _recovery_regions(gray, boxes):
        boxes.extend(_recover(gray, region))

    scale_x, scale_y = width / gray.shape[1], height / gray.shape[0]
    output = []
    for left, top, right, bottom in boxes:
        pad_x, pad_y = (right - left) * 0.08, (bottom - top) * 0.08
        output.append((
            max(0, int((left - pad_x) * scale_x)), max(0, int((top - pad_y) * scale_y)),
            min(width, int((right + pad_x) * scale_x + 1)), min(height, int((bottom + pad_y) * scale_y + 1)),
        ))
    return output
