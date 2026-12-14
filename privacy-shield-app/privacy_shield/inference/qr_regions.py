"""Find QR regions without retaining decoded content."""

from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
import zxingcpp

Box = tuple[int, int, int, int]
RotatedRect = tuple[tuple[float, float], tuple[float, float], float]
Candidate = tuple[float, RotatedRect, Box, bool]
SCAN_SIDE = 960
MAX_RECOVERY_REGIONS = 4
QR_FORMATS = zxingcpp.BarcodeFormats(zxingcpp.BarcodeFormat.QRCode)


def _valid_quad(position: Any, *, min_edge: float = 14.0) -> np.ndarray | None:
    pts = np.array(
        [
            (position.top_left.x, position.top_left.y),
            (position.top_right.x, position.top_right.y),
            (position.bottom_right.x, position.bottom_right.y),
            (position.bottom_left.x, position.bottom_left.y),
        ],
        dtype=np.float32,
    )
    edges = [float(np.linalg.norm(pts[(idx + 1) % 4] - pts[idx])) for idx in range(4)]
    shortest, longest = min(edges), max(edges)
    if shortest < min_edge or longest / max(1.0, shortest) > 2.1:
        return None
    return pts


def _scan(gray: np.ndarray, *, try_downscale: bool = False, min_edge: float = 14.0) -> list[Box]:
    results = zxingcpp.read_barcodes(
        gray,
        formats=QR_FORMATS,
        try_downscale=try_downscale,
        return_errors=True,
    )
    regions: list[Box] = []
    for result in results:
        pts = _valid_quad(result.position, min_edge=min_edge)
        if pts is None:
            continue
        left, top = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
        right, bottom = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
        if right > left and bottom > top:
            regions.append((left, top, right, bottom))
    return regions


def _suppress_nested(boxes: list[Box]) -> list[Box]:
    ordered = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[Box] = []
    for box in ordered:
        left, top, right, bottom = box
        area = max(1, (right - left) * (bottom - top))
        if any(
            max(0, min(right, kr) - max(left, kl)) * max(0, min(bottom, kb) - max(top, kt)) >= 0.55 * area
            for kl, kt, kr, kb in kept
        ):
            continue
        kept.append(box)
    return kept


def _is_covered(cx: float, cy: float, area: float, boxes: list[Box], min_ratio: float = 0.45) -> bool:
    return any(
        left <= cx <= right and top <= cy <= bottom and (right - left) * (bottom - top) >= min_ratio * area
        for left, top, right, bottom in boxes
    )


def _recovery_regions(gray: np.ndarray, detected: list[Box]) -> Iterator[Candidate]:
    height, width = gray.shape
    max_area = float(width * height) * 0.22
    peak = cv2.minMaxLoc(gray)[1]
    if peak < 50:
        return
    raw_candidates: list[tuple[float, float, RotatedRect, Box, bool]] = []
    binary_masks: list[np.ndarray] = []
    for thresh in sorted({int(min(150, peak * 0.65)), int(min(115, peak * 0.52))}, reverse=True):
        if thresh >= 92:
            _, bright = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
            binary_masks.append(bright)
    # Local gradient mask isolates motion-blurred or tilted QRs placed on bright walls or white sheets
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    _, grad_bin = cv2.threshold(grad, 72, 255, cv2.THRESH_BINARY)
    binary_masks.append(
        cv2.morphologyEx(grad_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    )

    for mask in binary_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 600.0 or area > max_area:
                continue
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(contour)
            short_side, long_side = min(rw, rh), max(rw, rh)
            if short_side < 24.0 or long_side > max(width, height) * 0.68:
                continue
            if long_side / max(1.0, short_side) > 3.2 or area / max(1.0, rw * rh) < 0.34:
                continue
            if _is_covered(cx, cy, area, detected):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            margin = int(min(w, h) * 0.11)
            if max(w, h) >= 240:
                sub = gray[y + margin : y + h - margin : 2, x + margin : x + w - margin : 2].astype(np.int16)
                if min(sub.shape[:2]) < 6 or float(sub.std()) < 22.0:
                    continue
                detail_y = float(np.mean(np.abs(sub[1:, :] - sub[:-1, :]) > 16))
                detail_x = float(np.mean(np.abs(sub[:, 1:] - sub[:, :-1]) > 16))
            else:
                sub = gray[y + margin : y + h - margin, x + margin : x + w - margin].astype(np.int16)
                if min(sub.shape[:2]) < 12 or float(sub.std()) < 22.0:
                    continue
                detail_y = float(np.mean(np.abs(sub[2:, :] - sub[:-2, :]) > 16))
                detail_x = float(np.mean(np.abs(sub[:, 2:] - sub[:, :-2]) > 16))
            detail = min(detail_x, detail_y)
            if detail >= 0.10:
                can_deblur = bool(float(np.percentile(sub, 85)) >= 170.0 and max(w, h) <= 260)
                rect: RotatedRect = ((float(cx), float(cy)), (float(rw), float(rh)), float(angle))
                raw_candidates.append((detail, area, rect, (x, y, x + w, y + h), can_deblur))

    selected: list[tuple[float, float, RotatedRect, Box, bool]] = []
    for item in sorted(raw_candidates, key=lambda entry: (entry[0], entry[1]), reverse=True):
        _, area, ((cx, cy), (rw, rh), _), _, _ = item
        if any(
            abs(cx - scx) <= max(rw, srw) * 0.35
            and abs(cy - scy) <= max(rh, srh) * 0.35
            and min(area, sarea) / max(1.0, max(area, sarea)) >= 0.45
            for _, sarea, ((scx, scy), (srw, srh), _), _, _ in selected
        ):
            continue
        selected.append(item)
        if len(selected) == MAX_RECOVERY_REGIONS:
            break
    for _, area, rect, box, can_deblur in selected:
        yield area, rect, box, can_deblur


def _recover_deskewed(gray: np.ndarray, rect: RotatedRect) -> list[Box]:
    (cx, cy), (rw, rh), angle = rect
    short_side, long_side = min(rw, rh), max(rw, rh)
    scale = max(2.0, min(3.8, 380.0 / max(1.0, short_side)))
    scale = max(1.0, min(scale, 780.0 / max(1.0, long_side * 1.22)))
    out_w = max(32, int(round(rw * scale * 1.22)))
    out_h = max(32, int(round(rh * scale * 1.22)))
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    matrix[0, 2] += out_w / 2.0 - cx
    matrix[1, 2] += out_h / 2.0 - cy
    warped = cv2.warpAffine(gray, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inv_matrix = cv2.invertAffineTransform(matrix)

    for sharpen in (False, True):
        source = (
            cv2.addWeighted(warped, 1.6, cv2.GaussianBlur(warped, (0, 0), 1.0), -0.6, 0)
            if sharpen
            else warped
        )
        results = zxingcpp.read_barcodes(
            source,
            formats=QR_FORMATS,
            try_downscale=True,
            return_errors=True,
        )
        recovered: list[Box] = []
        for result in results:
            pts = _valid_quad(result.position, min_edge=16.0 * scale)
            if pts is None:
                continue
            mapped = cv2.transform(pts[None], inv_matrix)[0]
            left, top = int(np.floor(mapped[:, 0].min())), int(np.floor(mapped[:, 1].min()))
            right, bottom = int(np.ceil(mapped[:, 0].max())), int(np.ceil(mapped[:, 1].max()))
            if min(right - left, bottom - top) >= 16:
                recovered.append((left, top, right, bottom))
        if recovered:
            return recovered
    return []


def _restore_rows(gray: np.ndarray, length: int) -> np.ndarray:
    """Apply a regularized inverse for constant-velocity, one-axis motion."""
    padded = cv2.copyMakeBorder(gray, 0, 0, length, length, cv2.BORDER_REFLECT_101)
    frequencies = np.fft.rfftfreq(padded.shape[1])
    response = np.sinc(length * frequencies) / np.sinc(frequencies)
    inverse = response / (response**2 + 0.02)
    restored = np.fft.irfft(np.fft.rfft(padded, axis=1) * inverse, n=padded.shape[1], axis=1)
    return restored[:, length:-length].clip(0, 255).astype(np.uint8)


def _recover(
    gray: np.ndarray,
    area: float,
    rect: RotatedRect,
    region: Box,
    *,
    can_deblur: bool = True,
) -> Iterator[Box]:
    deskewed = _recover_deskewed(gray, rect)
    if deskewed:
        yield from deskewed
        return
    if not can_deblur:
        return

    height, width = gray.shape
    left, top, right, bottom = region
    w, h = right - left, bottom - top
    if min(w, h) < 42 or max(w, h) > min(width, height) * 0.63 or not 0.65 <= w / h <= 1.54:
        return
    if area < 0.55 * w * h:
        return
    side = min(w, h)
    pad = max(7, round(max(w, h) * 0.13))
    x, y = max(0, left - pad), max(0, top - pad)
    crop = gray[y : min(height, bottom + pad), x : min(width, right + pad)]
    lengths = dict.fromkeys(min(23, round(side * ratio) | 1) for ratio in (0.09, 0.07, 0.11, 0.13))
    for length in lengths:
        for vertical in (False, True):
            restored = _restore_rows(crop.T if vertical else crop, length)
            found = [
                (a, b, c, d)
                for a, b, c, d in _scan(np.ascontiguousarray(restored.T if vertical else restored))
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
    boxes = _scan(gray, try_downscale=False)
    for area, rect, region, can_deblur in _recovery_regions(gray, boxes):
        (cx, cy), _, _ = rect
        if _is_covered(cx, cy, area, boxes, min_ratio=0.20):
            continue
        boxes.extend(_recover(gray, area, rect, region, can_deblur=can_deblur))
    boxes = _suppress_nested(boxes)

    scale_x, scale_y = width / gray.shape[1], height / gray.shape[0]
    output: list[Box] = []
    for left, top, right, bottom in boxes:
        pad_x, pad_y = (right - left) * 0.08, (bottom - top) * 0.08
        output.append((
            max(0, int((left - pad_x) * scale_x)),
            max(0, int((top - pad_y) * scale_y)),
            min(width, int((right + pad_x) * scale_x + 1)),
            min(height, int((bottom + pad_y) * scale_y + 1)),
        ))
    return output

