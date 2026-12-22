"""Local ONNX Runtime wrapper for Apache-2.0 PP-OCRv3 DBNet scene-text detection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import ModelManifest
from privacy_shield.inference.onnx_session import create_onnx_session, validate_onnx_device

_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
_INV_STD = (1.0 / (255.0 * np.array([0.229, 0.224, 0.225], dtype=np.float32))).reshape(1, 1, 3)
_ROI_SIZE = 192
_CLOSEUP_W = 320
_CLOSEUP_H = 192
_SCHARR_W = 640
_ELLIPSE_13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
_ELLIPSE_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


@dataclass(frozen=True, slots=True)
class RoiTextLayout:
    """Single-pass neural DBNet text layout summary for a candidate bounding box."""

    has_clear_text: bool
    has_blurred_text: bool
    horizontal_rows: int
    min_y_frac: float
    max_y_frac: float

    @property
    def spans_card_body(self) -> bool:
        """True when printed text spans past a single end-cap sticker (upright or inverted)."""
        return self.has_clear_text and self.min_y_frac <= 0.48 and self.max_y_frac >= 0.54


@dataclass(frozen=True, slots=True)
class TextOrientationCandidate:
    """Uncovered multi-word printed text cluster centroid and principal tilt angle."""

    cx: float
    cy: float
    angle_deg: float
    is_dark_surface: bool


_EMPTY_LAYOUT = RoiTextLayout(False, False, 0, 1.0, 0.0)


class OnnxTextDetector:
    """Detect real printed character regions to verify cards/documents and close-up sheets."""

    def __init__(
        self,
        path: str | Path,
        manifest_path: str | Path,
        threads: int = 2,
        device: str = "cpu",
    ) -> None:
        validate_onnx_device(device)
        model_path = Path(path)
        self.manifest = ModelManifest.load(manifest_path)
        self.manifest.validate_asset(model_path)
        self.session = create_onnx_session(
            model_path,
            threads=threads,
            device=device,
            strict_cuda=False,
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Expected one float32 image input and one DBNet probability output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def _run_map(self, canvas_bgr: np.ndarray) -> np.ndarray:
        norm = (canvas_bgr.astype(np.float32) - _MEAN) * _INV_STD
        tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)
        prob = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0], dtype=np.float32)
        if prob.ndim == 4:
            return np.asarray(prob[0, 0], dtype=np.float32)
        if prob.ndim == 3:
            return np.asarray(prob[0], dtype=np.float32)
        return prob

    def _infer_roi_prob(self, frame: np.ndarray, bbox: Sequence[int]) -> tuple[np.ndarray, int, int] | None:
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
        x2, y2 = min(fw, int(bbox[2])), min(fh, int(bbox[3]))
        cw, ch = x2 - x1, y2 - y1
        if cw < 12 or ch < 10:
            return None
        crop = frame[y1:y2, x1:x2]
        gain = min(_ROI_SIZE / cw, _ROI_SIZE / ch)
        rw = max(16, min(_ROI_SIZE, round(cw * gain)))
        rh = max(16, min(_ROI_SIZE, round(ch * gain)))
        resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((_ROI_SIZE, _ROI_SIZE, 3), int(np.median(resized)), dtype=np.uint8)
        canvas[:rh, :rw] = resized
        return self._run_map(canvas)[:rh, :rw], rw, rh

    def analyze_roi(self, frame: np.ndarray, bbox: Sequence[int]) -> RoiTextLayout:
        """Compute clear/blurred text presence, row count, and vertical span in ONE ONNX pass."""
        inferred = self._infer_roi_prob(frame, bbox)
        if inferred is None:
            return _EMPTY_LAYOUT
        prob, _rw, rh = inferred
        max_p = float(prob.max())
        if max_p < 0.18:
            return _EMPTY_LAYOUT

        has_blurred = False
        blur_mask = (prob >= 0.14).astype(np.uint8)
        n_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(blur_mask, connectivity=8)
        for idx in range(1, n_b):
            if int(st_b[idx, 4]) >= 2 and float(prob[lbl_b == idx].mean()) >= 0.18:
                has_blurred = True
                break

        if max_p < 0.32:
            return RoiTextLayout(False, has_blurred, 0, 1.0, 0.0)

        clear_mask = (prob >= 0.24).astype(np.uint8)
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(clear_mask, connectivity=8)
        has_clear = False
        min_top = rh
        max_bot = 0
        for idx in range(1, n_c):
            if int(st_c[idx, 4]) < 8:
                continue
            if float(prob[lbl_c == idx].mean()) >= 0.32:
                has_clear = True
                top_y = int(st_c[idx, 1])
                bot_y = top_y + int(st_c[idx, 3])
                min_top = min(min_top, top_y)
                max_bot = max(max_bot, bot_y)

        if not has_clear:
            return RoiTextLayout(False, has_blurred, 0, 1.0, 0.0)

        def _count_axis_rows(horiz: bool) -> int:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1) if horiz else (1, 15))
            merged = cv2.dilate(clear_mask, kernel, iterations=1)
            n_r, _, st_r, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
            min_wide_span = max(24, round((_rw if horiz else rh) * 0.38))
            span_col = 2 if horiz else 3
            pos_col = 1 if horiz else 0
            positions = sorted(
                int(st_r[i, pos_col]) + int(st_r[i, 5 - span_col]) // 2
                for i in range(1, n_r)
                if int(st_r[i, 4]) >= 12 and int(st_r[i, span_col]) >= min_wide_span
            )
            distinct_pos: list[int] = []
            for pos in positions:
                if not distinct_pos or abs(pos - distinct_pos[-1]) >= 10:
                    distinct_pos.append(pos)
            return len(distinct_pos)

        max_rows = max(_count_axis_rows(True), _count_axis_rows(False))
        inv_rh = 1.0 / float(max(1, rh))
        return RoiTextLayout(True, True, max_rows, min_top * inv_rh, max_bot * inv_rh)

    def has_printed_text(self, frame: np.ndarray, bbox: Sequence[int]) -> bool:
        """Return True iff the candidate region contains genuine printed text/digits."""
        return self.analyze_roi(frame, bbox).has_clear_text

    @staticmethod
    def _estimate_scharr_text_orientations(
        frame: np.ndarray,
        known_boxes: Sequence[tuple[int, int, int, int]] = (),
        excluded_zones: Sequence[tuple[int, int, int, int]] = (),
        *,
        max_candidates: int = 2,
    ) -> list[TextOrientationCandidate]:
        """Estimate true text-line counter-rotation angles for up to 2 uncovered printed text clusters."""
        fh, fw = frame.shape[:2]
        tw = _SCHARR_W
        th = max(180, round(tw * fh / max(1, fw)))
        sx, sy = fw / tw, fh / th
        small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0) * np.float32(0.0625)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) * np.float32(0.0625)
        jxx = cv2.boxFilter(gx * gx, -1, (7, 7))
        jyy = cv2.boxFilter(gy * gy, -1, (7, 7))
        jxy = cv2.boxFilter(gx * gy, -1, (7, 7))
        aniso = cv2.magnitude(jxx - jyy, jxy + jxy)
        lam2 = (jxx + jyy - aniso) * np.float32(0.5)

        for kx1, ky1, kx2, ky2 in known_boxes:
            ry1 = max(0, int(ky1 / sy))
            ry2 = min(th, int(np.ceil(ky2 / sy)))
            rx1 = max(0, int(kx1 / sx))
            rx2 = min(tw, int(np.ceil(kx2 / sx)))
            lam2[ry1:ry2, rx1:rx2] = 0.0

        for ex1, ey1, ex2, ey2 in excluded_zones:
            ry1 = max(0, int(ey1 / sy))
            ry2 = min(th, int(np.ceil(ey2 / sy)))
            rx1 = max(0, int(ex1 / sx))
            rx2 = min(tw, int(np.ceil(ex2 / sx)))
            sub_g = gray[ry1:ry2, rx1:rx2]
            sub_l = lam2[ry1:ry2, rx1:rx2]
            sub_l[sub_g < 145] = 0.0

        mask = cv2.dilate((lam2 >= 110.0).astype(np.uint8), _ELLIPSE_13, iterations=1)
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ranked: list[tuple[float, int]] = []
        for idx in range(1, n_cc):
            if int(st[idx, 4]) < 120:
                continue
            energy = float(lam2[lbl == idx].sum())
            if energy >= 950_000.0:
                ranked.append((energy, idx))

        if not ranked:
            return []

        ranked.sort(reverse=True)
        # Smooth 2D corner peaks into continuous word/line ridges so vertical letter stems do not flip angle by 90 deg
        env = cv2.GaussianBlur(np.minimum(lam2, np.float32(2500.0)), (7, 7), 1.6)
        ex = cv2.Scharr(env, cv2.CV_32F, 1, 0)
        ey = cv2.Scharr(env, cv2.CV_32F, 0, 1)

        candidates: list[TextOrientationCandidate] = []
        for _, comp_idx in ranked[:max_candidates]:
            comp = lbl == comp_idx
            sel = comp & (lam2 >= 80.0)
            if not np.any(sel):
                sel = comp
            ys, xs = np.nonzero(sel)
            weights = lam2[sel]
            w_total = float(np.sum(weights))
            if w_total <= 0.0:
                continue
            cx = float(np.sum(xs * weights) / w_total) * sx
            cy = float(np.sum(ys * weights) / w_total) * sy
            ex_c = ex[comp]
            ey_c = ey[comp]
            s_diff = float(np.sum(ex_c * ex_c - ey_c * ey_c))
            s_2xy = float(np.sum(2.0 * ex_c * ey_c))
            grad_deg = 0.5 * float(np.rad2deg(np.arctan2(s_2xy, s_diff)))
            phi = ((grad_deg + 180.0) % 180.0) - 90.0
            core = cv2.dilate(sel.astype(np.uint8), _ELLIPSE_9, iterations=1) > 0
            is_dark = bool(np.any(core) and float(np.percentile(gray[core], 75)) < 115.0)
            candidates.append(TextOrientationCandidate(cx, cy, phi, is_dark))
        return candidates

    def analyze_scene_text(
        self,
        frame: np.ndarray,
        excluded_zones: Sequence[tuple[int, int, int, int]] = (),
        *,
        known_boxes: Sequence[tuple[int, int, int, int]] = (),
    ) -> tuple[list[tuple[int, int, int, int]], list[TextOrientationCandidate]]:
        """Single-pass scene text analysis returning close-up document boxes and tilt orientations."""
        fh, fw = frame.shape[:2]
        if fh < 64 or fw < 64:
            return [], []

        orients = self._estimate_scharr_text_orientations(frame, known_boxes, excluded_zones)
        orient = next(
            (cand for cand in orients if not cand.is_dark_surface and 14.0 <= abs(cand.angle_deg) <= 76.0),
            None,
        )
        cw_buf, ch_buf = (_CLOSEUP_H, _CLOSEUP_W) if fh > fw else (_CLOSEUP_W, _CLOSEUP_H)
        resized = cv2.resize(frame, (cw_buf, ch_buf), interpolation=cv2.INTER_LINEAR)
        prob = self._run_map(resized)
        max_p = float(prob.max())
        clusters: list[tuple[int, int, int, int]] = []

        if max_p >= 0.42:
            binary = (prob >= 0.30).astype(np.uint8)
            clusters = self._cluster_oriented_lines(
                frame, prob, binary, excluded_zones, known_boxes, vertical_text=False
            )
            if not clusters:
                clusters = self._cluster_oriented_lines(
                    frame, prob, binary, excluded_zones, known_boxes, vertical_text=True
                )

        if not clusters and orient is not None:
            mat_full = cv2.getRotationMatrix2D((orient.cx, orient.cy), orient.angle_deg, 1.0)
            mat_full[0, 2] += fw / 2.0 - orient.cx
            mat_full[1, 2] += fh / 2.0 - orient.cy
            rot_frame = cv2.warpAffine(
                frame,
                mat_full,
                (fw, fh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            rot_resized = cv2.resize(rot_frame, (cw_buf, ch_buf), interpolation=cv2.INTER_LINEAR)
            rot_prob = self._run_map(rot_resized)
            if float(rot_prob.max()) >= 0.42:
                inv_full = cv2.invertAffineTransform(mat_full)
                rot_bin = (rot_prob >= 0.28).astype(np.uint8)
                diag_boxes = self._cluster_oriented_lines(
                    rot_frame, rot_prob, rot_bin, (), (), vertical_text=False
                )
                for bx1, by1, bx2, by2 in diag_boxes:
                    corners = np.array([[[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]], dtype=np.float32)
                    mapped = cv2.transform(corners, inv_full)[0]
                    mx1 = max(0, int(np.floor(mapped[:, 0].min())))
                    my1 = max(0, int(np.floor(mapped[:, 1].min())))
                    mx2 = min(fw, int(np.ceil(mapped[:, 0].max())))
                    my2 = min(fh, int(np.ceil(mapped[:, 1].max())))
                    ccx, ccy = (mx1 + mx2) // 2, (my1 + my2) // 2
                    if any(kx1 <= ccx <= kx2 and ky1 <= ccy <= ky2 for kx1, ky1, kx2, ky2 in known_boxes):
                        continue
                    if any(ex1 <= ccx <= ex2 and ey1 <= ccy <= ey2 for ex1, ey1, ex2, ey2 in excluded_zones):
                        roi_hsv = cv2.cvtColor(frame[my1:my2, mx1:mx2], cv2.COLOR_BGR2HSV)
                        if not (
                            float(np.median(roi_hsv[:, :, 2])) >= 165.0
                            and float(np.median(roi_hsv[:, :, 1])) <= 48.0
                        ):
                            continue
                    if mx2 > mx1 and my2 > my1:
                        clusters.append((mx1, my1, mx2, my2))
        return clusters, orients

    def detect_closeup_text_documents(
        self,
        frame: np.ndarray,
        excluded_zones: Sequence[tuple[int, int, int, int]] = (),
        *,
        known_boxes: Sequence[tuple[int, int, int, int]] = (),
    ) -> list[tuple[int, int, int, int]]:
        """Group dense multi-line document text when a close-up sheet overflows camera edges."""
        clusters, _ = self.analyze_scene_text(frame, excluded_zones, known_boxes=known_boxes)
        return clusters

    def _cluster_oriented_lines(
        self,
        frame: np.ndarray,
        prob: np.ndarray,
        binary: np.ndarray,
        excluded_zones: Sequence[tuple[int, int, int, int]],
        known_boxes: Sequence[tuple[int, int, int, int]],
        *,
        vertical_text: bool,
    ) -> list[tuple[int, int, int, int]]:
        fh, fw = frame.shape[:2]
        ph, pw = prob.shape[:2]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9) if vertical_text else (9, 1))
        merged = cv2.dilate(binary, kernel, iterations=1)
        num_cc, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

        sx = fw / max(1, pw)
        sy = fh / max(1, ph)
        lines: list[tuple[int, int, int, int]] = []
        for idx in range(1, num_cc):
            lx, ly, lw, lh, area = (int(stats[idx, k]) for k in range(5))
            if not vertical_text:
                if area < 18 or lw < 18 or lh > ph * 0.30:
                    continue
            else:
                if area < 18 or lh < 18 or lw > pw * 0.30:
                    continue
            line_prob = prob[ly : ly + lh, lx : lx + lw]
            active = binary[ly : ly + lh, lx : lx + lw] > 0
            if not np.any(active) or float(line_prob[active].mean()) < 0.44:
                continue
            fx1 = max(0, round(lx * sx))
            fy1 = max(0, round(ly * sy))
            fx2 = min(fw, round((lx + lw) * sx))
            fy2 = min(fh, round((ly + lh) * sy))
            cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
            if any(kx1 <= cx <= kx2 and ky1 <= cy <= ky2 for kx1, ky1, kx2, ky2 in known_boxes):
                continue
            lines.append((fx1, fy1, fx2, fy2))

        if len(lines) < 4:
            return []

        lines.sort(key=lambda b: (b[0], b[1]) if vertical_text else (b[1], b[0]))
        visited = [False] * len(lines)
        clusters: list[tuple[int, int, int, int]] = []

        for start in range(len(lines)):
            if visited[start]:
                continue
            queue = [start]
            visited[start] = True
            group = []
            while queue:
                cur = queue.pop()
                group.append(lines[cur])
                cx1, cy1, cx2, cy2 = lines[cur]
                thickness = max(1, (cx2 - cx1) if vertical_text else (cy2 - cy1))
                for nxt in range(len(lines)):
                    if visited[nxt]:
                        continue
                    nx1, ny1, nx2, ny2 = lines[nxt]
                    nthick = max(1, (nx2 - nx1) if vertical_text else (ny2 - ny1))
                    if max(thickness, nthick) > 2.8 * min(thickness, nthick):
                        continue
                    avg_t = 0.5 * (thickness + nthick)
                    v_gap = max(0, max(cy1, ny1) - min(cy2, ny2))
                    h_gap = max(0, max(cx1, nx1) - min(cx2, nx2))
                    perp_gap, para_gap = (h_gap, v_gap) if vertical_text else (v_gap, h_gap)
                    if perp_gap <= 5.2 * avg_t and para_gap <= 1.2 * avg_t:
                        visited[nxt] = True
                        queue.append(nxt)

            distinct_rows: list[int] = []
            ordered = sorted(group, key=lambda b: b[0] if vertical_text else b[1])
            for gx1, gy1, gx2, gy2 in ordered:
                mid = ((gx1 + gx2) // 2) if vertical_text else ((gy1 + gy2) // 2)
                gt = max(8, (gx2 - gx1) if vertical_text else (gy2 - gy1))
                if not distinct_rows or abs(mid - distinct_rows[-1]) >= int(0.85 * gt):
                    distinct_rows.append(mid)
            if len(distinct_rows) < 4:
                continue

            gx1 = min(b[0] for b in group)
            gy1 = min(b[1] for b in group)
            gx2 = max(b[2] for b in group)
            gy2 = max(b[3] for b in group)
            pad_x = max(12, round((gx2 - gx1) * (0.10 if vertical_text else 0.06)))
            pad_y = max(16, round((gy2 - gy1) * (0.06 if vertical_text else 0.10)))
            box = (
                max(0, gx1 - pad_x),
                max(0, gy1 - pad_y),
                min(fw, gx2 + pad_x),
                min(fh, gy2 + pad_y),
            )
            bw_box = max(1, box[2] - box[0])
            bh_box = max(1, box[3] - box[1])
            min_span = round((fw if vertical_text else fh) * 0.22)
            span = bw_box if vertical_text else bh_box
            if span < min_span or not (0.30 <= (bw_box / bh_box) <= 3.35):
                continue

            roi_hsv = cv2.cvtColor(frame[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2HSV)
            med_v = float(np.median(roi_hsv[:, :, 2]))
            med_s = float(np.median(roi_hsv[:, :, 1]))
            std_s = float(np.std(roi_hsv[:, :, 1]))

            # Reject dark chalkboards/screens (low median V); allow red company stamps / colored headers
            # (higher std_s <= 75) when the paper sheet itself is clearly light (med_v >= 165, med_s <= 48).
            if med_v < 110.0:
                continue
            is_bright_paper = med_v >= 165.0 and med_s <= 48.0
            is_pastel_note = med_v >= 195.0 and med_s <= 165.0 and std_s <= 42.0
            if not (is_pastel_note or (std_s <= 75.0 if is_bright_paper else std_s <= 38.0)):
                continue

            # If centered inside a user's torso zone, reject clothing graphics on shirts/hoodies
            # while allowing a real bright paper sheet (>= 4 lines on white paper) held at chest level!
            ccx, ccy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            in_torso = any(ex1 <= ccx <= ex2 and ey1 <= ccy <= ey2 for ex1, ey1, ex2, ey2 in excluded_zones)
            if in_torso and not is_bright_paper:
                continue

            clusters.append(box)

        return clusters
