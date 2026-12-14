"""Build the audited 5-class semantic dataset (id_card, credit_card, cell phone, receipt, document + hard negatives)."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_privacy_detector import SPLITS, read_dataset  # noqa: E402

CLASSES = ["id_card", "credit_card", "cell phone", "receipt", "document"]
FIELDS = [
    "image",
    "split",
    "group",
    "source",
    "license",
    "session_id",
    "specimen_ids",
    "video_sha256",
    "frame",
]
BASE_DATASET = ROOT / "datasets" / "privacy-v1-dev-20261203"
TARGET_DATASET = ROOT / "datasets" / "privacy-v2-semantic"

FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
)


def encode_jpg(frame: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to encode JPEG")
    return buf.tobytes()


def xyxy_to_yolo_line(cls_idx: int, box: tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = max(1e-4, x2 - x1)
    bh = max(1e-4, y2 - y1)
    return f"{cls_idx} {cx:.9f} {cy:.9f} {bw:.9f} {bh:.9f}\n"


def write_record(
    staging: Path,
    writer: csv.writer,
    filename: str,
    split: str,
    group: str,
    session_id: str,
    source: str,
    license_name: str,
    frame: np.ndarray,
    annotations: list[tuple[str, tuple[float, float, float, float], str]],
) -> None:
    rel_img = Path("images", split, filename)
    rel_lbl = Path("labels", split, Path(filename).with_suffix(".txt").name)
    data = encode_jpg(frame)
    (staging / rel_img).write_bytes(data)

    lines = []
    specimens = set()
    for cls_name, box, spec_id in annotations:
        x1, y1, x2, y2 = box
        if x2 - x1 < 0.012 or y2 - y1 < 0.012:
            continue
        cls_idx = CLASSES.index(cls_name)
        lines.append(xyxy_to_yolo_line(cls_idx, (x1, y1, x2, y2)))
        specimens.add(spec_id)

    if annotations and not lines:
        raise ValueError(f"All annotations clipped out for {filename}")

    (staging / rel_lbl).write_text("".join(lines), encoding="utf-8")
    writer.writerow(
        [
            rel_img.as_posix(),
            split,
            group,
            source,
            license_name,
            session_id,
            json.dumps(sorted(specimens)),
            "",
            "",
        ]
    )


def make_indoor_canvas(rng: np.random.Generator, w: int = 864, h: int = 512) -> np.ndarray:
    style = int(rng.integers(0, 4))
    if style == 0:
        # Bright indoor painted room wall (white / cream / pale gray)
        tone = rng.integers(205, 246, size=3, dtype=np.int16)
    elif style == 1:
        # Medium office / desk slate wall (including dark blue-gray tones)
        tone = rng.integers(46, 115, size=3, dtype=np.int16)
    elif style == 2:
        # Warm wood / beige room tone
        base_b = int(rng.integers(65, 140))
        tone = np.array([base_b, min(245, base_b + 35), min(250, base_b + 72)], dtype=np.int16)
    else:
        tone = rng.integers(115, 200, size=3, dtype=np.int16)

    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    grad = ((yy - h * 0.5) * float(rng.uniform(-0.14, 0.14)) + (xx - w * 0.5) * float(rng.uniform(-0.08, 0.08)))
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    canvas = np.clip(tone.reshape(1, 1, 3) + grad[..., None].astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Optional desk horizon or corner line
    if rng.random() < 0.65:
        hy = int(rng.integers(int(h * 0.48), int(h * 0.82)))
        desk_tone = tuple(int(np.clip(c * rng.uniform(0.65, 0.92), 20, 240)) for c in tone)
        cv2.rectangle(canvas, (0, hy), (w, h), desk_tone, -1)
        cv2.line(canvas, (0, hy), (w, hy), tuple(min(255, c + 18) for c in desk_tone), 2)
    return canvas


def warp_prop_onto(
    canvas: np.ndarray,
    prop: np.ndarray,
    rng: np.random.Generator,
    *,
    cx_frac: float,
    cy_frac: float,
    scale: float,
    max_angle: float = 26.0,
) -> tuple[float, float, float, float] | None:
    ch, cw = canvas.shape[:2]
    ph, pw = prop.shape[:2]
    angle = float(rng.uniform(-max_angle, max_angle))
    mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, scale)
    mat[:, 2] += [cx_frac * cw - pw / 2.0, cy_frac * ch - ph / 2.0]

    warped = cv2.warpAffine(prop, mat, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.full((ph, pw), 255, dtype=np.uint8), mat, (cw, ch), flags=cv2.INTER_NEAREST) > 127
    ys, xs = np.where(mask)
    if xs.size < 64:
        return None
    canvas[mask] = warped[mask]
    return (
        float(xs.min() / cw),
        float(ys.min() / ch),
        float((xs.max() + 1) / cw),
        float((ys.max() + 1) / ch),
    )


def make_id_specimen(rng: np.random.Generator, family: int) -> np.ndarray:
    w, h = 236, 146
    bg_choices = ((222, 232, 240), (234, 240, 234), (216, 226, 236), (238, 236, 228))
    card = np.full((h, w, 3), bg_choices[family % len(bg_choices)], dtype=np.uint8)
    cv2.rectangle(card, (2, 2), (w - 3, h - 3), (38, 48, 62), 2)
    font = FONTS[family % len(FONTS)]

    # Distinct ID card features: header band + photo box (optional on minimal styles) + structured lines
    hdr_colors = ((155, 72, 36), (52, 118, 72), (128, 56, 48), (44, 78, 128))
    if family % 3 != 2:
        cv2.rectangle(card, (8, 8), (w - 9, 30), hdr_colors[family % len(hdr_colors)], -1)
        cv2.putText(card, f"ID SPECIMEN {family:02d}", (14, 24), font, 0.46, (245, 248, 250), 1, cv2.LINE_AA)
        cv2.rectangle(card, (12, 42), (66, 122), (142, 152, 164), -1)
        tx = 76
    else:
        # Minimal pale ID layout (also matches simplified rectangular tabular ID sheets)
        cv2.putText(card, f"IDENTITY {family:02d}", (12, 26), font, 0.52, (32, 38, 50), 1, cv2.LINE_AA)
        tx = 14

    for row_idx, y in enumerate(range(50, h - 12, 18)):
        code = int(rng.integers(1000, 9999))
        cv2.putText(card, f"NO {code} R{row_idx}", (tx, y), font, 0.38, (35, 42, 55), 1, cv2.LINE_AA)
        if rng.random() < 0.6:
            cv2.line(card, (min(w - 18, tx + 92), y - 3), (w - 12, y - 3), (75, 88, 105), 1)
    return card


def make_payment_specimen(rng: np.random.Generator, family: int, portrait: bool = False) -> np.ndarray:
    palettes = (
        (68, 142, 224),
        (178, 108, 38),
        (58, 128, 92),
        (96, 56, 142),
        (46, 54, 68),
        (78, 154, 198),
    )
    base = palettes[family % len(palettes)]
    fg = (242, 246, 250) if sum(base) < 380 else (28, 36, 50)
    font = FONTS[family % len(FONTS)]

    if not portrait:
        w, h = 228, 140
        card = np.full((h, w, 3), base, dtype=np.uint8)
        cv2.rectangle(card, (2, 2), (w - 3, h - 3), (30, 38, 52), 2)
        cv2.rectangle(card, (16, 42), (48, 66), (148, 208, 238), -1)
        cv2.putText(card, f"CARD {family:02d}", (14, 26), font, 0.52, fg, 1, cv2.LINE_AA)
        d1, d2, d3 = (int(rng.integers(1000, 9999)) for _ in range(3))
        cv2.putText(card, f"{d1} {d2} {d3}", (14, 94), font, 0.48, fg, 1, cv2.LINE_AA)
        cv2.putText(card, "EXP 09/30", (14, 122), font, 0.38, fg, 1, cv2.LINE_AA)
    else:
        w, h = 142, 226
        card = np.full((h, w, 3), base, dtype=np.uint8)
        cv2.rectangle(card, (2, 2), (w - 3, h - 3), (30, 38, 52), 2)
        cv2.rectangle(card, (18, 44), (44, 72), (148, 208, 238), -1)
        cv2.putText(card, f"BANK {family:02d}", (14, 28), font, 0.50, fg, 1, cv2.LINE_AA)
        for r_i in range(4):
            grp = int(rng.integers(1000, 9999))
            cv2.putText(card, f"{grp}", (18, 102 + r_i * 26), font, 0.52, fg, 1, cv2.LINE_AA)
        cv2.putText(card, "09/30", (18, 210), font, 0.38, fg, 1, cv2.LINE_AA)
    return card


def make_receipt_specimen(rng: np.random.Generator, family: int) -> np.ndarray:
    w = int(rng.integers(104, 138))
    h = int(rng.integers(186, 256))
    tones = ((236, 240, 244), (222, 230, 238), (244, 244, 240))
    slip = np.full((h, w, 3), tones[family % len(tones)], dtype=np.uint8)
    cv2.rectangle(slip, (2, 2), (w - 3, h - 3), (42, 50, 62), 2)
    font = FONTS[family % len(FONTS)]
    cv2.putText(slip, f"RECEIPT {family:02d}", (10, 24), font, 0.44, (28, 34, 44), 1, cv2.LINE_AA)
    cv2.line(slip, (8, 32), (w - 9, 32), (90, 98, 110), 1)
    for y in range(48, h - 22, 16):
        amt = int(rng.integers(10, 99))
        cv2.putText(slip, f"ROW {amt}", (9, y), font, 0.34, (36, 42, 54), 1, cv2.LINE_AA)
        cv2.line(slip, (min(w - 14, 68), y - 3), (w - 10, y - 3), (78, 88, 104), 1)
    cv2.putText(slip, "TOTAL", (10, h - 8), font, 0.38, (24, 30, 40), 1, cv2.LINE_AA)
    return slip


def make_document_specimen(rng: np.random.Generator, family: int) -> np.ndarray:
    w = int(rng.integers(174, 218))
    h = int(rng.integers(216, 272))
    tones = ((240, 244, 248), (220, 230, 240), (246, 246, 242))
    sheet = np.full((h, w, 3), tones[family % len(tones)], dtype=np.uint8)
    cv2.rectangle(sheet, (2, 2), (w - 3, h - 3), (38, 46, 60), 2)
    font = FONTS[family % len(FONTS)]
    cv2.putText(sheet, f"DOCUMENT {family:02d}", (12, 26), font, 0.48, (26, 32, 44), 1, cv2.LINE_AA)
    for y in range(48, h - 14, 16):
        sec = int(rng.integers(10, 99))
        cv2.putText(sheet, f"CLAUSE {sec} TEXT", (11, y), font, 0.35, (40, 46, 58), 1, cv2.LINE_AA)
        if y % 32 == 0:
            cv2.line(sheet, (112, y - 3), (w - 12, y - 3), (76, 88, 104), 1)
    return sheet


def make_unlabeled_qr_distractor(seed_idx: int, size: int = 118) -> np.ndarray:
    qr = cv2.QRCodeEncoder_create().encode(f"distractor-qr-{seed_idx}")
    qr = cv2.copyMakeBorder(qr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(cv2.resize(qr, (size, size), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def make_hard_negative_frame(rng: np.random.Generator, kind: int) -> np.ndarray:
    w, h = 864, 512
    frame = make_indoor_canvas(rng, w, h)
    mode = kind % 10

    if mode == 0:
        # Carved wooden doors & multi-panel cabinets (1-4 panels, vertical or horizontal)
        dx1 = int(rng.integers(30, 260))
        dx2 = dx1 + int(rng.integers(200, 360))
        wood = (int(rng.integers(45, 95)), int(rng.integers(85, 138)), int(rng.integers(135, 195)))
        cv2.rectangle(frame, (dx1, 0), (min(w - 10, dx2), h - 10), wood, -1)
        n_pan = int(rng.integers(2, 5))
        step_h = (h - 40) // n_pan
        for p_i in range(n_pan):
            py1 = 18 + p_i * step_h
            py2 = py1 + step_h - 14
            cv2.rectangle(frame, (dx1 + 22, py1), (min(w - 32, dx2 - 22), py2), tuple(max(15, c - 24) for c in wood), 3)
            cv2.rectangle(frame, (dx1 + 36, py1 + 12), (min(w - 46, dx2 - 36), py2 - 12), tuple(min(250, c + 20) for c in wood), 2)
    elif mode == 1:
        # Multi-gang wall light switch plates & electrical sockets
        sx = int(rng.integers(220, 560))
        sy = int(rng.integers(140, 320))
        sw = int(rng.integers(86, 148))
        sh = int(rng.integers(58, 96))
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (242, 243, 240), -1)
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (148, 152, 158), 2)
        gangs = int(rng.integers(2, 5))
        gw = max(10, (sw - 24) // gangs - 6)
        for g_i in range(gangs):
            gx = sx + 12 + g_i * (gw + 6)
            cv2.rectangle(frame, (gx, sy + 16), (gx + gw, sy + sh - 16), (140, 145, 150), 1)
    elif mode == 2:
        # Framed geometric / landscape wall art (NO text)
        fx = int(rng.integers(180, 380))
        fy = int(rng.integers(60, 150))
        fw = int(rng.integers(220, 360))
        fh = int(rng.integers(145, 235))
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (48, 64, 88), -1)
        bg = tuple(int(v) for v in rng.integers(120, 235, 3))
        cv2.rectangle(frame, (fx + 14, fy + 14), (fx + fw - 14, fy + fh - 14), bg, -1)
        tri = np.array(
            [[fx + 20, fy + fh - 16], [fx + fw // 2, fy + 46], [fx + fw - 24, fy + fh - 16]],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [tri], (int(rng.integers(50, 140)), int(rng.integers(90, 165)), int(rng.integers(60, 130))))
        cv2.circle(frame, (fx + fw - 55, fy + 52), 18, (95, 195, 242), -1)
    elif mode == 3:
        # Tartan / Plaid / Checkered / Striped shirts on lower torso
        tx1 = int(rng.integers(200, 310))
        tx2 = tx1 + int(rng.integers(280, 420))
        ty1 = int(rng.integers(220, 290))
        shirt = frame[ty1:h, tx1:min(w, tx2)]
        base_c = tuple(int(v) for v in rng.integers(55, 180, 3))
        shirt[:] = base_c
        step = int(rng.integers(18, 34))
        stripe_c = tuple(max(15, c - 45) for c in base_c)
        for y in range(0, shirt.shape[0], step):
            shirt[y : y + 8, :] = stripe_c
        if kind % 2 == 0:
            for x in range(0, shirt.shape[1], step):
                shirt[:, x : x + 8] = tuple(max(10, c - 60) for c in base_c)
    elif mode == 4:
        # Brand-text graphic T-shirt / hoodie torso (1-3 large chest lines)
        tx1 = int(rng.integers(220, 300))
        tx2 = tx1 + 360
        ty1 = 235
        frame[ty1:h, tx1:tx2] = tuple(int(v) for v in rng.integers(32, 95, 3))
        for r_i, word in enumerate(("URBAN WEAR", "ATHLETIC DEPT", "SINCE 1994")[: 1 + (kind % 3)]):
            cv2.putText(frame, word, (tx1 + 58, ty1 + 85 + r_i * 38), FONTS[kind % 3], 0.72, (226, 232, 238), 2)
    elif mode == 5:
        # Decorative 1-2 word wall banner / poster & colored bookshelf spines
        px = int(rng.integers(240, 420))
        py = int(rng.integers(65, 135))
        cv2.rectangle(frame, (px, py), (px + 250, py + 175), (36, 40, 48), -1)
        cv2.putText(frame, "DREAM", (px + 42, py + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (235, 238, 242), 2)
        cv2.putText(frame, "BOLD", (px + 54, py + 135), cv2.FONT_HERSHEY_SIMPLEX, 1.10, (150, 210, 180), 2)
    elif mode == 6:
        # Blank ruled / lined board or blank colored notebook cover (zero characters!)
        bx = int(rng.integers(230, 420))
        by = int(rng.integers(110, 180))
        bw = int(rng.integers(180, 260))
        bh = int(rng.integers(150, 230))
        fill = (190, 198, 212) if kind % 2 == 0 else tuple(int(v) for v in rng.integers(50, 195, 3))
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), fill, -1)
        if kind % 2 == 0:
            for ly in range(by + 18, by + bh - 12, 12):
                cv2.line(frame, (bx + 22, ly), (bx + bw - 22, ly), (125, 138, 156), 1)
    elif mode == 7:
        # Turned-off dark monitor + mechanical keyboard grid
        cv2.rectangle(frame, (240, 75), (620, 295), (26, 29, 34), -1)
        cv2.rectangle(frame, (265, 360), (605, 465), (44, 48, 54), -1)
        for kr in range(4):
            for kc in range(12):
                kx, ky = 276 + kc * 27, 370 + kr * 22
                cv2.rectangle(frame, (kx, ky), (kx + 22, ky + 17), (72, 76, 82), -1)
    elif mode == 8:
        # Window Venetian blinds / AC unit / ceramic wall tile grid
        cv2.rectangle(frame, (250, 55), (610, 360), (208, 222, 234), -1)
        cv2.rectangle(frame, (250, 55), (610, 360), (105, 114, 122), 6)
        for by in range(72, 350, 16):
            cv2.line(frame, (258, by), (602, by), (152, 162, 172), 2)
    else:
        # Unlabeled standalone QR code on wall/desk (teaches YOLO NOT to label QR codes as cards/docs!)
        qr = make_unlabeled_qr_distractor(kind, int(rng.integers(78, 148)))
        warp_prop_onto(frame, qr, rng, cx_frac=float(rng.uniform(0.25, 0.75)), cy_frac=float(rng.uniform(0.25, 0.75)), scale=1.0, max_angle=25.0)

    return frame


def apply_camera_condition(frame: np.ndarray, rng: np.random.Generator, condition: str) -> np.ndarray:
    out = frame
    if condition == "low_light":
        out = np.clip(out.astype(np.float32) * float(rng.uniform(0.38, 0.56)), 0, 255).astype(np.uint8)
    elif condition == "glare":
        overlay = out.copy()
        gx = int(rng.integers(120, out.shape[1] - 120))
        gy = int(rng.integers(80, out.shape[0] - 80))
        cv2.circle(overlay, (gx, gy), int(rng.integers(75, 145)), (252, 252, 252), -1)
        out = cv2.addWeighted(overlay, 0.34, out, 0.66, 0)
    elif condition == "motion":
        k = 7
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)
    return out


def build() -> int:
    if not BASE_DATASET.is_dir():
        raise FileNotFoundError(f"Missing base audited dataset: {BASE_DATASET}")
    if TARGET_DATASET.exists():
        shutil.rmtree(TARGET_DATASET)

    with TemporaryDirectory(dir=TARGET_DATASET.parent) as tmp:
        staging = Path(tmp) / "privacy-v2-semantic"
        for split in SPLITS:
            for sub in ("images", "labels"):
                (staging / sub / split).mkdir(parents=True)
        (staging / "classes.json").write_text(json.dumps(CLASSES) + "\n", encoding="utf-8")

        # 1. Copy all audited base samples (id_card=0, credit_card=1, cell phone=2 map identically!)
        with (BASE_DATASET / "manifest.csv").open(encoding="utf-8-sig", newline="") as src_f, (
            staging / "manifest.csv"
        ).open("w", encoding="utf-8", newline="") as dst_f:
            reader = csv.DictReader(src_f)
            writer = csv.writer(dst_f)
            writer.writerow(FIELDS)

            train_phone_crops: list[tuple[np.ndarray, dict]] = []
            for row in reader:
                split = row["split"].strip()
                rel_img = Path(row["image"])
                rel_lbl = Path("labels", split, rel_img.with_suffix(".txt").name)
                shutil.copy2(BASE_DATASET / rel_img, staging / rel_img)
                shutil.copy2(BASE_DATASET / rel_lbl, staging / rel_lbl)
                writer.writerow([row.get(col, "") for col in FIELDS])

                if split == "train":
                    lbl_lines = (BASE_DATASET / rel_lbl).read_text(encoding="utf-8").splitlines()
                    for line in lbl_lines:
                        parts = line.split()
                        if len(parts) == 5 and int(parts[0]) == 2:
                            img_bgr = cv2.imread(str(BASE_DATASET / rel_img))
                            if img_bgr is not None:
                                ih, iw = img_bgr.shape[:2]
                                _, cx, cy, bw, bh = map(float, parts)
                                x0, x1 = max(0, round((cx - bw / 2) * iw)), min(iw, round((cx + bw / 2) * iw))
                                y0, y1 = max(0, round((cy - bh / 2) * ih)), min(ih, round((cy + bh / 2) * ih))
                                if min(x1 - x0, y1 - y0) >= 28:
                                    train_phone_crops.append((img_bgr[y0:y1, x0:x1].copy(), row))

            # 2. Generate split-isolated single-item & multi-item scenes across all 5 classes
            split_specs = (
                ("train", 700_000, range(0, 12), 140, 85),
                ("val", 810_000, range(20, 24), 18, 10),
                ("test", 920_000, range(30, 34), 18, 10),
            )
            conditions = ("clean", "oblique", "low_light", "glare", "motion", "small")

            for split, seed_base, families, n_single, n_multi in split_specs:
                fam_list = list(families)

                # 2a. Single-prop & portrait-card & edge-clipped scenes for receipt, document, id_card, credit_card
                for cls_name in ("receipt", "document", "id_card", "credit_card"):
                    count = n_single if cls_name in ("receipt", "document") else max(12, n_single // 2)
                    for idx in range(count):
                        rng = np.random.default_rng(seed_base + CLASSES.index(cls_name) * 10_000 + idx)
                        fam = fam_list[idx % len(fam_list)]
                        cond = conditions[idx % len(conditions)]
                        canvas = make_indoor_canvas(rng)

                        if cls_name == "id_card":
                            prop = make_id_specimen(rng, fam)
                        elif cls_name == "credit_card":
                            prop = make_payment_specimen(rng, fam, portrait=(idx % 3 == 1))
                        elif cls_name == "receipt":
                            prop = make_receipt_specimen(rng, fam)
                        else:
                            prop = make_document_specimen(rng, fam)

                        scale = float(rng.uniform(0.40, 0.54)) if cond == "small" else float(rng.uniform(0.75, 1.35))
                        max_ang = 30.0 if cond == "oblique" else 12.0
                        # Include 1-edge entering/clipped positions 18% of the time
                        if idx % 6 == 5 and cond != "small":
                            cx_f = float(rng.choice([0.09, 0.91]))
                            cy_f = float(rng.uniform(0.25, 0.75))
                        else:
                            cx_f = float(rng.uniform(0.22, 0.78))
                            cy_f = float(rng.uniform(0.24, 0.76))

                        box = warp_prop_onto(canvas, prop, rng, cx_frac=cx_f, cy_frac=cy_f, scale=scale, max_angle=max_ang)
                        if box is None:
                            continue
                        canvas = apply_camera_condition(canvas, rng, cond)
                        grp = f"v2-{cls_name.replace(' ', '_')}-{split}-fam{fam:02d}"
                        write_record(
                            staging,
                            writer,
                            f"{grp}-{idx:03d}.jpg",
                            split,
                            grp,
                            grp,
                            "Procedural multi-condition privacy prop (no personal data)",
                            "Local project training fixture",
                            canvas,
                            [(cls_name, box, grp)],
                        )

                # 2b. Multi-object scenes (id_card + credit_card + receipt + document + unlabeled QR distractor!)
                slots = ((0.18, 0.30), (0.44, 0.28), (0.83, 0.44), (0.48, 0.72))
                for idx in range(n_multi):
                    rng = np.random.default_rng(seed_base + 70_000 + idx)
                    fam = fam_list[idx % len(fam_list)]
                    cond = conditions[idx % len(conditions)]
                    canvas = make_indoor_canvas(rng)
                    scale = float(rng.uniform(0.40, 0.50)) if cond == "small" else float(rng.uniform(0.78, 0.98))
                    max_ang = 24.0 if cond == "oblique" else 8.0

                    # Place unlabeled QR distractor so YOLO ignores QR codes
                    qr_dist = make_unlabeled_qr_distractor(seed_base + idx, round(124 * scale))
                    warp_prop_onto(canvas, qr_dist, rng, cx_frac=0.65, cy_frac=0.28, scale=1.0, max_angle=max_ang)

                    props = (
                        ("id_card", make_id_specimen(rng, fam)),
                        ("credit_card", make_payment_specimen(rng, fam, portrait=(idx % 4 == 3))),
                        ("receipt", make_receipt_specimen(rng, fam)),
                        ("document", make_document_specimen(rng, fam)),
                    )
                    annots = []
                    grp = f"v2-multi-{split}-fam{fam:02d}"
                    for (cls_name, prop), (sx_f, sy_f) in zip(props, slots, strict=True):
                        jx = sx_f + float(rng.uniform(-0.03, 0.03))
                        jy = sy_f + float(rng.uniform(-0.03, 0.03))
                        box = warp_prop_onto(canvas, prop, rng, cx_frac=jx, cy_frac=jy, scale=scale, max_angle=max_ang)
                        if box is not None:
                            annots.append((cls_name, box, f"{grp}-{cls_name}"))
                    if not annots:
                        continue
                    canvas = apply_camera_condition(canvas, rng, cond)
                    write_record(
                        staging,
                        writer,
                        f"{grp}-{idx:03d}.jpg",
                        split,
                        grp,
                        grp,
                        "Multi-prop camera scene with QR distractor (no personal data)",
                        "Local project training fixture",
                        canvas,
                        annots,
                    )

            # 3. Additional composited real phone crops on indoor walls/desks (train only)
            if train_phone_crops:
                for idx in range(55):
                    rng = np.random.default_rng(780_000 + idx)
                    crop, origin = train_phone_crops[idx % len(train_phone_crops)]
                    canvas = make_indoor_canvas(rng)
                    scale = float(rng.uniform(115, 290)) / max(crop.shape[:2])
                    box = warp_prop_onto(
                        canvas,
                        crop,
                        rng,
                        cx_frac=float(rng.uniform(0.22, 0.78)),
                        cy_frac=float(rng.uniform(0.24, 0.76)),
                        scale=scale,
                        max_angle=35.0,
                    )
                    if box is None:
                        continue
                    write_record(
                        staging,
                        writer,
                        f"v2-phone-aug-{idx:03d}.jpg",
                        "train",
                        origin["group"],
                        origin["session_id"],
                        origin["source"],
                        origin["license"],
                        canvas,
                        [("cell phone", box, origin["group"])],
                    )

            # 4. 210 diverse indoor/clothing/switch/painting/poster/QR Hard Negatives (train only, empty labels)
            for idx in range(210):
                rng = np.random.default_rng(950_000 + idx * 17)
                neg_frame = make_hard_negative_frame(rng, idx)
                write_record(
                    staging,
                    writer,
                    f"v2-hardneg-{idx:03d}.jpg",
                    "train",
                    "v2-indoor-hard-negatives-train",
                    "v2-indoor-hard-negatives-train",
                    "Procedural indoor room, furniture, clothing and QR hard negatives",
                    "Local project training fixture",
                    neg_frame,
                    [],
                )

        _, _, audit = read_dataset(staging)
        (staging / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        staging.rename(TARGET_DATASET)

    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
