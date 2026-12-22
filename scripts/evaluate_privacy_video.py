"""Generate synthetic validation clips or score opaque coverage on labeled local video."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent))

from privacy_shield.bootstrap import build_pipeline  # noqa: E402
from privacy_shield.privacy.temporal_smoothing import calculate_iou  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402

from scripts.prepare_webcam_dataset import validate_clip_splits  # noqa: E402

WIDTH, HEIGHT, FPS = 960, 540, 15
PROPS = ("id_card", "credit_card", "qr_code", "receipt", "document")
CASES = ("clean", "oblique", "low_light", "glare", "motion", "small", "mixed_qr", "negative")


def make_prop(name, variant):
    if name == "qr_code":
        qr = cv2.QRCodeEncoder_create().encode(f"PSC synthetic quality fixture {variant}")
        qr = cv2.copyMakeBorder(qr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        return cv2.cvtColor(cv2.resize(qr, (132, 132), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    sizes = {"id_card": (208, 126), "credit_card": (198, 120), "receipt": (102, 181), "document": (181, 221)}
    width, height = sizes[name]
    color = (80, 144, 228) if name == "credit_card" else (215, 228, 238)
    patch = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.rectangle(patch, (2, 2), (width - 3, height - 3), (36, 45, 62), 2)
    cv2.putText(patch, "TEST ONLY", (9, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (31, 39, 54), 1, cv2.LINE_AA)
    for y in range(48, height - 11, 15):
        line = f"ITEM {variant + 1} {y // 5:02d}"
        cv2.putText(patch, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (44, 49, 65), 1, cv2.LINE_AA)
        cv2.line(patch, (91, y - 3), (width - 10, y - 3), (74, 87, 104), 1)
    return patch


def synthetic_frame(case, variant, step, props):
    frame = np.full((HEIGHT, WIDTH, 3), (56 + variant * 12, 67, 83), dtype=np.uint8)
    cv2.rectangle(frame, (0, 299), (WIDTH, HEIGHT), (53, 58, 73), cv2.FILLED)
    cv2.line(frame, (0, 297), (WIDTH, 297), (73, 81, 94), 2)
    cv2.circle(frame, (923, 70), 16, (109, 121, 132), 2)
    if case == "negative":
        cv2.rectangle(frame, (300, 172), (540, 362), (182, 190, 207), cv2.FILLED)
        for y in range(190, 350, 12):
            cv2.line(frame, (330, y), (510, y), (122, 136, 155), 1)
        return frame, []

    positions = [(155, 163), (380, 152), (620, 152), (825, 235), (453, 389)]
    labels = []
    for index, (name, patch) in enumerate(zip(PROPS, props, strict=True)):
        x, y = positions[index]
        x += (variant * 2 - 1) * 13 + 9 * np.sin((step + index) / 5)
        y += 11 * np.cos((step + index) / 4)
        ph, pw = patch.shape[:2]
        scale = 0.44 if case == "small" else 0.87 + variant * 0.07
        angle = 19 + 3 * np.sin(step / 4) if case == "oblique" else 2 * np.sin(step / 4)
        matrix = cv2.getRotationMatrix2D((pw / 2, ph / 2), float(angle), scale)
        matrix[:, 2] += [x - pw / 2, y - ph / 2]
        polygon = cv2.transform(np.float32([[(0, 0), (pw, 0), (pw, ph), (0, ph)]]), matrix)[0]
        left, top = np.floor(polygon.min(axis=0)).astype(int)
        right, bottom = np.ceil(polygon.max(axis=0)).astype(int)
        matrix[:, 2] -= [left, top]
        target = (right - left, bottom - top)
        prop_image = cv2.warpAffine(patch, matrix, target)
        opaque = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), matrix, target) > 127
        frame[top:bottom, left:right][opaque] = prop_image[opaque]
        labels.append({
            "track_id": name, "class": name,
            "box": [left / WIDTH, top / HEIGHT, right / WIDTH, bottom / HEIGHT],
        })
        if name != "qr_code":
            # First printed line in make_prop, including its fictitious digits.
            (tw, th), baseline = cv2.getTextSize(
                f"ITEM {variant + 1} 09", cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1,
            )
            corners = np.float32([[(9, 47 - th), (11 + tw, 47 - th),
                                   (11 + tw, 49 + baseline), (9, 49 + baseline)]])
            points = cv2.transform(corners, matrix)[0] + (left, top)
            labels[-1]["sensitive_polygon"] = (points / (WIDTH, HEIGHT)).tolist()
    if case == "mixed_qr":
        size = 70 if variant == 0 else 94
        second = cv2.resize(make_prop("qr_code", variant + 100), (size, size), interpolation=cv2.INTER_NEAREST)
        if variant == 0:
            second = cv2.GaussianBlur(second, (3, 3), 0.65)
        else:
            second = cv2.convertScaleAbs(second, alpha=0.56, beta=50)
        shift = step % 24
        left, top = 190 + shift, 387 - shift
        right, bottom = left + size, top + size
        frame[top:bottom, left:right] = second
        labels.append({
            "track_id": "qr_secondary", "class": "qr_code",
            "box": [left / WIDTH, top / HEIGHT, right / WIDTH, bottom / HEIGHT],
        })
    elif case == "low_light":
        frame = np.maximum(np.rint(frame * 0.35), 12).astype(np.uint8)
    elif case == "glare":
        reflected = frame.copy()
        cv2.ellipse(reflected, (380 + step * 4, 157), (38, 14), 25, 0, 360, (255, 255, 255), cv2.FILLED)
        frame = cv2.addWeighted(reflected, 0.82, frame, 0.18, 0)
    elif case == "motion":
        frame = cv2.blur(frame, (11, 3))
    return frame, labels


def generate(folder, frames):
    folder.mkdir(parents=True, exist_ok=False)
    clips = []
    for case in CASES:
        for variant in range(2):
            clip_name = f"{case}-{variant + 1}"
            media = f"{clip_name}.avi"
            props = [make_prop(name, variant) for name in PROPS]
            writer = cv2.VideoWriter(str(folder / media), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError("OpenCV could not start the AVI writer")
            annotations = []
            try:
                for step in range(frames):
                    frame, labels = synthetic_frame(case, variant, step, props)
                    writer.write(frame)
                    annotations.append(labels)
            finally:
                writer.release()
            clips.append({
                "id": clip_name, "file": media, "slice": case,
                "source": "Project-generated shapes, text and fictitious QR codes",
                "permission": "Project fixtures for local validation",
                "frames": annotations,
            })
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"schema": 1, "kind": "synthetic", "clips": clips}, indent=2), encoding="utf-8")
    return manifest


def box_pixels(box, width, height, *, margin=0):
    x1, y1, x2, y2 = map(float, box)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"Invalid normalized box: {box}")
    mx, my = margin * (x2 - x1), margin * (y2 - y1)
    return (
        slice(max(0, round((y1 - my) * height)), min(height, round((y2 + my) * height))),
        slice(max(0, round((x1 - mx) * width)), min(width, round((x2 + mx) * width))),
    )


def coverage_record():
    return {"instances": 0, "below_coverage_threshold": 0, "longest_exposure_frames": 0}


def field_is_covered(opaque, polygon):
    points = np.asarray(polygon, dtype=float)
    if points.shape != (4, 2) or not np.all((points >= 0) & (points <= 1)):
        raise ValueError("Sensitive fields require four normalized corners")
    height, width = opaque.shape
    pixels = np.rint(points * (width, height)).astype(np.int32)
    pixels = np.clip(pixels, (0, 0), (width - 1, height - 1)).astype(np.int32)
    if not cv2.isContourConvex(pixels) or cv2.contourArea(pixels) <= 0:
        raise ValueError("Sensitive field polygon must be convex with positive area")
    x, y, w, h = cv2.boundingRect(pixels)
    field = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(field, pixels - np.int32([x, y]), 1)
    return bool(opaque[y:y+h, x:x+w][field.astype(bool)].all())


def opaque_regions(masker, output, detections):
    # Blur and mosaic keep this probe white. A solid mask turns its region black.
    probe = masker.apply_masks(np.full_like(output, 255), detections)
    return np.all(probe == 0, axis=2) & np.all(output == 0, axis=2)


def load_quality_policy(path):
    policy = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(policy, dict) or policy.get("schema") != 2:
        raise ValueError("Expected a version-2 quality policy with mask spill limits")
    coverage = policy.get("min_coverage")
    if type(coverage) not in (float, int) or not 0 < coverage <= 1:
        raise ValueError("Quality policy min_coverage must be in (0, 1]")
    required_classes = policy.get("min_class_instances")
    if not isinstance(required_classes, dict) or not {"credit_card", "qr_code"} <= required_classes.keys():
        raise ValueError("Quality policy must require credit_card and qr_code samples")
    required_fields = policy.get("min_sensitive_field_instances", {})
    if not isinstance(required_fields, dict) or not required_fields.keys() <= required_classes.keys():
        raise ValueError("Sensitive field requirements must reference required classes")
    counts = [*required_classes.values(), *required_fields.values(), policy.get("min_readable_qr"),
              policy.get("min_negative_frames")]
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("Quality policy sample minimums must be positive integers")
    p95 = policy.get("max_unlabelled_mask_percentage_p95")
    maximum = policy.get("max_unlabelled_mask_percentage")
    if type(p95) not in (float, int) or type(maximum) not in (float, int) or not 0 <= p95 <= maximum <= 100:
        raise ValueError("Quality policy mask spill limits must satisfy 0 <= p95 <= maximum <= 100")
    return policy


def quality_gate(report, policy):
    checks = []

    def add(metric, actual, limit, *, minimum=False):
        passed = actual >= limit if minimum else actual <= limit
        checks.append({"metric": metric, "actual": actual, "minimum" if minimum else "maximum": limit, "passed": passed})

    add("pipeline_errors", report["pipeline_errors"], 0)
    for name, sample_minimum in policy["min_class_instances"].items():
        result = report["results_by_class"].get(name, coverage_record())
        add(f"{name}.instances", result["instances"], sample_minimum, minimum=True)
        add(f"{name}.below_coverage_threshold", result["below_coverage_threshold"], 0)
    for name, sample_minimum in policy.get("min_sensitive_field_instances", {}).items():
        field = report.get("sensitive_fields_by_class", {}).get(name, {})
        add(f"{name}.field_instances", field.get("instances", 0), sample_minimum, minimum=True)
        add(f"{name}.field_incomplete", field.get("incompletely_covered", 0), 0)
    add("qr_initially_readable", report["qr_initially_readable"], policy["min_readable_qr"], minimum=True)
    add("qr_still_readable", report["qr_still_readable"], 0)
    add("negative_frames", report["negative_frames"], policy["min_negative_frames"], minimum=True)
    add("negative_frames_with_mask", report["negative_frames_with_mask"], 0)
    add("unlabelled_mask_percentage_p95", report["unlabelled_mask_percentage_p95"],
        policy["max_unlabelled_mask_percentage_p95"])
    add("unlabelled_mask_percentage_max", report["unlabelled_mask_percentage_max"],
        policy["max_unlabelled_mask_percentage"])
    return {"status": "passed" if all(check["passed"] for check in checks) else "failed", "policy": policy, "checks": checks}


def record_card_frame(events, latest, clip, track, name, index, covered):
    event = latest.get(track)
    if event is None or event["last_frame"] + 1 != index:
        event = {
            "clip": clip, "track": track, "class": name, "first_frame": index,
            "last_frame": index, "incomplete_frames": [], "unscored_frames": 0,
        }
        latest[track] = event
        events.append(event)
    elif event["class"] != name:
        raise ValueError(f"{clip}: track {track} changed class at frame {index}")
    event["last_frame"] = index
    if covered is None:
        event["unscored_frames"] += 1
    elif not covered:
        event["incomplete_frames"].append(index)


def overlapping_boxes(target, detections):
    matches = []
    for name, box in detections:
        overlap = calculate_iou(target, box)
        if overlap > 0:
            matches.append({"class": name, "box": list(map(int, box)), "iou": float(overlap)})
    return sorted(matches, key=lambda match: match["iou"], reverse=True)


def assess(manifest, config, threshold, review_dir=None, split=None):
    raw = manifest.read_bytes()
    dataset = json.loads(raw)
    if dataset.get("schema") != 1 or not dataset.get("clips"):
        raise ValueError("Expected a version-1 manifest with at least one clip")
    if split is not None and dataset.get("kind") != "webcam":
        raise ValueError("Split evaluation requires a webcam manifest.")
    if split is not None:
        validate_clip_splits(dataset["clips"])
    clips = [clip for clip in dataset["clips"] if split is None or clip.get("split") == split]
    if not clips:
        raise ValueError(f"No clips for split {split}")
    reserved = set()
    if split == "test":
        reserved_path = APP.parent / "packaging/card-regression-videos.json"
        reserved = set(json.loads(reserved_path.read_text(encoding="utf-8")).values())
    root = manifest.resolve().parent
    digest = hashlib.sha256(raw)
    pipeline = build_pipeline(config)
    raw_boxes = []
    detect = pipeline.detector.detect

    def observe_detection(frame, selected_classes=None, **kwargs):
        objects = detect(frame, selected_classes=selected_classes, **kwargs)
        raw_boxes.extend((obj["class_name"], tuple(obj["bbox"])) for obj in objects)
        return objects

    pipeline.detector.detect = observe_detection
    pipeline.mask_owner_face = pipeline.mask_strangers_face = True
    classes = sorted(pipeline.detector.supported_class_names & config.get("model.class_mask_presets").keys())
    by_class = defaultdict(coverage_record)
    by_slice = defaultdict(coverage_record)
    fields = defaultdict(lambda: {"instances": 0, "incompletely_covered": 0})
    presentations = []
    false_pixels, timings = [], []
    failed_frames = 0
    negative_frames = negative_frames_with_mask = 0
    qr_reader = cv2.QRCodeDetector()
    qr_initially_readable = qr_still_readable = 0
    seen_clips = set()
    seen_media = set()
    for clip in clips:
        media = (root / clip["file"]).resolve()
        if not clip["source"].strip() or not clip["permission"].strip():
            raise ValueError("Every clip requires source and permission")
        if clip["id"] in seen_clips or not media.is_relative_to(root) or not clip["frames"]:
            raise ValueError(f"Invalid clip identity, path or annotations: {clip['id']}")
        seen_clips.add(clip["id"])
        if any(not isinstance(labels, list) for labels in clip["frames"]):
            raise ValueError(f"{clip['id']}: every evaluation frame must be reviewed")
        with media.open("rb") as sample:
            file_digest = hashlib.file_digest(sample, "sha256")
        media_hash = file_digest.hexdigest()
        if media_hash in reserved or media_hash in seen_media:
            raise ValueError(f"{clip['id']}: reserved or duplicate evaluation clip")
        if clip.get("video_sha256", media_hash) != media_hash:
            raise ValueError(f"{clip['id']}: annotations refer to a different video")
        if split == "test" and clip.get("video_sha256") != media_hash:
            raise ValueError(f"{clip['id']}: test clip requires a verified video hash")
        seen_media.add(media_hash)
        digest.update(file_digest.digest())
        camera = cv2.VideoCapture(str(media))
        pipeline.reset_tracking()
        streaks = {}
        latest = {}
        try:
            for index, labels in enumerate(clip["frames"]):
                ok, frame = camera.read()
                if not ok:
                    raise ValueError(f"{clip['id']}: missing frame {index}")
                raw_boxes.clear()
                started = time.perf_counter()
                output, metrics = pipeline.process_frame(frame, classes)
                timings.append((time.perf_counter() - started) * 1000)
                if metrics["state"] != "protected":
                    failed_frames += 1
                height, width = frame.shape[:2]
                opaque = opaque_regions(pipeline.masker, output, metrics["detections"])
                allowed = np.zeros((height, width), dtype=bool)
                current = {}
                review_frame = False
                for label in labels:
                    name, track = label["class"], label["track_id"]
                    if not name or not track or track in current:
                        raise ValueError(f"{clip['id']}: invalid or duplicate track in frame {index}")
                    region = box_pixels(label["box"], width, height)
                    mask = opaque[region]
                    if mask.size == 0:
                        raise ValueError(f"{clip['id']}: empty label region in frame {index}")
                    covered = None
                    if "sensitive_polygon" in label:
                        field = fields[name]
                        field["instances"] += 1
                        covered = field_is_covered(opaque, label["sensitive_polygon"])
                        field["incompletely_covered"] += int(not covered or metrics["state"] != "protected")
                    if name in {"id_card", "credit_card"}:
                        scored = covered if metrics["state"] == "protected" else None
                        record_card_frame(presentations, latest, clip["id"], track, name, index, scored)
                        if scored is False:
                            rows, cols = region
                            target = (cols.start, rows.start, cols.stop, rows.stop)
                            final_boxes = ((d["class_name"], d["bbox"]) for d in metrics["detections"])
                            latest[track].setdefault("gap_evidence", []).append({
                                "frame": index, "target_box": target,
                                "raw_overlaps": overlapping_boxes(target, raw_boxes),
                                "final_overlaps": overlapping_boxes(target, final_boxes),
                                "opaque_fraction_of_card_box": float(mask.mean()),
                            })
                        review_frame |= scored is not True
                    # A fail-closed screen and semantic coverage are separate scores.
                    missed = metrics["state"] != "protected" or float(mask.mean()) < threshold
                    current[track] = (streaks.get(track, 0) + 1) if missed else 0
                    allowed[box_pixels(label["box"], width, height, margin=0.2)] = True
                    for bucket in (by_class[name], by_slice[f"{clip['slice']}/{name}"]):
                        bucket["instances"] += 1
                        bucket["below_coverage_threshold"] += int(missed)
                        bucket["longest_exposure_frames"] = max(bucket["longest_exposure_frames"], current[track])
                    if name == "qr_code":
                        before = qr_reader.detectAndDecode(frame[region])[0]
                        if before:
                            qr_initially_readable += 1
                            qr_still_readable += int(qr_reader.detectAndDecode(output[region])[0] == before)
                if review_dir is not None and review_frame:
                    path = review_dir / f"clip-{len(seen_clips):04d}-frame-{index:06d}.png"
                    if not cv2.imwrite(str(path), output):
                        raise OSError(f"Could not write review frame {path}")
                streaks = current
                unexpected = opaque & ~allowed
                false_pixels.append(float(unexpected.mean()))
                if not labels:
                    negative_frames += 1
                    negative_frames_with_mask += int(unexpected.any())
            if camera.read()[0]:
                raise ValueError(f"{clip['id']}: clip has frames without annotations")
        finally:
            camera.release()
    return {
        "dataset_kind": dataset["kind"],
        "dataset_split": split,
        "dataset_sha256": digest.hexdigest(),
        "model": Path(pipeline.detector.model_path).name,
        "engine": pipeline.detector.engine,
        "qr_backend": pipeline.detector.qr_backend,
        "enabled_classes": classes,
        "coverage_method": "applied_solid_masks_verified_in_output",
        "coverage_threshold": threshold,
        "clips": len(seen_clips),
        "frames": len(timings),
        "pipeline_errors": failed_frames,
        "pipeline_p95_ms": round(float(np.percentile(timings, 95)), 2),
        "unlabelled_mask_percentage_p95": round(float(np.percentile(false_pixels, 95) * 100), 3),
        "unlabelled_mask_percentage_max": round(max(false_pixels) * 100, 3),
        "negative_frames": negative_frames,
        "negative_frames_with_mask": negative_frames_with_mask,
        "qr_initially_readable": qr_initially_readable,
        "qr_still_readable": qr_still_readable,
        "results_by_class": dict(by_class),
        "sensitive_fields_by_class": dict(fields),
        "card_presentations": presentations,
        "card_presentation_counts": {
            "total": len(presentations),
            "with_incomplete_field": sum(bool(e["incomplete_frames"]) for e in presentations),
            "unscored_only_or_partial_without_observed_gap": sum(
                e["unscored_frames"] > 0 and not e["incomplete_frames"] for e in presentations
            ),
            "fully_covered_all_frames": sum(
                not e["unscored_frames"] and not e["incomplete_frames"] for e in presentations
            ),
        },
        "results_by_slice": dict(by_slice),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--generate", type=Path, help="Create synthetic AVI fixtures in a new directory")
    inputs.add_argument("--manifest", type=Path, help="Evaluate labeled local video")
    parser.add_argument("--fixture-frames", type=int, default=20)
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument("--min-coverage", type=float, help="Diagnostic coverage threshold (default 0.98)")
    parser.add_argument("--quality-gate", type=Path, help="Evaluate a quality policy and exit 1 if any check fails")
    parser.add_argument("--qr-backend", choices=("zxing", "opencv"), help="Override the configured QR detector")
    parser.add_argument("--qr-candidate", dest="qr_backend", action="store_const", const="zxing", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review-dir", type=Path, help="Save processed frames with incomplete or unscored card fields in a new local directory")
    parser.add_argument("--split", choices=("val", "test"), help="Evaluate only the requested reviewed webcam split")
    args = parser.parse_args()
    if args.fixture_frames < 1 or (args.min_coverage is not None and not 0 < args.min_coverage <= 1):
        parser.error("Specify a positive frame count and coverage in (0, 1]")
    if args.quality_gate and (args.generate or args.min_coverage is not None):
        parser.error("--quality-gate requires --manifest and uses the coverage threshold in its policy")
    if args.generate is not None:
        if args.review_dir or args.split:
            parser.error("--review-dir and --split require --manifest")
        print(generate(args.generate, args.fixture_frames))
        return 0
    policy = None
    threshold = args.min_coverage if args.min_coverage is not None else 0.98
    if args.quality_gate:
        try:
            policy = load_quality_policy(args.quality_gate)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        threshold = policy["min_coverage"]
    with TemporaryDirectory() as scratch:
        config = ConfigLoader(args.config)
        config.set("face_recognition.template_path", str(Path(scratch) / "unused-face.npy"))
        if args.qr_backend:
            config.set("model.qr_backend", args.qr_backend)
        options = {}
        if args.split:
            options["split"] = args.split
        if args.review_dir:
            args.review_dir.mkdir(parents=True, exist_ok=False)
            options["review_dir"] = args.review_dir
        report = assess(args.manifest, config, threshold, **options)
    failed = report["pipeline_errors"] != 0
    if policy is not None:
        report["quality_gate"] = quality_gate(report, policy)
        failed = report["quality_gate"]["status"] == "failed"
    content = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print(content, end="")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
