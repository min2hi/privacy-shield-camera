"""Screen manually reviewed webcam frames without claiming full-video coverage."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_card_rules import APP, ConfigLoader, build_pipeline, opaque_regions  # noqa: E402
from scripts.evaluate_privacy_video import box_pixels, overlapping_boxes  # noqa: E402


def measure(manifest_path, config_path, modes, continuous=False):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "sampled_webcam_review":
        raise ValueError("Expected a sampled webcam review manifest")
    preview_w, preview_h = manifest["preview_size"]
    root = manifest_path.resolve().parent
    reports = []
    with TemporaryDirectory() as scratch:
        for mode in modes:
            config = ConfigLoader(config_path)
            config.set("face_recognition.template_path", str(Path(scratch) / "unused.npy"))
            preset = config.get("privacy_presets.high" if mode.startswith("high") else "privacy_presets.medium")
            for key, value in preset.items():
                config.set("privacy." + key, value)
            pipeline = build_pipeline(config)
            engine = getattr(pipeline.detector, "engine", None)
            providers = (pipeline.detector.model.session.get_providers() if engine == "onnxruntime" else [])
            raw_boxes = []
            detect = pipeline.detector.detect

            def observe(frame, selected_classes=None, detect=detect, raw_boxes=raw_boxes, **kwargs):
                detections = detect(frame, selected_classes=selected_classes, **kwargs)
                raw_boxes.extend((item["class_name"], item["bbox"]) for item in detections)
                return detections

            pipeline.detector.detect = observe
            all_rules = sorted(pipeline.detector.supported_class_names & config.get("model.class_mask_presets").keys())
            for clip in manifest["clips"]:
                video = (root / clip["file"]).resolve()
                if not video.is_relative_to(root):
                    raise ValueError("Video path escapes the review folder")
                with video.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != clip["video_sha256"]:
                    raise ValueError("Video hash does not match the reviewed labels")
                samples = dict(clip["samples"])
                if len(samples) != len(clip["samples"]) or not samples:
                    raise ValueError("Require unique sampled frame indices")
                name = clip["class"]
                if name not in all_rules:
                    raise ValueError(f"Unavailable rule: {name}")
                target_only = mode == "high_target"
                pipeline.mask_owner_face = pipeline.mask_strangers_face = not target_only
                selected = [name] if target_only else all_rules
                camera = cv2.VideoCapture(str(video))
                rows = []
                frame_index = 0
                processing_seconds = 0.0
                processed_frames = 0
                pipeline.reset_tracking()
                try:
                    while True:
                        ok, frame = camera.read()
                        if not ok:
                            break
                        if continuous or frame_index in samples:
                            if not continuous:
                                pipeline.reset_tracking()
                            started = time.perf_counter()
                            raw_boxes.clear()
                            output, metrics = pipeline.process_frame(frame, selected)
                            processing_seconds += time.perf_counter() - started
                            processed_frames += 1
                            if metrics["state"] != "protected":
                                raise RuntimeError(f"{clip['file']}: pipeline error at {frame_index}")
                        if frame_index in samples:
                            mask = opaque_regions(pipeline.masker, output, metrics["detections"])
                            box = samples[frame_index]
                            fraction = None
                            evidence = {}
                            if box is not None:
                                normalized = [v / dim for v, dim in zip(box, (preview_w, preview_h) * 2, strict=True)]
                                height, width = frame.shape[:2]
                                region_slices = box_pixels(normalized, width, height)
                                region = mask[region_slices]
                                if not region.size:
                                    raise ValueError("Empty reviewed bounding box")
                                fraction = float(region.mean())
                                if fraction < 1:
                                    ys, xs = region_slices
                                    target = (xs.start, ys.start, xs.stop, ys.stop)
                                    final = ((item["class_name"], item["bbox"]) for item in metrics["detections"])
                                    evidence = {"raw_overlaps": overlapping_boxes(target, raw_boxes),
                                                "final_overlaps": overlapping_boxes(target, final)}
                            rows.append({"frame": frame_index, "coverage": fraction,
                                         "masked_frame_fraction": float(mask.mean()), **evidence})
                        frame_index += 1
                finally:
                    camera.release()
                if {row["frame"] for row in rows} != samples.keys():
                    raise ValueError("Not all reviewed frames could be read")
                positive = [row for row in rows if row["coverage"] is not None]
                negative = [row for row in rows if row["coverage"] is None]
                reports.append({"class": name, "video_sha256": digest, "mode": mode,
                                "onnx_providers": providers,
                                "decoded_frames": frame_index, "reviewed_frames": len(rows),
                                "unreviewed_frames": frame_index - len(rows),
                                "positive_samples": len(positive),
                                "fully_covered": sum(row["coverage"] == 1 for row in positive),
                                "uncovered": sum(row["coverage"] == 0 for row in positive),
                                "negative_samples": len(negative),
                                "negative_samples_with_mask": sum(row["masked_frame_fraction"] > 0 for row in negative),
                                "processed_frames": processed_frames,
                                "mean_pipeline_ms": round(processing_seconds * 1000 / processed_frames, 2),
                                "samples": rows})
    return {"kind": manifest["kind"], "session": manifest["session"],
            "tracking": "continuous" if continuous else "reset_for_each_sample", "reports": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument("--mode", choices=("medium_all", "high_all", "high_target"), action="append")
    parser.add_argument("--continuous", action="store_true", help="Process all frames, but score only reviewed samples.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    modes = args.mode or ("medium_all", "high_all", "high_target")
    report = measure(args.manifest, args.config, modes, args.continuous)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    for row in report["reports"]:
        print(row["mode"], row["class"], row["fully_covered"], "/", row["positive_samples"],
              "fully covered", flush=True)
