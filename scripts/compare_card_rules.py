"""Measure a card rule alone and alongside all rules on the same labeled video."""

import argparse
import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_privacy_video import (  # noqa: E402
    APP,
    ConfigLoader,
    box_pixels,
    build_pipeline,
    opaque_regions,
)


def measure(video, samples, config, card_class, all_rules, use_heuristics=True):
    pipeline = build_pipeline(config)
    supported = pipeline.detector.supported_class_names
    if card_class not in supported:
        raise ValueError(f"Configured detector does not support {card_class}")
    pipeline.mask_owner_face = pipeline.mask_strangers_face = all_rules
    selected = sorted(supported & config.get("model.class_mask_presets").keys()) if all_rules else [card_class]
    if card_class not in selected:
        raise ValueError(f"Missing mask preset for {card_class}")
    if not use_heuristics:
        pipeline.detector.detect = partial(pipeline.detector.detect, use_heuristics=False)
    camera = cv2.VideoCapture(str(video))
    measured = {}
    frame_count = 0
    pipeline_seconds = 0.0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            started = time.perf_counter()
            output, metrics = pipeline.process_frame(frame, selected)
            pipeline_seconds += time.perf_counter() - started
            if metrics["state"] != "protected":
                raise RuntimeError(f"Pipeline failed on frame {frame_count}")
            if frame_count in samples:
                height, width = frame.shape[:2]
                region = box_pixels(samples[frame_count], width, height)
                mask = opaque_regions(pipeline.masker, output, metrics["detections"])[region]
                if not mask.size:
                    raise ValueError(f"Empty sample region on frame {frame_count}")
                measured[frame_count] = float(mask.mean())
            frame_count += 1
    finally:
        camera.release()
    if measured.keys() != samples.keys():
        raise ValueError("Some labeled frames could not be read")
    incomplete = sorted(index for index, coverage in measured.items() if coverage < 1.0)
    unscored = frame_count - len(measured)
    return {"frames_processed": frame_count, "enabled_classes": selected, "opaque_fraction": measured,
            "review_summary": {
                "reviewed_frames": len(measured),
                "unreviewed_frames": unscored,
                "incomplete_frames": incomplete,
                "status": "observed_gap" if incomplete else "inconclusive" if unscored else "fully_covered",
            },
            "mean_pipeline_ms": round(pipeline_seconds * 1000 / frame_count, 2)}


def compare(video, labels, config):
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != labels["video_sha256"]:
        raise ValueError("Labels refer to a different video")
    name = labels["class"]
    if name not in {"credit_card", "id_card"}:
        raise ValueError("Expected credit_card or id_card")
    samples = {}
    for item in labels["samples"]:
        index = item["frame"]
        if type(index) is not int or index < 0 or index in samples:
            raise ValueError("Frame indices must be unique, nonnegative integers")
        samples[index] = item["box"]
    if not samples:
        raise ValueError("At least one labeled frame is required")
    return {
        "video_sha256": digest, "class": name, "sample_count": len(samples),
        "configured_image_size": config.get("model.image_size", 320),
        "card_rule_only": measure(video, samples, config, name, False),
        "learned_card_only": measure(video, samples, config, name, False, use_heuristics=False),
        "all_rules": measure(video, samples, config, name, True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        config = ConfigLoader(args.config)
        config.set("face_recognition.template_path", str(Path(scratch) / "unused-face.npy"))
        report = compare(args.video, json.loads(args.labels.read_text(encoding="utf-8")), config)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
