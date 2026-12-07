"""Measure the local pipeline on the built-in synthetic, annotated camera scene."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP_DIR))

from privacy_shield.bootstrap import build_pipeline  # noqa: E402
from privacy_shield.camera.capture import DemoVideoCapture  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402


def run_benchmark(config, count, warmup, paced=False):
    pipeline = build_pipeline(config)
    pipeline.mask_owner_face = True
    pipeline.mask_strangers_face = True
    width = int(config.get("camera.width"))
    height = int(config.get("camera.height"))
    classes = sorted(pipeline.detector.supported_class_names & config.get("model.class_mask_presets").keys())
    demo = DemoVideoCapture(width, height, pace=paced)
    latencies = []
    results = {}
    faults = 0
    measurement_started = time.perf_counter()

    try:
        for index in range(warmup + count):
            if index == warmup:
                measurement_started = time.perf_counter()
            _, frame = demo.read()
            start = time.perf_counter()
            processed, metrics = pipeline.process_frame(frame, classes)
            finished = time.perf_counter()
            if index < warmup:
                continue
            latencies.append((finished - start) * 1000)
            valid = metrics["state"] == "protected"
            faults += int(not valid)
            for name, box in demo.regions.items():
                entry = results.setdefault(name, {
                    "samples": 0, "covered_at_least_98_percent": 0,
                    "first_complete_mask_frame": None, "longest_miss_frames": 0,
                    "miss_run": 0, "opaque_fraction_sum": 0.0,
                })
                entry["samples"] += 1
                x1, y1, x2, y2 = box
                roi = processed[y1:y2, x1:x2]
                fraction = float(np.all(roi == 0, axis=2).mean()) if valid else 0.0
                entry["opaque_fraction_sum"] += fraction
                if fraction >= 0.98:
                    entry["covered_at_least_98_percent"] += 1
                    if entry["first_complete_mask_frame"] is None:
                        entry["first_complete_mask_frame"] = index - warmup
                    entry["miss_run"] = 0
                else:
                    entry["miss_run"] += 1
                    entry["longest_miss_frames"] = max(entry["longest_miss_frames"], entry["miss_run"])
        measured_seconds = time.perf_counter() - measurement_started
    finally:
        demo.release()

    for entry in results.values():
        entry["mean_opaque_coverage"] = round(entry.pop("opaque_fraction_sum") / count, 4)
        entry.pop("miss_run")
    return {
        "scenario": "built_in_synthetic_scene",
        "model_asset": Path(pipeline.detector.model_path).name,
        "inference_engine": pipeline.detector.engine,
        "engine_device": pipeline.detector.device,
        "resolution": [width, height],
        "pace": "30_fps" if paced else "unpaced",
        "frames": count,
        "warmup_frames": warmup,
        "pipeline_errors": faults,
        "pipeline_ms_p50": round(float(np.percentile(latencies, 50)), 2),
        "pipeline_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        "pipeline_throughput_fps": round(count * 1000 / sum(latencies), 2),
        "wall_clock_fps": round(count / measured_seconds, 2),
        "measured_classes": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(APP_DIR / "configs" / "default.yaml"))
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--paced", action="store_true", help="Simulate a camera supplying frames at 30 FPS")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 0:
        parser.error("--frames must be positive and --warmup cannot be negative.")
    report = run_benchmark(ConfigLoader(args.config), args.frames, args.warmup, paced=args.paced)
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(result)
    print(result, end="")
    return int(report["pipeline_errors"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
