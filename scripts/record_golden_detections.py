"""Record or compare golden privacy-pipeline outputs on deterministic synthetic scenes.

Used as a characterization safety net for behaviour-preserving refactors:

    python scripts/record_golden_detections.py            # compare with the fixture
    python scripts/record_golden_detections.py --record   # rewrite the fixture

A deliberate behaviour change must re-record the fixture in the same commit and
explain why in the commit message.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "privacy-shield-app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT))

from privacy_shield.bootstrap import build_pipeline  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402

from scripts.evaluate_privacy_video import CASES, PROPS, make_prop, synthetic_frame  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "golden_detections.json"
STEPS = 6
RULE_SETS: dict[str, list[str] | None] = {
    "all": None,
    "cards": ["id_card", "credit_card"],
    "documents_qr": ["document", "receipt", "qr_code"],
}
BBOX_TOLERANCE = 2
CONFIDENCE_TOLERANCE = 0.02


def _normalise(detections) -> list[dict]:
    rows = [
        {
            "class_name": str(d["class_name"]),
            "bbox": [int(v) for v in d["bbox"]],
            "confidence": round(float(d.get("confidence", 0.0)), 4),
            "source": d.get("source") or "model",
        }
        for d in detections
    ]
    return sorted(rows, key=lambda r: (r["class_name"], r["source"], r["bbox"]))


def _closeup_sheet(step: int) -> np.ndarray:
    """A printed sheet filling most of the frame, to exercise DBNet text-cluster recovery."""
    frame = np.full((540, 960, 3), (60, 66, 78), dtype=np.uint8)
    left, top = 90 + (step % 3) * 4, 40
    cv2.rectangle(frame, (left, top), (left + 780, top + 460), (236, 238, 240), cv2.FILLED)
    for row, y in enumerate(range(top + 40, top + 440, 26)):
        cv2.putText(frame, f"LINE {row:02d} ACCOUNT 0381 2290 TEST ONLY", (left + 30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 34, 44), 1, cv2.LINE_AA)
    return frame


def _scenes():
    for case in CASES:
        for variant in range(2):
            props = [make_prop(name, variant) for name in PROPS]
            yield f"{case}-{variant + 1}", [synthetic_frame(case, variant, step, props)[0] for step in range(STEPS)]
    yield "closeup_sheet", [_closeup_sheet(step) for step in range(STEPS)]


def collect() -> dict[str, list[dict[str, list[dict]]]]:
    """Per scenario and frame: raw detector output (keeps ``source``) and final masks."""
    pipeline = build_pipeline(ConfigLoader(APP / "configs" / "default.yaml"))
    detect = pipeline.detector.detect
    raw: list[dict] = []

    def observe(frame, selected_classes=None, **kwargs):
        found = detect(frame, selected_classes=selected_classes, **kwargs)
        raw.extend(found)
        return found

    pipeline.detector.detect = observe  # type: ignore[method-assign]
    results: dict[str, list[dict[str, list[dict]]]] = {}
    scenes = list(_scenes())
    for rule_name, classes in RULE_SETS.items():
        for scene_name, frames in scenes:
            pipeline.reset_tracking()
            recorded = []
            for frame in frames:
                raw.clear()
                _, metrics = pipeline.process_frame(frame, selected_classes=classes)
                if metrics["state"] != "protected":
                    raise RuntimeError(f"{rule_name}/{scene_name}: {metrics}")
                recorded.append({"raw": _normalise(raw), "masks": _normalise(metrics["detections"])})
            results[f"{rule_name}/{scene_name}"] = recorded
    return results


def _same(w: dict, g: dict) -> bool:
    return (
        w["class_name"] == g["class_name"]
        and w["source"] == g["source"]
        and all(abs(a - b) <= BBOX_TOLERANCE for a, b in zip(w["bbox"], g["bbox"], strict=True))
        and abs(w["confidence"] - g["confidence"]) <= CONFIDENCE_TOLERANCE
    )


def compare(expected: dict, actual: dict) -> list[str]:
    problems: list[str] = []
    if expected.keys() != actual.keys():
        problems.append(f"scenario keys differ: {sorted(expected.keys() ^ actual.keys())}")
    for key in sorted(expected.keys() & actual.keys()):
        for step, (want_frame, got_frame) in enumerate(zip(expected[key], actual[key], strict=True)):
            for part in ("raw", "masks"):
                want, got = want_frame[part], got_frame[part]
                if len(want) != len(got):
                    problems.append(f"{key} step {step} {part}: {len(want)} expected vs {len(got)} detections")
                    continue
                problems.extend(
                    f"{key} step {step} {part}: expected {w}, got {g}"
                    for w, g in zip(want, got, strict=True) if not _same(w, g)
                )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="Overwrite the golden fixture")
    args = parser.parse_args()
    actual = collect()
    if args.record:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(actual, indent=1) + "\n", encoding="utf-8")
        total = sum(len(f[part]) for frames in actual.values() for f in frames for part in ("raw", "masks"))
        sources = sorted({d["source"] for frames in actual.values() for f in frames for d in f["raw"]})
        print(f"Recorded {len(actual)} scenarios, {total} rows, raw sources {sources} -> {FIXTURE}")
        return 0
    problems = compare(json.loads(FIXTURE.read_text(encoding="utf-8")), actual)
    for line in problems[:50]:
        print(line)
    print("golden detections:", "OK" if not problems else f"{len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
