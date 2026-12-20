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


def collect() -> dict[str, list[list[dict]]]:
    pipeline = build_pipeline(ConfigLoader(APP / "configs" / "default.yaml"))
    results: dict[str, list[list[dict]]] = {}
    for rule_name, classes in RULE_SETS.items():
        for case in CASES:
            for variant in range(2):
                props = [make_prop(name, variant) for name in PROPS]
                pipeline.reset_tracking()
                frames = []
                for step in range(STEPS):
                    frame, _ = synthetic_frame(case, variant, step, props)
                    _, metrics = pipeline.process_frame(frame, selected_classes=classes)
                    if metrics["state"] != "protected":
                        raise RuntimeError(f"{rule_name}/{case}-{variant}: {metrics}")
                    frames.append(_normalise(metrics["detections"]))
                results[f"{rule_name}/{case}-{variant + 1}"] = frames
    return results


def compare(expected: dict, actual: dict) -> list[str]:
    problems: list[str] = []
    if expected.keys() != actual.keys():
        problems.append(f"scenario keys differ: {sorted(expected.keys() ^ actual.keys())}")
    for key in sorted(expected.keys() & actual.keys()):
        for step, (want, got) in enumerate(zip(expected[key], actual[key], strict=True)):
            if len(want) != len(got):
                problems.append(f"{key} step {step}: {len(want)} expected vs {len(got)} detections")
                continue
            for w, g in zip(want, got, strict=True):
                same = (
                    w["class_name"] == g["class_name"]
                    and w["source"] == g["source"]
                    and all(abs(a - b) <= BBOX_TOLERANCE for a, b in zip(w["bbox"], g["bbox"], strict=True))
                    and abs(w["confidence"] - g["confidence"]) <= CONFIDENCE_TOLERANCE
                )
                if not same:
                    problems.append(f"{key} step {step}: expected {w}, got {g}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="Overwrite the golden fixture")
    args = parser.parse_args()
    actual = collect()
    if args.record:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(actual, indent=1) + "\n", encoding="utf-8")
        total = sum(len(f) for frames in actual.values() for f in frames)
        print(f"Recorded {len(actual)} scenarios, {total} detections -> {FIXTURE}")
        return 0
    problems = compare(json.loads(FIXTURE.read_text(encoding="utf-8")), actual)
    for line in problems[:50]:
        print(line)
    print("golden detections:", "OK" if not problems else f"{len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
