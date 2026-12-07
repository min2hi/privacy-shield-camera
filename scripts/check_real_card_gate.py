"""Check coverage evidence for webcam presentations after independent dataset review."""

import argparse
import json
from pathlib import Path


def check(report, minimum):
    events = report.get("card_presentations", [])
    checks = {"webcam": report.get("dataset_kind") == "webcam",
              "test_split": report.get("dataset_split") == "test",
              "pipeline_ok": report.get("pipeline_errors") == 0}
    counts = {}
    for name in ("id_card", "credit_card"):
        selected = [event for event in events if event["class"] == name]
        complete = sum(not event["incomplete_frames"] and event["unscored_frames"] == 0
                       for event in selected)
        counts[name] = {"presentations": len(selected), "fully_covered": complete}
        checks[name] = len(selected) >= minimum and complete == len(selected)
    return {"passed": all(checks.values()), "checks": checks, "counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--minimum", type=int, default=20)
    args = parser.parse_args()
    if args.minimum < 1:
        parser.error("--minimum must be positive")
    result = check(json.loads(args.report.read_text(encoding="utf-8")), args.minimum)
    print(json.dumps(result, indent=2))
    raise SystemExit(not result["passed"])
