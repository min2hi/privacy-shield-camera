"""Download reviewed public identity-document specimens with source provenance."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import requests

CATALOG = Path(__file__).resolve().parents[1] / "packaging/public-id-specimens.json"


def import_specimens(destination, catalog=CATALOG):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    data = catalog.read_bytes()
    spec = json.loads(data)
    if spec.get("schema") != 1:
        raise ValueError("Unexpected specimen catalog schema.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "specimens"
        root.mkdir()
        items = []
        for item in spec["items"]:
            name = item["file"]
            if Path(name).name != name or Path(name).suffix != ".jpg":
                raise ValueError("Invalid source filename.")
            response = requests.get(item["url"], timeout=30,
                                    headers={"User-Agent": "PrivacyShield-QA/1.0 (public specimen testing)"})
            response.raise_for_status()
            raw = response.content
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or [image.shape[1], image.shape[0]] != item["size"]:
                raise ValueError(f"Source dimensions changed: {name}")
            digest = hashlib.sha256(raw).hexdigest()
            (root / name).write_bytes(raw)
            items.append({**item, "sha256": digest})
        if len({item["sha256"] for item in items}) != len(items):
            raise ValueError("Duplicate document source image.")
        report = {"kind": "public_specimen_catalog", "catalog_sha256": hashlib.sha256(data).hexdigest(),
                  "images": items, "standalone_training_ready": False}
        (root / "source-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        root.rename(destination)
    return {"images": len(items), "specimen_groups": len({item["group"] for item in items}),
            "standalone_training_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(import_specimens(args.destination), indent=2))
