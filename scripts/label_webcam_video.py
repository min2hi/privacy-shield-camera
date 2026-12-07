"""Review a local single-object clip and save frame annotations incrementally."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_webcam_dataset import NAMES, SPLITS, validate_clip_splits  # noqa: E402


def video_info(video):
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    camera = cv2.VideoCapture(str(video))
    try:
        count = 0
        while camera.grab():
            count += 1
        if not count:
            raise ValueError(f"No readable frames in {video}")
    finally:
        camera.release()
    return digest, count


def save_manifest(manifest, data):
    temporary = manifest.with_suffix(manifest.suffix + ".pending")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(manifest)


def open_clip(args):
    manifest = args.manifest.resolve()
    video = args.video.resolve()
    relative = video.relative_to(manifest.parent).as_posix()
    digest, count = video_info(video)
    data = json.loads(manifest.read_text(encoding="utf-8-sig")) if manifest.exists() else {
        "schema": 1, "kind": "webcam", "clips": [],
    }
    if data.get("schema") != 1 or data.get("kind") != "webcam":
        raise ValueError("Expected a webcam annotation manifest.")
    clip = {
        "id": digest, "file": relative, "video_sha256": digest,
        "split": args.split, "session_id": args.session,
        "source": args.source, "permission": args.permission,
        "slice": args.condition, "review_class": args.class_name, "review_specimen": args.specimen,
    }
    for existing in data["clips"]:
        if existing["file"] == relative or existing["video_sha256"] == digest:
            if any(existing.get(key) != value for key, value in clip.items()):
                raise ValueError("Clip metadata changed; review the existing manifest before continuing.")
            if len(existing["frames"]) != count:
                raise ValueError("Decoded frame count changed.")
            return manifest, data, existing
    clip["frames"] = [None] * count
    data["clips"].append(clip)
    validate_clip_splits(data["clips"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, data)
    return manifest, data, clip


def annotation(rect, size, class_name, specimen):
    width, height = size
    x, y, w, h = rect
    if min(w, h) <= 0 or not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("Select a nonempty visible object.")
    left, top, right, bottom = x / width, y / height, (x + w) / width, (y + h) / height
    label = {"class": class_name, "track_id": specimen, "specimen_id": specimen,
             "box": [left, top, right, bottom]}
    if class_name in {"credit_card", "id_card"}:
        # Conservatively score the entire selected rectangle as sensitive.
        label["sensitive_polygon"] = [[left, top], [right, top], [right, bottom], [left, bottom]]
    return [label]


def review(args):
    manifest, data, clip = open_clip(args)
    camera = cv2.VideoCapture(str(args.video.resolve()))
    window = "Privacy Shield - local review"
    try:
        for index, previous in enumerate(clip["frames"]):
            ok, frame = camera.read()
            if not ok:
                raise ValueError(f"Missing frame {index}")
            if previous is not None or index % args.step:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, 1000 / width, 650 / height)
            view = cv2.resize(frame, (round(width * scale), round(height * scale)))
            cv2.imshow(window, view)
            cv2.setWindowTitle(window, f"{index + 1}/{len(clip['frames'])} | R: box  N: empty  S: skip  Q: save/quit")
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    return
                if key == ord("s"):
                    break
                if key == ord("n"):
                    clip["frames"][index] = []
                elif key == ord("r"):
                    rect = cv2.selectROI(window, view, showCrosshair=True, fromCenter=False)
                    if min(rect[2:]) <= 0:
                        continue
                    clip["frames"][index] = annotation(rect, (view.shape[1], view.shape[0]),
                                                        args.class_name, args.specimen)
                else:
                    continue
                save_manifest(manifest, data)
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"Reviewed {sum(frame is not None for frame in clip['frames'])}/{len(clip['frames'])} frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--class-name", choices=NAMES, required=True)
    parser.add_argument("--specimen", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--permission", required=True)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--init-only", action="store_true")
    args = parser.parse_args()
    if args.step < 1 or (args.split == "test" and args.step != 1):
        parser.error("Use a positive step; test clips must be reviewed frame by frame.")
    if not all(s.strip() for s in (args.specimen, args.session, args.condition, args.source, args.permission)):
        parser.error("Clip metadata must not be blank.")
    if args.init_only:
        _, _, clip = open_clip(args)
        print(f"{len(clip['frames'])} frames, {sum(f is not None for f in clip['frames'])} reviewed.")
    else:
        review(args)
