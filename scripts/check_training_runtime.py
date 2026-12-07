"""Verify CUDA training on audited public images without publishing a model."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_batch(pool, count, image_size):
    pool = pool.resolve()
    audit = json.loads((pool / "source-audit.json").read_text(encoding="utf-8"))
    names = json.loads((pool / "classes.json").read_text(encoding="utf-8"))
    if audit.get("kind") != "published_synthetic_train_pool" or audit["classes"] != names:
        raise ValueError("Use an audited public training pool.")
    chosen = []
    for side, quantity in (("front", count // 2), ("back", count - count // 2)):
        candidates = [item for item in audit["images"] if item["side"] == side]
        if len(candidates) < quantity:
            raise ValueError("Not enough audited images for the training smoke batch.")
        chosen.extend(candidates[:quantity])
    images, classes, boxes, indices = [], [], [], []
    for index, item in enumerate(chosen):
        relative = Path(item["image"])
        if relative.parts[:2] != ("images", "train") or len(relative.parts) != 3:
            raise ValueError("Only audited train images may be used.")
        path = pool / relative
        label = pool / "labels/train" / relative.with_suffix(".txt").name
        raw, annotation = path.read_bytes(), label.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != item["sha256"]
                or hashlib.sha256(annotation).hexdigest() != item["label_sha256"]):
            raise ValueError("Training smoke image or label hash mismatch.")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] != image.shape[1]:
            raise ValueError("Expected square public card image.")
        images.append(cv2.cvtColor(cv2.resize(image, (image_size, image_size)), cv2.COLOR_BGR2RGB))
        for line in annotation.decode("utf-8").splitlines():
            cls, *bbox = map(float, line.split())
            if cls != int(cls) or int(cls) not in range(len(names)) or len(bbox) != 4:
                raise ValueError("Invalid source label.")
            classes.append(cls)
            boxes.append(bbox)
            indices.append(index)
    return names, np.stack(images), classes, boxes, indices, [item["sha256"] for item in chosen]


def check(pool, base, batch_size, image_size):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    import torchvision
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import DEFAULT_CFG

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this training environment.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    names, images, classes, boxes, indices, hashes = load_batch(pool, batch_size, image_size)
    base_model = YOLO(str(base.resolve())).model
    model = DetectionModel(base_model.yaml, nc=len(names), verbose=False)
    model.names = dict(enumerate(names))
    model.load(base_model, verbose=False)
    model.args = get_cfg(DEFAULT_CFG)
    model.to(device).train()
    data = {
        "img": torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(device).float() / 255,
        "cls": torch.tensor(classes, device=device).reshape(-1, 1),
        "bboxes": torch.tensor(boxes, device=device).reshape(-1, 4),
        "batch_idx": torch.tensor(indices, device=device),
    }
    # Also verify that torchvision's CUDA NMS kernel is available for validation.
    torchvision.ops.nms(torch.tensor([[0., 0., 10., 10.]], device=device),
                        torch.tensor([1.], device=device), 0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(data)[0].sum()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss.")
    loss.backward()
    changed = next((parameter for parameter in model.parameters()
                    if parameter.grad is not None and parameter.grad.abs().max() > 0), None)
    if changed is None:
        raise RuntimeError("No nonzero GPU gradient produced.")
    old = changed.detach().clone()
    optimizer.step()
    if not torch.isfinite(changed).all() or torch.equal(old, changed):
        raise RuntimeError("Optimizer did not update the model.")
    torch.cuda.synchronize()
    return {"kind": "training_runtime_smoke", "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0), "batch": batch_size,
            "image_size": image_size, "class_map": names, "source_image_sha256": hashes,
            "loss": float(loss.detach()), "optimizer_step_seconds": round(time.perf_counter() - started, 3),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
            "optimizer_updated": True, "candidate_saved": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "datasets/public-card-v03-train")
    parser.add_argument("--base", type=Path, default=ROOT / "privacy-shield-app/models/yolov8n.pt")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch < 2 or args.image_size < 32 or args.image_size % 32:
        parser.error("Use batch >= 2 and image size divisible by 32.")
    if args.output is not None and args.output.exists():
        parser.error("Use a fresh report path.")
    result = check(args.pool, args.base, args.batch, args.image_size)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
