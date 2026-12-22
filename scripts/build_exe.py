"""Build a self-contained ONNX Runtime edition of the Windows desktop app."""

import argparse
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp

import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "privacy-shield-app"
sys.path.insert(0, str(APP))

from privacy_shield.bootstrap import detector_assets  # noqa: E402
from privacy_shield.inference.model_bundle import ModelManifest, sha256_file  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402


def stage_bundle(config: ConfigLoader, build_dir: Path, *, without_face_verification: bool, gpu: bool = False):
    assets = []

    def add(source: Path, relative: str) -> str:
        destination = build_dir / "bundle" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        assets.extend(("--add-data", f"{destination};{Path(relative).parent.as_posix()}"))
        return relative

    def add_model(model: Path | None, manifest: Path | None, name: str):
        if model is None or model.suffix.lower() != ".onnx" or manifest is None:
            raise ValueError(f"{name} requires a local ONNX model and manifest")
        ModelManifest.load(manifest).validate_asset(model)
        return add(model, f"models/{name}.onnx"), add(manifest, f"models/{name}.manifest.json")

    try:
        model, manifest = detector_assets(config)
    except (FileNotFoundError, ValueError):
        # The checkpoint has no matching ONNX export yet: create it, then resolve again.
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/export_onnx_model.py"), "--config", str(config.config_path)],
            check=True, cwd=ROOT,
        )
        model, manifest = detector_assets(config)

    settings = deepcopy(config.config)
    models = settings["model"]
    models["device"] = "cuda" if gpu else "cpu"
    models["path"], models["manifest_path"] = add_model(model, manifest, "detector")
    models.pop("optimized_path", None)
    models.pop("optimized_manifest_path", None)

    phone = models.get("phone_reference")
    if phone is not None:
        model_path = config.resolve_path("model.phone_reference.path")
        manifest_path = config.resolve_path("model.phone_reference.manifest_path")
        phone["path"], phone["manifest_path"] = add_model(model_path, manifest_path, "phone-reference")

    text_det = models.get("text_detector")
    if text_det is not None:
        text_path = config.resolve_path("model.text_detector.path")
        text_manifest = config.resolve_path("model.text_detector.manifest_path")
        text_det["path"], text_det["manifest_path"] = add_model(text_path, text_manifest, "text-detector")

    faces = settings.setdefault("face_recognition", {})
    face_dir = config.resolve_path("face_recognition.model_dir", "models")
    if face_dir is None:
        raise ValueError("A face model directory is required for the Windows bundle")
    if without_face_verification:
        faces["verification_enabled"] = False
    if faces.get("verification_enabled", True):
        add(face_dir / "mobilefacenet.onnx", "models/face/mobilefacenet.onnx")
    optimized_face = faces.get("yunet_onnx")
    if optimized_face is not None:
        source = config.resolve_path("face_recognition.yunet_onnx.path")
        if source is None or sha256_file(source) != optimized_face["sha256"].lower():
            raise ValueError("ONNX YuNet SHA-256 mismatch")
        optimized_face["path"] = add(source, "models/face/yunet-dynamic.onnx")
    else:
        add(face_dir / "face_detection_yunet.onnx", "models/face/face_detection_yunet.onnx")
    liveness = faces.get("liveness")
    if liveness is not None:
        live_path = config.resolve_path("face_recognition.liveness.path")
        live_manifest = config.resolve_path("face_recognition.liveness.manifest_path")
        liveness["path"], liveness["manifest_path"] = add_model(live_path, live_manifest, "face-liveness")
    faces["model_dir"] = "models/face"
    faces["template_path"] = "configs/registered_face.npy"

    bundled_config = build_dir / "default.yaml"
    bundled_config.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return bundled_config, assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    parser.add_argument(
        "--without-face-verification", action="store_true", help="Keep YuNet face masking and omit MobileFaceNet",
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Bundle CUDA ONNX Runtime and cuDNN DLLs from artifacts/gpu-runtime",
    )
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This build targets Windows. Run the build on Windows.")
    destination = args.dist_dir.resolve()
    name = "PrivacyShieldCamera"
    if (destination / name).exists():
        parser.error("The target already exists. Choose a new --dist-dir for this build.")

    gpu_runtime = ROOT / "artifacts" / "gpu-runtime"
    if args.gpu and not (gpu_runtime / "onnxruntime").is_dir():
        parser.error(f"Missing GPU runtime at {gpu_runtime}. Run scripts/setup_gpu_runtime.ps1 first.")

    config = ConfigLoader(args.config)
    if not args.gpu and config.get("model.device", "cpu") != "cpu":
        parser.error("The standalone CPU Windows build requires model.device=cpu (or pass --gpu)")
    work = ROOT / "build" / "privacy-shield-camera"
    work.mkdir(parents=True, exist_ok=True)
    build_dir = Path(mkdtemp(prefix="onnx-", dir=work))
    bundled_config, assets = stage_bundle(
        config, build_dir, without_face_verification=args.without_face_verification, gpu=args.gpu,
    )

    icon_ico = APP / "assets" / "app_icon.ico"
    icon_svg = APP / "assets" / "app_icon.svg"
    if not icon_ico.is_file():
        parser.error(f"Missing application icon: {icon_ico}")

    command = [
        sys.executable, "-m", "PyInstaller", str(APP / "main.py"),
        "--onedir", "--windowed", "--noconfirm",
        "--name", name, "--paths", str(APP),
        "--icon", str(icon_ico),
        "--distpath", str(destination), "--workpath", str(build_dir),
        "--specpath", str(build_dir),
        "--collect-submodules", "pyvirtualcam",
        "--copy-metadata", "zxing-cpp",
        "--add-data", f"{bundled_config};configs",
        "--add-data", f"{icon_ico};assets",
        "--add-data", f"{icon_svg};assets",
        "--add-data", f"{ROOT / 'LICENSE'};.",
        "--add-data", f"{ROOT / 'THIRD_PARTY_NOTICES.txt'};.",
    ]
    if args.gpu:
        command.extend(["--paths", str(gpu_runtime), "--exclude-module", "nvidia"])
    for module in ("torch", "torchvision", "ultralytics", "onnx", "tkinter", "matplotlib", "pandas", "pytest"):
        command.extend(["--exclude-module", module])
    command.extend(assets)

    # Restrict the build's DLL lookup to Windows and this Python environment.
    windows = Path(os.environ["SystemRoot"])
    binary_paths = [Path(sys.executable).parent, Path(sys.base_prefix), windows / "System32", windows]
    env = {**os.environ, "PATH": os.pathsep.join(str(path) for path in binary_paths)}
    if args.gpu:
        existing_py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(gpu_runtime) + (os.pathsep + existing_py_path if existing_py_path else "")
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    if args.gpu:
        internal_dir = destination / name / "_internal"
        prune_non_runtime = shutil.ignore_patterns("include", "lib", "__pycache__", "*tensorrt*")
        nvidia_src = gpu_runtime / "nvidia"
        if nvidia_src.is_dir():
            shutil.copytree(nvidia_src, internal_dir / "nvidia", dirs_exist_ok=True, ignore=prune_non_runtime)
        ort_capi_src = gpu_runtime / "onnxruntime" / "capi"
        if ort_capi_src.is_dir():
            shutil.copytree(
                ort_capi_src, internal_dir / "onnxruntime" / "capi", dirs_exist_ok=True, ignore=prune_non_runtime
            )
    print(destination / name / f"{name}.exe")


if __name__ == "__main__":
    main()
