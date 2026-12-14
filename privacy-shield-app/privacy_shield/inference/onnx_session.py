"""Shared ONNX Runtime session builder for CPU and CUDA inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import onnxruntime as ort

from privacy_shield.logging_config import get_logger

logger = get_logger(__name__)
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_NVIDIA_DIRS: set[str] = set()


def register_nvidia_dll_directories() -> list[str]:
    """Expose bundled NVIDIA CUDA/cuDNN sub-engine DLL folders (e.g. cudnn_engines_*) to Windows loader."""
    if os.name != "nt":
        return []
    meipass = getattr(sys, "_MEIPASS", None)
    roots = [Path(ort.__file__).resolve().parents[1] / "nvidia"]
    if meipass:
        roots.append(Path(meipass) / "nvidia")
    nvidia_root = next((candidate for candidate in roots if candidate.is_dir()), None)
    if nvidia_root is None:
        return []
    added: list[str] = []
    current_path = os.environ.get("PATH", "")
    path_entries = {entry.lower() for entry in current_path.split(os.pathsep) if entry}
    for pkg_dir in sorted(nvidia_root.iterdir()):
        for candidate in (pkg_dir / "bin" / "x86_64", pkg_dir / "bin"):
            if not candidate.is_dir():
                continue
            resolved = str(candidate)
            norm = resolved.lower()
            if norm not in path_entries:
                current_path = resolved + os.pathsep + current_path
                path_entries.add(norm)
            if norm not in _REGISTERED_NVIDIA_DIRS:
                _REGISTERED_NVIDIA_DIRS.add(norm)
                add_dir = getattr(os, "add_dll_directory", None)
                if callable(add_dir):
                    try:
                        _DLL_DIR_HANDLES.append(add_dir(resolved))
                    except OSError:
                        pass
            added.append(resolved)
    os.environ["PATH"] = current_path
    return added


def validate_onnx_device(device: str | None) -> None:
    """Ensure the requested execution device token is valid."""
    if device is not None and device not in ("cpu", "cuda"):
        raise ValueError("ONNX device must be cpu or cuda")


def create_onnx_session(
    model_path: str | Path,
    *,
    threads: int = 2,
    device: str | None = "cpu",
    strict_cuda: bool = False,
    disable_cpu_fallback: bool = False,
    enable_all_optimizations: bool = False,
) -> ort.InferenceSession:
    """Create an ONNX Runtime InferenceSession with non-spinning intra-op threads."""
    validate_onnx_device(device)
    must_use_cuda = strict_cuda and device == "cuda"

    options = ort.SessionOptions()
    if enable_all_optimizations:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = max(1, int(threads))
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    available = set(ort.get_available_providers())
    want_cuda = (device == "cuda") if device is not None else ("CUDAExecutionProvider" in available)
    providers: list[str | tuple[str, dict[str, str]]]

    if want_cuda:
        if "CUDAExecutionProvider" not in available:
            if must_use_cuda:
                raise RuntimeError("Requested ONNX provider CUDAExecutionProvider is unavailable.")
            providers = ["CPUExecutionProvider"]
        else:
            register_nvidia_dll_directories()
            if callable(getattr(ort, "preload_dlls", None)):
                ort.preload_dlls()
            providers = [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ]
    else:
        providers = ["CPUExecutionProvider"]

    try:
        session = ort.InferenceSession(str(model_path), options, providers=providers)
    except Exception as exc:
        if must_use_cuda or providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "ONNX preferred provider failed for %s (%s); falling back to CPU",
            Path(model_path).name,
            exc,
        )
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    if must_use_cuda:
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Could not initialize requested ONNX provider CUDAExecutionProvider.")
        if disable_cpu_fallback and hasattr(session, "disable_fallback"):
            session.disable_fallback()

    return session
