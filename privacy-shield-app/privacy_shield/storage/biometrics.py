"""Local encrypted template storage with Windows user-scoped DPAPI."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import json
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from privacy_shield.logging_config import get_logger

logger = get_logger(__name__)
_DPAPI_PREFIX = b"PSC-DPAPI-1\x00"
_TEMPLATE_PREFIX = b"PSC-TEMPLATE-2\x00"


def _derive_machine_key() -> bytes:
    """Tạo key mã hóa duy nhất cho máy hiện tại.
    
    Key được derive từ: hostname + machine-id (hoặc username nếu không có).
    Không hoàn hảo như DPAPI nhưng tương thích đa nền tảng.
    """
    machine_info = platform.node()
    
    # Thêm machine-id nếu có (Windows: MachineGuid, Linux: /etc/machine-id)
    machine_id_path = Path("/etc/machine-id")
    if machine_id_path.exists():
        machine_info += machine_id_path.read_text().strip()
    else:
        # Windows fallback: dùng username + node
        machine_info += os.environ.get("USERNAME", os.environ.get("USER", "default"))
    
    # Derive 32-byte key từ machine info
    key_bytes = hashlib.sha256(machine_info.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(key_bytes)


def _windows_dpapi(data: bytes, *, decrypt: bool) -> bytes:
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    operation.argtypes = [
        ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob),
    ]
    operation.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    backing = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), backing)
    result = Blob()
    ui_forbidden = 0x01
    if not operation(ctypes.byref(source), None, None, None, None, ui_forbidden, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.length)
    finally:
        kernel32.LocalFree(result.data)


def save_encrypted_array(array: np.ndarray, path: Path, *, metadata: dict | None = None) -> bool:
    """Atomically replace one encrypted file containing the array and optional metadata."""
    temp_path = None
    try:
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        data = buffer.getvalue()
        if metadata is not None:
            data = _TEMPLATE_PREFIX + json.dumps(metadata).encode("utf-8") + b"\n" + data
        if os.name == "nt":
            encrypted = _DPAPI_PREFIX + _windows_dpapi(data, decrypt=False)
        else:
            from cryptography.fernet import Fernet

            encrypted = Fernet(_derive_machine_key()).encrypt(data)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(encrypted)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, path)
        temp_path = None
    except Exception:
        logger.exception("Failed to encrypt and save biometric template")
        return False
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Cannot remove temporary encrypted face template")
    return True


def load_encrypted_array(path: Path) -> np.ndarray | None:
    """Read the embedding array from a current or legacy local template."""
    array, _ = load_encrypted_template(path)
    return array


def load_encrypted_template(path: Path) -> tuple[np.ndarray | None, dict | None]:
    """Read the array and embedded metadata. Older templates have no embedded metadata."""
    try:
        raw = path.read_bytes()
        if raw.startswith(_DPAPI_PREFIX):
            if os.name != "nt":
                return None, None
            raw = _windows_dpapi(raw[len(_DPAPI_PREFIX):], decrypt=True)
        elif not raw.startswith(b"\x93NUMPY"):
            from cryptography.fernet import Fernet

            raw = Fernet(_derive_machine_key()).decrypt(raw)
        metadata = None
        if raw.startswith(_TEMPLATE_PREFIX):
            header, raw = raw[len(_TEMPLATE_PREFIX):].split(b"\n", 1)
            metadata = json.loads(header)
            if not isinstance(metadata, dict):
                raise ValueError("Invalid face template metadata")
        return np.load(io.BytesIO(raw), allow_pickle=False), metadata
    except FileNotFoundError:
        return None, None
    except Exception:
        logger.warning("Cannot read local face template. The user can re-enroll.")
        return None, None
