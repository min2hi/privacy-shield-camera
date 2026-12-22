"""
logging_config.py — Cấu hình logging chuẩn cho Privacy Shield Camera.
Configure the application's standard logging handlers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> logging.Logger:
    """Khởi tạo logging cho toàn bộ ứng dụng.
    
    Args:
        level: Mức log (DEBUG, INFO, WARNING, ERROR)
        log_file: Đường dẫn file log (None = chỉ console)
    """
    root_logger = logging.getLogger("privacy_shield")
    
    # Tránh thêm handler trùng lặp khi gọi nhiều lần
    if root_logger.handlers:
        return root_logger
    
    root_logger.setLevel(level)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-5s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    
    # Console handler (bật khi stdout khả dụng; bỏ qua khi --windowed không có console)
    if sys.stdout is not None:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handler (nếu được chỉ định)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Lấy logger con cho module cụ thể.
    
    Usage:
        from privacy_shield.logging_config import get_logger
        logger = get_logger(__name__)
        logger.info("Pipeline started")
    """
    if name == "privacy_shield" or name.startswith("privacy_shield."):
        return logging.getLogger(name)
    return logging.getLogger(f"privacy_shield.{name}")
