"""Centralized rotating file + console logging setup."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from korusuke.config import LoggingSettings

_CONFIGURED = False


def setup_logging(settings: LoggingSettings, project_root: Path | None = None) -> logging.Logger:
    """Configure root logger for Korusuke with rotating file output."""
    global _CONFIGURED
    root_logger = logging.getLogger("korusuke")
    level = getattr(logging, settings.level.upper(), logging.INFO)
    root_logger.setLevel(level)

    if _CONFIGURED:
        return root_logger

    base = project_root or Path.cwd()
    log_dir = (base / settings.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / settings.log_file

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=settings.max_bytes,
        backupCount=settings.backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.WARNING)
    root_logger.addHandler(console_handler)

    root_logger.propagate = False
    _CONFIGURED = True
    return root_logger
