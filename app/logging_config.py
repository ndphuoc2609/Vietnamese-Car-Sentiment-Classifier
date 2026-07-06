"""Shared logging setup for API calls, training results, and system events."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", "10485760"))
LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", "5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

SYSTEM_LOGGER_NAME = "mat_group.system"
API_CALL_LOGGER_NAME = "mat_group.api_calls"
TRAIN_RESULT_LOGGER_NAME = "mat_group.train_results"

SYSTEM_LOG_FILE = "system.log"
API_CALL_LOG_FILE = "api_calls.log"
TRAIN_RESULT_LOG_FILE = "train_results.log"

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _level_from_env() -> int:
    return getattr(logging, LOG_LEVEL, logging.INFO)


def _add_rotating_file_handler(
    logger: logging.Logger,
    path: Path,
    formatter: logging.Formatter,
) -> None:
    resolved_path = path.resolve()
    for handler in list(logger.handlers):
        managed_path = getattr(handler, "_mat_group_log_path", None)
        if managed_path is None:
            continue
        if managed_path == resolved_path:
            return
        logger.removeHandler(handler)
        handler.close()

    file_handler = RotatingFileHandler(
        resolved_path,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler._mat_group_log_path = resolved_path  # type: ignore[attr-defined]
    logger.addHandler(file_handler)


def _configure_logger(
    name: str,
    path: Path,
    formatter: logging.Formatter,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(_level_from_env())
    logger.propagate = False
    _add_rotating_file_handler(logger, path, formatter)
    return logger


def configure_logging(log_dir: Path | None = None) -> dict[str, logging.Logger]:
    target_dir = log_dir or LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    return {
        "system": _configure_logger(
            SYSTEM_LOGGER_NAME,
            target_dir / SYSTEM_LOG_FILE,
            formatter,
        ),
        "api_calls": _configure_logger(
            API_CALL_LOGGER_NAME,
            target_dir / API_CALL_LOG_FILE,
            formatter,
        ),
        "train_results": _configure_logger(
            TRAIN_RESULT_LOGGER_NAME,
            target_dir / TRAIN_RESULT_LOG_FILE,
            formatter,
        ),
    }
