"""Application logging and shared helpers."""

from __future__ import annotations

import logging
import traceback
from datetime import datetime
from functools import wraps
from typing import Any, Callable

import pandas as pd

from config import APP_LOG_PATH, FEATURE_COLUMNS, LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = "isro_anomaly") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(APP_LOG_PATH)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


logger = setup_logger()


def log_exception(context: str, exc: Exception) -> None:
    logger.error("%s: %s\n%s", context, exc, traceback.format_exc())


def safe_call(default: Any = None) -> Callable:
    """Decorator that catches exceptions and logs them."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                log_exception(fn.__name__, exc)
                return default

        return wrapper

    return decorator


def now_iso() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def validate_thermal_schema(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate uploaded thermal log columns."""
    if df is None or df.empty:
        return False, "Uploaded file is empty."

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        return (
            False,
            "Missing required sensor columns: " + ", ".join(missing),
        )

    if "timestamp" not in df.columns:
        return False, "Missing required column: timestamp"

    return True, "Schema validation passed."


def ensure_log_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "log_id" not in out.columns:
        out.insert(0, "log_id", [f"TL-{i+1:06d}" for i in range(len(out))])
    return out


def coerce_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in FEATURE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out
