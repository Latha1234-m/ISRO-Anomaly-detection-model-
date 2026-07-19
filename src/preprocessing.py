"""Data cleaning, normalization, and encoding for thermal logs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import CATEGORICAL_COLUMNS, FEATURE_COLUMNS
from src.utils import coerce_numeric_features, ensure_log_id, logger, validate_thermal_schema


@dataclass
class PreprocessResult:
    original: pd.DataFrame
    cleaned: pd.DataFrame
    features: pd.DataFrame
    feature_names: list[str]
    scaler: Optional[StandardScaler] = None
    encoders: dict[str, LabelEncoder] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Please upload CSV or Excel (.xlsx).")


def validate_upload(df: pd.DataFrame) -> tuple[bool, str]:
    ok, msg = validate_thermal_schema(df)
    if not ok:
        return ok, msg
    if len(df) < 5:
        return False, "Dataset must contain at least 5 rows."
    return True, msg


def preprocess_dataframe(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    encoders: Optional[dict[str, LabelEncoder]] = None,
    fit: bool = True,
) -> PreprocessResult:
    """Clean missing values, drop duplicates, normalize, encode categoricals."""
    original = df.copy()
    working = ensure_log_id(df)
    working = coerce_numeric_features(working)

    before_rows = len(working)
    missing_before = int(working[FEATURE_COLUMNS].isna().sum().sum())

    # Handle missing values — median for numeric sensors
    for col in FEATURE_COLUMNS:
        if col in working.columns and working[col].isna().any():
            working[col] = working[col].fillna(working[col].median())

    # Drop residual rows with missing critical sensors
    working = working.dropna(subset=[c for c in FEATURE_COLUMNS if c in working.columns])
    after_missing = len(working)

    # Remove duplicates on log_id + timestamp + sensors
    dup_subset = [c for c in ["log_id", "timestamp"] + FEATURE_COLUMNS if c in working.columns]
    working = working.drop_duplicates(subset=dup_subset, keep="first")
    duplicates_removed = after_missing - len(working)

    # Encode categoricals if present
    encoders = encoders or {}
    for col in CATEGORICAL_COLUMNS:
        if col not in working.columns:
            continue
        working[col] = working[col].astype(str).fillna("unknown")
        if fit or col not in encoders:
            le = LabelEncoder()
            working[f"{col}_encoded"] = le.fit_transform(working[col])
            encoders[col] = le
        else:
            le = encoders[col]
            known = set(le.classes_)
            working[f"{col}_encoded"] = working[col].apply(
                lambda x, _le=le, _known=known: (
                    int(_le.transform([x])[0]) if x in _known else -1
                )
            )

    feature_names = list(FEATURE_COLUMNS)
    for col in CATEGORICAL_COLUMNS:
        enc_col = f"{col}_encoded"
        if enc_col in working.columns:
            feature_names.append(enc_col)

    feature_matrix = working[feature_names].astype(float)

    if fit or scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_matrix)
    else:
        scaled = scaler.transform(feature_matrix)

    features = pd.DataFrame(scaled, columns=feature_names, index=working.index)

    summary = {
        "rows_before": before_rows,
        "rows_after": len(working),
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": missing_before,
        "features": feature_names,
        "normalization": "StandardScaler (z-score)",
        "categorical_encoded": [c for c in CATEGORICAL_COLUMNS if c in working.columns],
    }
    logger.info(
        "Preprocessing complete: %s -> %s rows, missing handled=%s",
        before_rows,
        len(working),
        missing_before,
    )
    return PreprocessResult(
        original=original,
        cleaned=working.reset_index(drop=True),
        features=features.reset_index(drop=True),
        feature_names=feature_names,
        scaler=scaler,
        encoders=encoders,
        summary=summary,
    )


def create_anomaly_labels_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic labels for unsupervised datasets (IQR / z-score outliers)."""
    out = df.copy()
    if "is_anomaly" in out.columns and out["is_anomaly"].notna().any():
        out["is_anomaly"] = out["is_anomaly"].fillna(0).astype(int)
        return out

    scores = np.zeros(len(out))
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce")
        median = series.median()
        iqr = series.quantile(0.75) - series.quantile(0.25)
        if iqr == 0:
            iqr = series.std() or 1.0
        z = ((series - median).abs() / iqr).fillna(0)
        scores += (z > 3.0).astype(float)

    out["is_anomaly"] = (scores >= 2).astype(int)
    return out
