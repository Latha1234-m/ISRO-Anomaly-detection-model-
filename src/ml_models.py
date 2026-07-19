"""Machine learning models for thermal anomaly detection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import OneClassSVM

from config import MODELS_DIR, MODEL_OPTIONS
from src.utils import logger, now_iso

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:  # noqa: BLE001
    HAS_XGBOOST = False


@dataclass
class TrainResult:
    model: Any
    algorithm: str
    model_path: str
    metrics: dict[str, Any]
    feature_importance: dict[str, float]
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray]
    report: str
    confusion: list[list[int]]
    roc: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class PredictResult:
    predictions: pd.DataFrame
    model_name: str
    algorithm: str


class AnomalyModelManager:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _build_model(self, algorithm: str):
        if algorithm == "Random Forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )
        if algorithm == "XGBoost":
            if not HAS_XGBOOST:
                raise RuntimeError("XGBoost is not installed.")
            return XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
        if algorithm == "Isolation Forest":
            return IsolationForest(
                n_estimators=200,
                contamination=0.12,
                random_state=42,
                n_jobs=-1,
            )
        if algorithm == "One-Class SVM":
            return OneClassSVM(kernel="rbf", gamma="scale", nu=0.12)
        raise ValueError(f"Unsupported algorithm: {algorithm}. Choose from {MODEL_OPTIONS}")

    def _is_unsupervised(self, algorithm: str) -> bool:
        return algorithm in {"Isolation Forest", "One-Class SVM"}

    def _extract_importance(self, model, feature_names: list[str]) -> dict[str, float]:
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.abs(np.ravel(model.coef_))
        else:
            # Fallback: equal importance for unsupervised models without native FI
            values = np.ones(len(feature_names)) / len(feature_names)
        total = float(np.sum(values)) or 1.0
        return {
            name: float(val / total)
            for name, val in sorted(
                zip(feature_names, values), key=lambda x: x[1], reverse=True
            )
        }

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        algorithm: str,
        model_name: Optional[str] = None,
    ) -> TrainResult:
        feature_names = list(X.columns)
        model = self._build_model(algorithm)
        unsupervised = self._is_unsupervised(algorithm)

        X_train, X_test, y_train, y_test = train_test_split(
            X.values,
            y.values.astype(int),
            test_size=0.25,
            random_state=42,
            stratify=y.values.astype(int) if y.nunique() > 1 else None,
        )

        if unsupervised:
            # Train only on normal samples when available
            normal_mask = y_train == 0
            train_X = X_train[normal_mask] if normal_mask.any() else X_train
            model.fit(train_X)
            raw = model.predict(X_test)
            # IsolationForest / OCSVM: 1 normal, -1 anomaly
            y_pred = np.where(raw == 1, 0, 1)
            if hasattr(model, "decision_function"):
                scores = -model.decision_function(X_test)
                # Min-max to [0,1] confidence for anomaly class
                smin, smax = scores.min(), scores.max()
                y_proba = (scores - smin) / (smax - smin + 1e-9)
            else:
                y_proba = y_pred.astype(float)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_proba = y_pred.astype(float)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        }
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        except Exception:  # noqa: BLE001
            metrics["roc_auc"] = None
            roc = {"fpr": [], "tpr": []}

        report = classification_report(
            y_test, y_pred, target_names=["Normal", "Anomaly"], zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred).tolist()
        importance = self._extract_importance(model, feature_names)

        stamp = now_iso().replace(":", "").replace(" ", "_")
        safe_algo = algorithm.lower().replace(" ", "_").replace("-", "_")
        model_name = model_name or f"{safe_algo}_{stamp}"
        model_path = self.models_dir / f"{model_name}.joblib"

        payload = {
            "model": model,
            "algorithm": algorithm,
            "feature_names": feature_names,
            "metrics": metrics,
            "feature_importance": importance,
            "unsupervised": unsupervised,
        }
        joblib.dump(payload, model_path)
        logger.info("Trained %s saved to %s | accuracy=%.3f", algorithm, model_path, metrics["accuracy"])

        return TrainResult(
            model=model,
            algorithm=algorithm,
            model_path=str(model_path),
            metrics=metrics,
            feature_importance=importance,
            y_test=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            report=report,
            confusion=cm,
            roc=roc,
        )

    def load(self, model_path: str) -> dict:
        return joblib.load(model_path)

    def predict(
        self,
        payload: dict,
        features: pd.DataFrame,
        meta: pd.DataFrame,
    ) -> PredictResult:
        model = payload["model"]
        algorithm = payload["algorithm"]
        feature_names = payload["feature_names"]
        unsupervised = payload.get("unsupervised", False)

        # Align columns
        missing = [c for c in feature_names if c not in features.columns]
        if missing:
            for c in missing:
                features[c] = 0.0
        X = features[feature_names].values

        if unsupervised:
            raw = model.predict(X)
            labels = np.where(raw == 1, 0, 1)
            if hasattr(model, "decision_function"):
                scores = -model.decision_function(X)
                smin, smax = scores.min(), scores.max()
                conf = (scores - smin) / (smax - smin + 1e-9)
            else:
                conf = labels.astype(float)
        else:
            labels = model.predict(X)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)
                # confidence = probability of predicted class
                conf = proba[np.arange(len(labels)), labels.astype(int)]
            else:
                conf = np.ones(len(labels)) * 0.5

        out = meta.copy().reset_index(drop=True)
        out["prediction"] = np.where(np.asarray(labels) == 1, "Anomaly", "Normal")
        out["confidence"] = np.round(conf.astype(float), 4)
        out["model_name"] = Path(payload.get("model_path", algorithm)).stem
        return PredictResult(
            predictions=out,
            model_name=out["model_name"].iloc[0] if len(out) else algorithm,
            algorithm=algorithm,
        )


def permutation_importance_approx(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    unsupervised: bool = False,
) -> dict[str, float]:
    """Lightweight permutation importance for explainability charts."""
    from sklearn.inspection import permutation_importance

    def _score(est, X_eval, y_eval):
        if unsupervised:
            raw = est.predict(X_eval)
            pred = np.where(raw == 1, 0, 1)
        else:
            pred = est.predict(X_eval)
        return accuracy_score(y_eval, pred)

    try:
        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=5,
            random_state=42,
            scoring=_score if unsupervised else "accuracy",
        )
        values = np.maximum(result.importances_mean, 0)
        total = float(values.sum()) or 1.0
        return {
            n: float(v / total)
            for n, v in sorted(
                zip(feature_names, values), key=lambda x: x[1], reverse=True
            )
        }
    except Exception:  # noqa: BLE001
        return {n: 1.0 / len(feature_names) for n in feature_names}


def explain_record(
    feature_row: dict[str, float],
    feature_importance: dict[str, float],
    prediction: str,
    top_k: int = 5,
) -> str:
    ranked = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_k]
    parts = []
    for name, weight in ranked:
        value = feature_row.get(name, feature_row.get(name.replace("_encoded", ""), "n/a"))
        parts.append(f"{name}={value} (importance {weight:.2%})")
    if prediction == "Anomaly":
        return (
            "Flagged as anomaly primarily due to: "
            + "; ".join(parts)
            + ". These sensor readings deviate from expected thermal envelopes."
        )
    return (
        "Classified as normal. Dominant contributing sensors: "
        + "; ".join(parts)
        + "."
    )


def serialize_metrics(metrics: dict) -> str:
    return json.dumps(metrics)
