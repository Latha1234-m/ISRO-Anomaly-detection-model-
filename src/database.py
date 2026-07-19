"""SQLite database layer for users, uploads, predictions, and history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

from config import DB_PATH, DEFAULT_ADMIN, DEFAULT_USER
from src.utils import logger, now_iso


class Database:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def check_connectivity(self) -> tuple[bool, str]:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True, "Database connection healthy."
        except Exception as exc:  # noqa: BLE001
            logger.error("DB connectivity failed: %s", exc)
            return False, f"Database connection failed: {exc}"

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    full_name TEXT,
                    role TEXT DEFAULT 'analyst',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    uploaded_by TEXT,
                    row_count INTEGER,
                    status TEXT,
                    created_at TEXT NOT NULL,
                    meta_json TEXT
                );

                CREATE TABLE IF NOT EXISTS thermal_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    upload_id INTEGER,
                    log_id TEXT,
                    timestamp TEXT,
                    satellite_id TEXT,
                    sensor_id TEXT,
                    orbit_mode TEXT,
                    temp_sensor_1 REAL,
                    temp_sensor_2 REAL,
                    temp_sensor_3 REAL,
                    temp_sensor_4 REAL,
                    battery_temp REAL,
                    solar_panel_temp REAL,
                    payload_temp REAL,
                    ambient_temp REAL,
                    is_anomaly INTEGER,
                    FOREIGN KEY(upload_id) REFERENCES uploads(id)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_id TEXT,
                    timestamp TEXT,
                    satellite_id TEXT,
                    sensor_id TEXT,
                    prediction TEXT,
                    confidence REAL,
                    model_name TEXT,
                    explanation TEXT,
                    feature_snapshot TEXT,
                    created_at TEXT NOT NULL,
                    created_by TEXT
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER,
                    severity TEXT,
                    message TEXT,
                    recommendation TEXT,
                    is_read INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES predictions(id)
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    metrics_json TEXT,
                    feature_importance_json TEXT,
                    is_active INTEGER DEFAULT 0,
                    trained_by TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT,
                    message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_pred_sat ON predictions(satellite_id);
                CREATE INDEX IF NOT EXISTS idx_pred_status ON predictions(prediction);
                CREATE INDEX IF NOT EXISTS idx_pred_ts ON predictions(timestamp);
                CREATE INDEX IF NOT EXISTS idx_logs_sat ON thermal_logs(satellite_id);
                """
            )
        self._seed_users()
        logger.info("Database initialized at %s", self.db_path)

    def _seed_users(self) -> None:
        from src.auth import hash_password

        with self.connect() as conn:
            count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
            if count:
                return
            for user in (DEFAULT_ADMIN, DEFAULT_USER):
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, full_name, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        user["username"],
                        hash_password(user["password"]),
                        user["full_name"],
                        user["role"],
                        now_iso(),
                    ),
                )
            logger.info("Seeded default users: admin / analyst")

    # ----- users -----
    def get_user(self, username: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, username, full_name, role, created_at FROM users"
            ).fetchall()
            return [dict(r) for r in rows]

    # ----- uploads & thermal logs -----
    def save_upload(
        self,
        filename: str,
        uploaded_by: str,
        df: pd.DataFrame,
        status: str = "uploaded",
        meta: Optional[dict] = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO uploads (filename, uploaded_by, row_count, status, created_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    uploaded_by,
                    len(df),
                    status,
                    now_iso(),
                    json.dumps(meta or {}),
                ),
            )
            upload_id = cur.lastrowid
            records = []
            for _, row in df.iterrows():
                records.append(
                    (
                        upload_id,
                        str(row.get("log_id", "")),
                        str(row.get("timestamp", "")),
                        str(row.get("satellite_id", "")),
                        str(row.get("sensor_id", "")),
                        str(row.get("orbit_mode", "")),
                        float(row["temp_sensor_1"]) if pd.notna(row.get("temp_sensor_1")) else None,
                        float(row["temp_sensor_2"]) if pd.notna(row.get("temp_sensor_2")) else None,
                        float(row["temp_sensor_3"]) if pd.notna(row.get("temp_sensor_3")) else None,
                        float(row["temp_sensor_4"]) if pd.notna(row.get("temp_sensor_4")) else None,
                        float(row["battery_temp"]) if pd.notna(row.get("battery_temp")) else None,
                        float(row["solar_panel_temp"]) if pd.notna(row.get("solar_panel_temp")) else None,
                        float(row["payload_temp"]) if pd.notna(row.get("payload_temp")) else None,
                        float(row["ambient_temp"]) if pd.notna(row.get("ambient_temp")) else None,
                        int(row["is_anomaly"]) if "is_anomaly" in row and pd.notna(row.get("is_anomaly")) else None,
                    )
                )
            conn.executemany(
                """
                INSERT INTO thermal_logs (
                    upload_id, log_id, timestamp, satellite_id, sensor_id, orbit_mode,
                    temp_sensor_1, temp_sensor_2, temp_sensor_3, temp_sensor_4,
                    battery_temp, solar_panel_temp, payload_temp, ambient_temp, is_anomaly
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            return int(upload_id)

    def get_thermal_logs(
        self,
        satellite_id: Optional[str] = None,
        sensor_id: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        query = "SELECT * FROM thermal_logs WHERE 1=1"
        params: list[Any] = []
        if satellite_id:
            query += " AND satellite_id = ?"
            params.append(satellite_id)
        if sensor_id:
            query += " AND sensor_id LIKE ?"
            params.append(f"%{sensor_id}%")
        if date_from:
            query += " AND timestamp >= ?"
            params.append(date_from)
        if date_to:
            query += " AND timestamp <= ?"
            params.append(date_to)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def count_logs(self) -> dict[str, int]:
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM thermal_logs").fetchone()["c"]
            labeled = conn.execute(
                "SELECT COUNT(*) AS c FROM thermal_logs WHERE is_anomaly IS NOT NULL"
            ).fetchone()["c"]
            anomalous = conn.execute(
                "SELECT COUNT(*) AS c FROM thermal_logs WHERE is_anomaly = 1"
            ).fetchone()["c"]
            normal = conn.execute(
                "SELECT COUNT(*) AS c FROM thermal_logs WHERE is_anomaly = 0"
            ).fetchone()["c"]
            pred_total = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
            pred_anom = conn.execute(
                "SELECT COUNT(*) AS c FROM predictions WHERE prediction = 'Anomaly'"
            ).fetchone()["c"]
            pred_norm = conn.execute(
                "SELECT COUNT(*) AS c FROM predictions WHERE prediction = 'Normal'"
            ).fetchone()["c"]
        return {
            "total_logs": total,
            "labeled": labeled,
            "labeled_anomalous": anomalous,
            "labeled_normal": normal,
            "predictions": pred_total,
            "pred_anomalous": pred_anom,
            "pred_normal": pred_norm,
        }

    # ----- predictions -----
    def save_predictions(self, records: list[dict], created_by: str) -> list[int]:
        ids = []
        with self.connect() as conn:
            for rec in records:
                cur = conn.execute(
                    """
                    INSERT INTO predictions (
                        log_id, timestamp, satellite_id, sensor_id, prediction,
                        confidence, model_name, explanation, feature_snapshot,
                        created_at, created_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.get("log_id"),
                        rec.get("timestamp"),
                        rec.get("satellite_id"),
                        rec.get("sensor_id"),
                        rec.get("prediction"),
                        float(rec.get("confidence", 0)),
                        rec.get("model_name"),
                        rec.get("explanation"),
                        json.dumps(rec.get("feature_snapshot", {})),
                        now_iso(),
                        created_by,
                    ),
                )
                ids.append(int(cur.lastrowid))
                if rec.get("prediction") == "Anomaly":
                    conn.execute(
                        """
                        INSERT INTO alerts (
                            prediction_id, severity, message, recommendation, is_read, created_at
                        ) VALUES (?, ?, ?, ?, 0, ?)
                        """,
                        (
                            cur.lastrowid,
                            "HIGH",
                            f"Anomaly detected for {rec.get('log_id')} "
                            f"({rec.get('satellite_id')})",
                            "Recommend thermal subsystem inspection and cross-check "
                            "adjacent sensor readings before next orbit pass.",
                            now_iso(),
                        ),
                    )
        return ids

    def get_predictions(
        self,
        search: Optional[str] = None,
        satellite_id: Optional[str] = None,
        sensor_id: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: list[Any] = []
        if search:
            query += " AND (log_id LIKE ? OR satellite_id LIKE ? OR sensor_id LIKE ?)"
            params.extend([f"%{search}%"] * 3)
        if satellite_id:
            query += " AND satellite_id = ?"
            params.append(satellite_id)
        if sensor_id:
            query += " AND sensor_id LIKE ?"
            params.append(f"%{sensor_id}%")
        if status and status != "All":
            query += " AND prediction = ?"
            params.append(status)
        if date_from:
            query += " AND timestamp >= ?"
            params.append(date_from)
        if date_to:
            query += " AND timestamp <= ?"
            params.append(date_to)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def delete_predictions(self, ids: list[int]) -> int:
        if not ids:
            return 0
        placeholders = ",".join("?" * len(ids))
        with self.connect() as conn:
            conn.execute(
                f"DELETE FROM alerts WHERE prediction_id IN ({placeholders})", ids
            )
            cur = conn.execute(
                f"DELETE FROM predictions WHERE id IN ({placeholders})", ids
            )
            return cur.rowcount

    def latest_predictions(self, n: int = 10) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?",
                conn,
                params=[n],
            )

    # ----- alerts -----
    def get_alerts(self, unread_only: bool = False, limit: int = 100) -> pd.DataFrame:
        query = "SELECT * FROM alerts"
        if unread_only:
            query += " WHERE is_read = 0"
        query += " ORDER BY created_at DESC LIMIT ?"
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=[limit])

    def mark_alerts_read(self, ids: Optional[list[int]] = None) -> None:
        with self.connect() as conn:
            if ids:
                placeholders = ",".join("?" * len(ids))
                conn.execute(
                    f"UPDATE alerts SET is_read = 1 WHERE id IN ({placeholders})",
                    ids,
                )
            else:
                conn.execute("UPDATE alerts SET is_read = 1")

    # ----- models -----
    def register_model(
        self,
        model_name: str,
        algorithm: str,
        file_path: str,
        metrics: dict,
        feature_importance: dict,
        trained_by: str,
        set_active: bool = True,
    ) -> int:
        with self.connect() as conn:
            if set_active:
                conn.execute("UPDATE model_registry SET is_active = 0")
            cur = conn.execute(
                """
                INSERT INTO model_registry (
                    model_name, algorithm, file_path, metrics_json,
                    feature_importance_json, is_active, trained_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    algorithm,
                    file_path,
                    json.dumps(metrics),
                    json.dumps(feature_importance),
                    1 if set_active else 0,
                    trained_by,
                    now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_active_model(self) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE is_active = 1 "
                "ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def list_models(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM model_registry ORDER BY created_at DESC", conn
            )

    def set_active_model(self, model_id: int) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE model_registry SET is_active = 0")
            conn.execute(
                "UPDATE model_registry SET is_active = 1 WHERE id = ?", (model_id,)
            )

    def get_latest_accuracy(self) -> Optional[float]:
        model = self.get_active_model()
        if not model:
            return None
        metrics = json.loads(model.get("metrics_json") or "{}")
        return metrics.get("accuracy")

    def write_app_log(self, level: str, message: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO app_logs (level, message, created_at) VALUES (?, ?, ?)",
                (level, message, now_iso()),
            )

    def get_app_logs(self, limit: int = 200) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM app_logs ORDER BY created_at DESC LIMIT ?",
                conn,
                params=[limit],
            )


_db: Optional[Database] = None


def get_db() -> Database:
    global _db
    if _db is None:
        _db = Database()
    return _db
