"""Application configuration for ISRO Thermal Anomaly Detection."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
EXPORTS_DIR = BASE_DIR / "exports"
ASSETS_DIR = BASE_DIR / "assets"

DB_PATH = DATA_DIR / "isro_anomaly.db"
APP_LOG_PATH = LOGS_DIR / "application.log"
SAMPLE_DATA_PATH = DATA_DIR / "sample_thermal_logs.csv"

SESSION_SECRET = "isro-thermal-anomaly-session-key"

DEFAULT_ADMIN = {
    "username": "admin",
    "password": "admin123",
    "full_name": "System Administrator",
    "role": "admin",
}

DEFAULT_USER = {
    "username": "analyst",
    "password": "analyst123",
    "full_name": "Thermal Analyst",
    "role": "analyst",
}

SUPPORTED_UPLOAD_TYPES = ["csv", "xlsx"]
MAX_UPLOAD_MB = 50

FEATURE_COLUMNS = [
    "temp_sensor_1",
    "temp_sensor_2",
    "temp_sensor_3",
    "temp_sensor_4",
    "battery_temp",
    "solar_panel_temp",
    "payload_temp",
    "ambient_temp",
]

CATEGORICAL_COLUMNS = ["satellite_id", "orbit_mode"]
ID_COLUMNS = ["log_id", "timestamp", "satellite_id", "sensor_id"]
TARGET_COLUMN = "is_anomaly"

MODEL_OPTIONS = [
    "Random Forest",
    "XGBoost",
    "Isolation Forest",
    "One-Class SVM",
]

# Space / mission visual theme (not purple / cream / newspaper)
THEME = {
    "primary": "#00C2A8",
    "secondary": "#1B4F72",
    "bg": "#0B1420",
    "surface": "#132033",
    "text": "#E8EEF5",
    "muted": "#8BA0B5",
    "danger": "#E74C3C",
    "warning": "#F39C12",
    "success": "#27AE60",
}

for path in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR, EXPORTS_DIR, ASSETS_DIR):
    path.mkdir(parents=True, exist_ok=True)
