"""Generate synthetic ISRO satellite thermal log sample data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURE_COLUMNS, SAMPLE_DATA_PATH


def generate_sample_thermal_logs(
    n_samples: int = 500,
    anomaly_ratio: float = 0.12,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    satellites = ["INSAT-3D", "CARTOSAT-3", "RISAT-2B", "EOS-04", "OCEANSAT-3"]
    sensors = ["THM-A1", "THM-A2", "THM-B1", "THM-B2", "THM-C1"]
    orbits = ["LEO", "GEO", "SSO"]

    timestamps = pd.date_range("2025-01-01", periods=n_samples, freq="15min")
    n_anom = int(n_samples * anomaly_ratio)
    anomaly_idx = set(rng.choice(n_samples, size=n_anom, replace=False))

    rows = []
    for i in range(n_samples):
        is_anom = i in anomaly_idx
        base = {
            "temp_sensor_1": rng.normal(28, 2.5),
            "temp_sensor_2": rng.normal(30, 2.2),
            "temp_sensor_3": rng.normal(27, 2.0),
            "temp_sensor_4": rng.normal(29, 2.4),
            "battery_temp": rng.normal(25, 1.8),
            "solar_panel_temp": rng.normal(45, 4.0),
            "payload_temp": rng.normal(22, 1.5),
            "ambient_temp": rng.normal(18, 3.0),
        }
        if is_anom:
            spike_cols = rng.choice(FEATURE_COLUMNS, size=rng.integers(2, 5), replace=False)
            for col in spike_cols:
                base[col] += rng.choice([-1, 1]) * rng.uniform(12, 28)

        rows.append(
            {
                "log_id": f"TL-{i+1:06d}",
                "timestamp": timestamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                "satellite_id": rng.choice(satellites),
                "sensor_id": rng.choice(sensors),
                "orbit_mode": rng.choice(orbits),
                **{k: round(float(v), 3) for k, v in base.items()},
                "is_anomaly": int(is_anom),
            }
        )

    df = pd.DataFrame(rows)
    # Inject a few missing values / duplicates for preprocessing demo
    for col in rng.choice(FEATURE_COLUMNS, size=3, replace=False):
        miss_idx = rng.choice(n_samples, size=5, replace=False)
        df.loc[miss_idx, col] = np.nan
    df = pd.concat([df, df.iloc[[10, 20]]], ignore_index=True)
    return df


def ensure_sample_data(path: Path = SAMPLE_DATA_PATH) -> Path:
    path = Path(path)
    if not path.exists():
        df = generate_sample_thermal_logs()
        df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = ensure_sample_data()
    print(f"Sample data written to {out}")
