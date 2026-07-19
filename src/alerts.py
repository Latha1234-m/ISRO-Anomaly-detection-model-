"""Alert helpers for anomaly notifications."""

from __future__ import annotations

import streamlit as st

from src.database import get_db


def show_unread_alerts(limit: int = 5) -> None:
    db = get_db()
    alerts = db.get_alerts(unread_only=True, limit=limit)
    if alerts.empty:
        return
    st.warning(
        f"⚠ {len(alerts)} unread anomaly alert(s). "
        "Open **Alerts** for details and recommended inspection actions."
    )


def alert_summary_text(n_anomalies: int) -> str:
    if n_anomalies <= 0:
        return "No anomalies detected in the latest prediction batch."
    return (
        f"{n_anomalies} anomal{'y' if n_anomalies == 1 else 'ies'} detected. "
        "Warning notifications have been generated. Recommend further inspection "
        "of flagged thermal sensors and related satellite subsystems."
    )
