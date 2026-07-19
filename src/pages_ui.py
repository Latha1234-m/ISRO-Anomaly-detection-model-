"""Streamlit page implementations for ISRO Thermal Watch."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import FEATURE_COLUMNS, MODEL_OPTIONS, SAMPLE_DATA_PATH
from src.alerts import alert_summary_text, show_unread_alerts
from src.auth import current_user, is_admin
from src.database import get_db
from src.ml_models import AnomalyModelManager, explain_record
from src.preprocessing import (
    create_anomaly_labels_if_missing,
    load_uploaded_file,
    preprocess_dataframe,
    validate_upload,
)
from src.reports import (
    dataframe_to_csv_bytes,
    export_csv,
    export_processed_dataset,
    generate_pdf_report,
)
from src.sample_data import ensure_sample_data
from src.ui import brand_header, metric_strip, page_title
from src.utils import logger, log_exception
from src.visualization import (
    box_plot,
    confusion_matrix_chart,
    correlation_matrix,
    dashboard_metric_gauges,
    feature_importance_chart,
    heatmap,
    histogram,
    prediction_distribution,
    roc_curve_chart,
    scatter_plot,
    sensor_comparison,
    temperature_vs_time,
    trend_analysis,
)


def _init_session_defaults() -> None:
    defaults = {
        "uploaded_df": None,
        "preprocess_result": None,
        "train_result": None,
        "last_predictions": None,
        "loaded_model_payload": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_login() -> None:
    from src.auth import authenticate, login_user

    brand_header("Secure mission access")
    st.markdown('<div class="login-panel">', unsafe_allow_html=True)
    st.subheader("Sign in")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            ok, user, msg = authenticate(username, password)
            if ok and user:
                login_user(user)
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
    st.info("Demo accounts — admin / admin123  ·  analyst / analyst123")
    st.markdown("</div>", unsafe_allow_html=True)


def page_dashboard() -> None:
    _init_session_defaults()
    page_title("Mission Dashboard", "Live statistics from thermal logs and predictions")
    show_unread_alerts()

    db = get_db()
    stats = db.count_logs()
    accuracy = db.get_latest_accuracy()
    acc_txt = f"{accuracy*100:.1f}%" if accuracy is not None else "—"

    metric_strip(
        [
            ("Total Thermal Logs", str(stats["total_logs"])),
            ("Normal Predictions", str(stats["pred_normal"])),
            ("Anomalous Predictions", str(stats["pred_anomalous"])),
            ("Model Accuracy", acc_txt),
        ]
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        latest = db.latest_predictions(12)
        st.markdown("##### Latest Predictions")
        if latest.empty:
            st.info("No predictions yet. Upload data and run detection.")
        else:
            st.dataframe(
                latest[
                    [
                        "log_id",
                        "satellite_id",
                        "prediction",
                        "confidence",
                        "model_name",
                        "created_at",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
    with c2:
        st.plotly_chart(dashboard_metric_gauges(accuracy), use_container_width=True)
        active = db.get_active_model()
        if active:
            st.caption(f"Active model: **{active['model_name']}** ({active['algorithm']})")
        else:
            st.caption("No active model. Train one under Model Training.")


def page_upload() -> None:
    _init_session_defaults()
    page_title("Thermal Log Upload", "CSV and Excel uploads with schema validation")

    ensure_sample_data()
    st.download_button(
        "Download sample thermal logs (CSV)",
        data=Path(SAMPLE_DATA_PATH).read_bytes(),
        file_name="sample_thermal_logs.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload satellite thermal log file",
        type=["csv", "xlsx"],
        help="Required columns: timestamp + sensor temperatures",
    )
    if uploaded is None:
        return

    try:
        df = load_uploaded_file(uploaded)
    except Exception as exc:  # noqa: BLE001
        log_exception("upload", exc)
        st.error(f"Failed to read file: {exc}")
        return

    ok, msg = validate_upload(df)
    if not ok:
        st.error(msg)
        return

    st.success(msg)
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    st.caption(f"Showing first rows · total rows: {len(df)}")

    user = current_user() or {}
    if st.button("Save upload to database", type="primary"):
        try:
            upload_id = get_db().save_upload(
                filename=uploaded.name,
                uploaded_by=user.get("username", "unknown"),
                df=df,
                status="uploaded",
            )
            st.session_state["uploaded_df"] = df
            st.success(f"Saved upload #{upload_id} with {len(df)} rows.")
            get_db().write_app_log("INFO", f"Upload saved: {uploaded.name} ({len(df)} rows)")
        except Exception as exc:  # noqa: BLE001
            log_exception("save_upload", exc)
            st.error(f"Could not save upload: {exc}")

    if st.session_state.get("uploaded_df") is None:
        st.session_state["uploaded_df"] = df


def page_preprocess() -> None:
    _init_session_defaults()
    page_title("Data Preprocessing", "Clean, normalize, and encode thermal logs")

    df = st.session_state.get("uploaded_df")
    if df is None:
        # fall back to DB or sample
        db_logs = get_db().get_thermal_logs(limit=2000)
        if not db_logs.empty:
            df = db_logs
            st.info("Using thermal logs from database.")
        else:
            ensure_sample_data()
            df = pd.read_csv(SAMPLE_DATA_PATH)
            st.info("Using sample dataset. Upload your own logs for production use.")

    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    if st.button("Run preprocessing", type="primary"):
        with st.spinner("Cleaning and normalizing..."):
            try:
                result = preprocess_dataframe(df, fit=True)
                st.session_state["preprocess_result"] = result
                st.success("Preprocessing complete.")
            except Exception as exc:  # noqa: BLE001
                log_exception("preprocess", exc)
                st.error(f"Preprocessing failed: {exc}")
                return

    result = st.session_state.get("preprocess_result")
    if not result:
        return

    s = result.summary
    metric_strip(
        [
            ("Rows before", str(s["rows_before"])),
            ("Rows after", str(s["rows_after"])),
            ("Missing handled", str(s["missing_values_handled"])),
            ("Features", str(len(s["features"]))),
        ]
    )
    st.json(s)
    st.markdown("##### Cleaned dataset preview")
    st.dataframe(result.cleaned.head(50), use_container_width=True, hide_index=True)

    fname, raw = export_processed_dataset(result.cleaned)
    st.download_button(
        "Download processed dataset (CSV)",
        data=raw,
        file_name=fname,
        mime="text/csv",
    )


def page_train() -> None:
    _init_session_defaults()
    page_title("Model Training", "Train and save anomaly detection models")

    algorithm = st.selectbox("Select machine learning model", MODEL_OPTIONS)
    model_name = st.text_input("Model name (optional)", placeholder="e.g. rf_mission_v1")

    result = st.session_state.get("preprocess_result")
    if result is None:
        ensure_sample_data()
        raw = pd.read_csv(SAMPLE_DATA_PATH)
        raw = create_anomaly_labels_if_missing(raw)
        result = preprocess_dataframe(raw, fit=True)
        st.session_state["preprocess_result"] = result
        st.info("No preprocessed session data — training on sample thermal logs.")

    cleaned = create_anomaly_labels_if_missing(result.cleaned)
    y = cleaned["is_anomaly"].astype(int)
    X = result.features

    if st.button("Train model", type="primary"):
        manager = AnomalyModelManager()
        with st.spinner(f"Training {algorithm}..."):
            try:
                train_result = manager.train(
                    X, y, algorithm=algorithm, model_name=model_name or None
                )
                st.session_state["train_result"] = train_result
                payload = manager.load(train_result.model_path)
                payload["model_path"] = train_result.model_path
                payload["scaler"] = result.scaler
                payload["encoders"] = result.encoders
                st.session_state["loaded_model_payload"] = payload

                user = current_user() or {}
                get_db().register_model(
                    model_name=Path(train_result.model_path).stem,
                    algorithm=algorithm,
                    file_path=train_result.model_path,
                    metrics=train_result.metrics,
                    feature_importance=train_result.feature_importance,
                    trained_by=user.get("username", "unknown"),
                    set_active=True,
                )
                # persist preprocessor with model
                import joblib

                joblib.dump(payload, train_result.model_path)
                st.success(f"Model trained and saved: {train_result.model_path}")
            except Exception as exc:  # noqa: BLE001
                log_exception("train", exc)
                st.error(f"Training failed: {exc}")
                return

    train_result = st.session_state.get("train_result")
    if not train_result:
        return

    m = train_result.metrics
    metric_strip(
        [
            ("Accuracy", f"{m['accuracy']:.3f}"),
            ("Precision", f"{m['precision']:.3f}"),
            ("Recall", f"{m['recall']:.3f}"),
            ("F1-Score", f"{m['f1_score']:.3f}"),
        ]
    )
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            confusion_matrix_chart(train_result.confusion), use_container_width=True
        )
    with c2:
        st.plotly_chart(
            feature_importance_chart(train_result.feature_importance),
            use_container_width=True,
        )
    if train_result.roc.get("fpr"):
        st.plotly_chart(
            roc_curve_chart(
                train_result.roc["fpr"],
                train_result.roc["tpr"],
                m.get("roc_auc"),
            ),
            use_container_width=True,
        )
    st.markdown("##### Classification Report")
    st.code(train_result.report)


def page_predict() -> None:
    _init_session_defaults()
    page_title("Real-Time Anomaly Detection", "Predict on newly uploaded thermal logs")

    db = get_db()
    manager = AnomalyModelManager()

    # Model load / selection
    models = db.list_models()
    payload = st.session_state.get("loaded_model_payload")
    if payload is None:
        active = db.get_active_model()
        if active and Path(active["file_path"]).exists():
            payload = manager.load(active["file_path"])
            payload["model_path"] = active["file_path"]
            st.session_state["loaded_model_payload"] = payload

    if not models.empty:
        options = {
            f"{r['model_name']} ({r['algorithm']})"
            + (" ★" if r["is_active"] else ""): r
            for _, r in models.iterrows()
        }
        choice = st.selectbox("Load saved model", list(options.keys()))
        if st.button("Load selected model"):
            row = options[choice]
            if not Path(row["file_path"]).exists():
                st.error("Model file missing on disk.")
            else:
                payload = manager.load(row["file_path"])
                payload["model_path"] = row["file_path"]
                st.session_state["loaded_model_payload"] = payload
                db.set_active_model(int(row["id"]))
                st.success(f"Loaded {row['model_name']}")
                st.rerun()

    if payload is None:
        st.warning("No trained model available. Train a model first.")
        return

    source = st.radio(
        "Prediction source",
        ["Current uploaded / preprocessed data", "Upload new file", "Sample data"],
        horizontal=True,
    )

    df = None
    if source == "Upload new file":
        up = st.file_uploader("New thermal logs", type=["csv", "xlsx"], key="pred_up")
        if up:
            try:
                df = load_uploaded_file(up)
                ok, msg = validate_upload(df)
                if not ok:
                    st.error(msg)
                    return
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                return
    elif source == "Sample data":
        ensure_sample_data()
        df = pd.read_csv(SAMPLE_DATA_PATH)
    else:
        prep = st.session_state.get("preprocess_result")
        if prep is not None:
            df = prep.cleaned
        else:
            df = st.session_state.get("uploaded_df")
            if df is None:
                logs = db.get_thermal_logs(limit=1000)
                df = logs if not logs.empty else None

    if df is None:
        st.info("Provide data to run predictions.")
        return

    if st.button("Run prediction", type="primary"):
        with st.spinner("Detecting anomalies..."):
            try:
                scaler = payload.get("scaler")
                encoders = payload.get("encoders")
                prep = preprocess_dataframe(df, scaler=scaler, encoders=encoders, fit=scaler is None)
                meta_cols = [
                    c
                    for c in ["log_id", "timestamp", "satellite_id", "sensor_id"]
                    if c in prep.cleaned.columns
                ]
                meta = prep.cleaned[meta_cols]
                pred = manager.predict(payload, prep.features, meta)

                importance = payload.get("feature_importance") or {}
                explanations = []
                snapshots = []
                for i, row in prep.cleaned.iterrows():
                    snap = {c: float(row[c]) if c in row and pd.notna(row[c]) else None for c in FEATURE_COLUMNS if c in prep.cleaned.columns}
                    snapshots.append(snap)
                for i, (_, prow) in enumerate(pred.predictions.iterrows()):
                    explanations.append(
                        explain_record(
                            snapshots[i] if i < len(snapshots) else {},
                            importance,
                            prow["prediction"],
                        )
                    )

                pred.predictions["explanation"] = explanations
                records = []
                for i, (_, r) in enumerate(pred.predictions.iterrows()):
                    records.append(
                        {
                            "log_id": r.get("log_id"),
                            "timestamp": str(r.get("timestamp")),
                            "satellite_id": r.get("satellite_id"),
                            "sensor_id": r.get("sensor_id"),
                            "prediction": r.get("prediction"),
                            "confidence": float(r.get("confidence", 0)),
                            "model_name": pred.model_name,
                            "explanation": r.get("explanation"),
                            "feature_snapshot": snapshots[i] if i < len(snapshots) else {},
                        }
                    )
                user = current_user() or {}
                db.save_predictions(records, created_by=user.get("username", "unknown"))
                st.session_state["last_predictions"] = pred.predictions
                n_anom = int((pred.predictions["prediction"] == "Anomaly").sum())
                st.success(alert_summary_text(n_anom))
                if n_anom:
                    st.warning(
                        "Anomaly alerts generated. Recommend further inspection of flagged records."
                    )
            except Exception as exc:  # noqa: BLE001
                log_exception("predict", exc)
                st.error(f"Prediction failed: {exc}")
                return

    preds = st.session_state.get("last_predictions")
    if preds is None:
        return

    st.plotly_chart(prediction_distribution(preds), use_container_width=True)

    def _highlight(row):
        if row.get("prediction") == "Anomaly":
            return ["background-color: rgba(231,76,60,0.25)"] * len(row)
        return [""] * len(row)

    display_cols = [
        c
        for c in [
            "log_id",
            "timestamp",
            "satellite_id",
            "sensor_id",
            "prediction",
            "confidence",
            "explanation",
        ]
        if c in preds.columns
    ]
    st.dataframe(
        preds[display_cols].style.apply(_highlight, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download prediction results (CSV)",
        data=dataframe_to_csv_bytes(preds),
        file_name="prediction_results.csv",
        mime="text/csv",
    )


def page_explain() -> None:
    _init_session_defaults()
    page_title("Explainable AI", "Why a record was classified as an anomaly")

    preds = st.session_state.get("last_predictions")
    if preds is None or preds.empty:
        preds = get_db().latest_predictions(100)
        if not preds.empty and "explanation" in preds.columns:
            st.info("Showing explanations from recent prediction history.")
        else:
            st.info("Run predictions first to see explanations.")
            return

    anomalies = preds[preds["prediction"] == "Anomaly"] if "prediction" in preds.columns else preds
    if anomalies.empty:
        st.success("No anomalous records in the current set.")
        return

    options = anomalies["log_id"].astype(str).tolist()
    selected = st.selectbox("Select anomalous record", options)
    row = anomalies[anomalies["log_id"].astype(str) == selected].iloc[0]
    st.markdown(f"**Prediction:** {row.get('prediction')}  ·  **Confidence:** {row.get('confidence')}")
    st.write(row.get("explanation") or "No explanation stored.")

    importance = {}
    active = get_db().get_active_model()
    if active:
        importance = json.loads(active.get("feature_importance_json") or "{}")
    train_result = st.session_state.get("train_result")
    if train_result:
        importance = train_result.feature_importance or importance

    if importance:
        st.plotly_chart(feature_importance_chart(importance), use_container_width=True)
        st.markdown("##### Most influential sensor values")
        top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:8]
        st.table(pd.DataFrame(top, columns=["Feature", "Importance"]))


def page_visualize() -> None:
    _init_session_defaults()
    page_title("Data Visualization", "Interactive thermal analytics")

    prep = st.session_state.get("preprocess_result")
    preds = st.session_state.get("last_predictions")
    if prep is not None:
        df = prep.cleaned.copy()
    else:
        df = st.session_state.get("uploaded_df")
        if df is None:
            ensure_sample_data()
            df = pd.read_csv(SAMPLE_DATA_PATH)

    if preds is not None and "log_id" in df.columns and "log_id" in preds.columns:
        df = df.merge(
            preds[["log_id", "prediction", "confidence"]],
            on="log_id",
            how="left",
        )

    chart = st.selectbox(
        "Chart type",
        [
            "Temperature vs Time",
            "Sensor Comparison",
            "Heatmap",
            "Histogram",
            "Scatter Plot",
            "Box Plot",
            "Correlation Matrix",
            "Trend Analysis",
        ],
    )
    sensor = st.selectbox("Primary sensor", [c for c in FEATURE_COLUMNS if c in df.columns])

    try:
        if chart == "Temperature vs Time":
            fig = temperature_vs_time(df, sensor)
        elif chart == "Sensor Comparison":
            fig = sensor_comparison(df)
        elif chart == "Heatmap":
            fig = heatmap(df)
        elif chart == "Histogram":
            fig = histogram(df, sensor)
        elif chart == "Scatter Plot":
            ycol = st.selectbox(
                "Y sensor",
                [c for c in FEATURE_COLUMNS if c in df.columns and c != sensor],
            )
            fig = scatter_plot(df, sensor, ycol)
        elif chart == "Box Plot":
            fig = box_plot(df)
        elif chart == "Correlation Matrix":
            fig = correlation_matrix(df)
        else:
            fig = trend_analysis(df, sensor)

        st.plotly_chart(fig, use_container_width=True)

        # Export chart as PNG via kaleido if available; else HTML
        html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
        st.download_button(
            "Download visualization (HTML)",
            data=html_bytes,
            file_name=f"{chart.replace(' ', '_').lower()}.html",
            mime="text/html",
        )
    except Exception as exc:  # noqa: BLE001
        log_exception("visualize", exc)
        st.error(f"Could not render chart: {exc}")


def page_evaluate() -> None:
    _init_session_defaults()
    page_title("Performance Evaluation", "Accuracy, precision, recall, ROC, confusion matrix")

    train_result = st.session_state.get("train_result")
    active = get_db().get_active_model()

    if train_result is None and active:
        st.info(
            f"Session metrics unavailable. Active model **{active['model_name']}** "
            "metrics from registry:"
        )
        metrics = json.loads(active.get("metrics_json") or "{}")
        if metrics:
            metric_strip(
                [
                    ("Accuracy", f"{metrics.get('accuracy', 0):.3f}"),
                    ("Precision", f"{metrics.get('precision', 0):.3f}"),
                    ("Recall", f"{metrics.get('recall', 0):.3f}"),
                    ("F1-Score", f"{metrics.get('f1_score', 0):.3f}"),
                ]
            )
            importance = json.loads(active.get("feature_importance_json") or "{}")
            if importance:
                st.plotly_chart(feature_importance_chart(importance), use_container_width=True)
        return

    if train_result is None:
        st.warning("Train a model to view evaluation charts.")
        return

    m = train_result.metrics
    metric_strip(
        [
            ("Accuracy", f"{m['accuracy']:.3f}"),
            ("Precision", f"{m['precision']:.3f}"),
            ("Recall", f"{m['recall']:.3f}"),
            ("F1-Score", f"{m['f1_score']:.3f}"),
        ]
    )
    if m.get("roc_auc") is not None:
        st.caption(f"ROC-AUC: {m['roc_auc']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(confusion_matrix_chart(train_result.confusion), use_container_width=True)
    with c2:
        if train_result.roc.get("fpr"):
            st.plotly_chart(
                roc_curve_chart(train_result.roc["fpr"], train_result.roc["tpr"], m.get("roc_auc")),
                use_container_width=True,
            )
    st.markdown("##### Classification Report")
    st.code(train_result.report)


def page_alerts() -> None:
    page_title("Alert Generation", "Warnings when anomalies are detected")
    db = get_db()
    alerts = db.get_alerts(limit=200)
    unread = db.get_alerts(unread_only=True, limit=200)

    metric_strip(
        [
            ("Total Alerts", str(len(alerts))),
            ("Unread", str(len(unread))),
            ("Severity", "HIGH"),
            ("Action", "Inspect"),
        ]
    )

    if st.button("Mark all as read"):
        db.mark_alerts_read()
        st.success("All alerts marked as read.")
        st.rerun()

    if alerts.empty:
        st.info("No alerts yet.")
        return

    for _, a in alerts.iterrows():
        icon = "🔴" if not a["is_read"] else "⚪"
        with st.expander(f"{icon} [{a['severity']}] {a['message']} — {a['created_at']}"):
            st.write(a["recommendation"])
            st.caption(f"Prediction ID: {a['prediction_id']}")


def page_reports() -> None:
    page_title("Report Generation", "Downloadable PDF and CSV reports")
    db = get_db()
    preds = st.session_state.get("last_predictions")
    if preds is None or (hasattr(preds, "empty") and preds.empty):
        preds = db.get_predictions(limit=500)

    if preds.empty:
        st.info("No prediction results available for reporting.")
        return

    st.dataframe(preds.head(50), use_container_width=True, hide_index=True)

    active = db.get_active_model()
    metrics = json.loads(active["metrics_json"]) if active else None
    model_name = active["model_name"] if active else "N/A"

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Generate PDF report", type="primary"):
            try:
                fname, raw = generate_pdf_report(
                    preds, metrics=metrics, model_name=model_name
                )
                st.download_button(
                    "Download PDF",
                    data=raw,
                    file_name=fname,
                    mime="application/pdf",
                )
                st.success(f"Report ready: {fname}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"PDF generation failed: {exc}")
    with c2:
        fname, raw = export_csv(preds)
        st.download_button(
            "Download CSV report",
            data=raw,
            file_name=fname,
            mime="text/csv",
        )


def page_history() -> None:
    page_title("Detection History", "Search, filter, delete, and export past predictions")
    db = get_db()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        search = st.text_input("Search", placeholder="log / satellite / sensor")
    with c2:
        status = st.selectbox("Prediction status", ["All", "Normal", "Anomaly"])
    with c3:
        satellite = st.text_input("Satellite ID")
    with c4:
        sensor = st.text_input("Sensor ID")

    d1, d2 = st.columns(2)
    with d1:
        date_from = st.text_input("Date from (YYYY-MM-DD)", "")
    with d2:
        date_to = st.text_input("Date to (YYYY-MM-DD)", "")

    sort_col = st.selectbox(
        "Sort by",
        ["created_at", "timestamp", "confidence", "satellite_id", "prediction"],
    )
    ascending = st.checkbox("Ascending", value=False)

    df = db.get_predictions(
        search=search or None,
        satellite_id=satellite or None,
        sensor_id=sensor or None,
        status=status,
        date_from=date_from or None,
        date_to=date_to or None,
        limit=5000,
    )
    if not df.empty and sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=ascending)

    st.dataframe(df, use_container_width=True, hide_index=True)

    if not df.empty:
        st.download_button(
            "Export history (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name="detection_history.csv",
            mime="text/csv",
        )
        ids = st.multiselect(
            "Select records to delete",
            options=df["id"].tolist(),
            format_func=lambda i: f"#{i}",
        )
        if st.button("Delete selected", type="secondary") and ids:
            n = db.delete_predictions(ids)
            st.success(f"Deleted {n} record(s).")
            st.rerun()


def page_models() -> None:
    page_title("Model Management", "Select, retrain, save, and load models")
    db = get_db()
    models = db.list_models()
    if models.empty:
        st.info("No saved models yet. Train one under Model Training.")
    else:
        st.dataframe(
            models[
                [
                    "id",
                    "model_name",
                    "algorithm",
                    "is_active",
                    "trained_by",
                    "created_at",
                    "file_path",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        model_id = st.number_input("Activate model ID", min_value=1, step=1)
        if st.button("Set active model"):
            db.set_active_model(int(model_id))
            st.success(f"Model {model_id} is now active.")
            st.rerun()

    st.markdown("---")
    st.markdown("Use **Model Training** to retrain and save a new model version.")


def page_admin() -> None:
    page_title("System Administration", "Logs, database health, and secure access")
    if not is_admin():
        st.error("Administrator role required.")
        return

    db = get_db()
    ok, msg = db.check_connectivity()
    if ok:
        st.success(msg)
    else:
        st.error(msg)

    st.markdown("##### Registered users")
    st.dataframe(pd.DataFrame(db.list_users()), use_container_width=True, hide_index=True)

    st.markdown("##### Application logs (database)")
    st.dataframe(db.get_app_logs(150), use_container_width=True, hide_index=True)

    from config import APP_LOG_PATH

    if Path(APP_LOG_PATH).exists():
        st.markdown("##### File log tail")
        lines = Path(APP_LOG_PATH).read_text(encoding="utf-8", errors="ignore").splitlines()[-80:]
        st.code("\n".join(lines) or "(empty)")

    st.caption("Stored credentials are bcrypt-hashed. Session access is restricted to authenticated users.")


PAGES = {
    "Dashboard": page_dashboard,
    "Upload Logs": page_upload,
    "Preprocessing": page_preprocess,
    "Model Training": page_train,
    "Anomaly Detection": page_predict,
    "Explainable AI": page_explain,
    "Visualization": page_visualize,
    "Performance": page_evaluate,
    "Alerts": page_alerts,
    "Reports": page_reports,
    "Detection History": page_history,
    "Model Management": page_models,
    "Administration": page_admin,
}
