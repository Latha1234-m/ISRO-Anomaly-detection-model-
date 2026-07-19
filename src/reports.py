"""PDF / CSV report generation for anomaly detection results."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import REPORTS_DIR
from src.utils import logger, now_iso


def export_csv(df: pd.DataFrame, filename: Optional[str] = None) -> tuple[str, bytes]:
    filename = filename or f"predictions_{now_iso().replace(' ', '_').replace(':', '')}.csv"
    path = Path(REPORTS_DIR) / filename
    df.to_csv(path, index=False)
    return filename, path.read_bytes()


def export_processed_dataset(df: pd.DataFrame, filename: Optional[str] = None) -> tuple[str, bytes]:
    filename = filename or f"processed_{now_iso().replace(' ', '_').replace(':', '')}.csv"
    path = Path(REPORTS_DIR) / filename
    df.to_csv(path, index=False)
    return filename, path.read_bytes()


def generate_pdf_report(
    predictions: pd.DataFrame,
    metrics: Optional[dict] = None,
    recommendations: Optional[list[str]] = None,
    model_name: str = "N/A",
) -> tuple[str, bytes]:
    """Create a downloadable PDF summary report."""
    filename = f"isro_anomaly_report_{now_iso().replace(' ', '_').replace(':', '')}.pdf"
    path = Path(REPORTS_DIR) / filename

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="ISRO Thermal Anomaly Report")
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        textColor=colors.HexColor("#1B4F72"),
        spaceAfter=12,
    )
    body = styles["BodyText"]

    story = []
    story.append(Paragraph("ISRO Satellite Thermal Anomaly Detection Report", title_style))
    story.append(Paragraph(f"Generated: {now_iso()} UTC", body))
    story.append(Paragraph(f"Model: {model_name}", body))
    story.append(Spacer(1, 0.2 * inch))

    total = len(predictions)
    anom = int((predictions.get("prediction") == "Anomaly").sum()) if total else 0
    normal = total - anom
    story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    story.append(Paragraph(f"Total records analyzed: {total}", body))
    story.append(Paragraph(f"Normal: {normal} | Anomalies: {anom}", body))
    story.append(Spacer(1, 0.15 * inch))

    if metrics:
        story.append(Paragraph("<b>Performance Metrics</b>", styles["Heading2"]))
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            if key in metrics and metrics[key] is not None:
                story.append(Paragraph(f"{key.replace('_', ' ').title()}: {metrics[key]:.4f}", body))
        story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("<b>Prediction Results (sample)</b>", styles["Heading2"]))
    cols = [
        c
        for c in ["log_id", "timestamp", "satellite_id", "prediction", "confidence"]
        if c in predictions.columns
    ]
    sample = predictions[cols].head(25)
    table_data = [cols] + sample.astype(str).values.tolist()
    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4F72")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF2F8")]),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("<b>Recommendations</b>", styles["Heading2"]))
    recs = recommendations or [
        "Inspect flagged thermal subsystems before the next orbit pass.",
        "Cross-validate anomalous sensors with redundant telemetry channels.",
        "Retrain the model after confirming ground-truth labels for new anomalies.",
        "Escalate HIGH severity alerts to mission operations.",
    ]
    for rec in recs:
        story.append(Paragraph(f"• {rec}", body))

    story.append(Spacer(1, 0.25 * inch))
    story.append(
        Paragraph(
            "This report includes prediction results, confidence scores, timestamps, "
            "and operational recommendations for further inspection.",
            body,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    path.write_bytes(pdf_bytes)
    logger.info("PDF report generated: %s", path)
    return filename, pdf_bytes


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
