from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas import Metric


def write_csv_outputs(real: pd.DataFrame, synthetic: pd.DataFrame, job_dir: Path) -> dict[str, Path]:
    job_dir.mkdir(parents=True, exist_ok=True)
    synthetic_path = job_dir / "synthetic.csv"
    augmented_path = job_dir / "augmented.csv"
    synthetic.to_csv(synthetic_path, index=False)
    pd.concat([real, synthetic], ignore_index=True).to_csv(augmented_path, index=False)
    return {"synthetic": synthetic_path, "augmented": augmented_path}


def write_pdf_report(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    metrics: list[Metric],
    model_used: str,
    job_dir: Path,
) -> Path:
    report_path = job_dir / "validation_report.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    story = [
        Paragraph("AIKosh Validation Report", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"Model used: {model_used}", styles["BodyText"]),
        Paragraph(f"Rows generated: {len(synthetic):,}", styles["BodyText"]),
        Paragraph(f"Source shape: {len(real):,} rows x {len(real.columns):,} columns", styles["BodyText"]),
        Spacer(1, 0.25 * inch),
        Paragraph("Quality Metrics", styles["Heading2"]),
        metric_table(metrics),
        Spacer(1, 0.25 * inch),
        Paragraph("Column Summary", styles["Heading2"]),
        column_table(real, synthetic),
        Spacer(1, 0.25 * inch),
        Paragraph("Recommendations", styles["Heading2"]),
        Paragraph(
            "Review columns with low similarity before using this dataset in downstream workflows. "
            "For high-stakes use cases, run domain-specific privacy checks and utility testing against a target model.",
            styles["BodyText"],
        ),
    ]

    doc.build(story)
    return report_path


def metric_table(metrics: list[Metric]) -> Table:
    rows = [["Metric", "Value", "Status"]]
    rows.extend([[metric.label, f"{metric.value}{metric.unit}", metric.status.title()] for metric in metrics])
    table = Table(rows, colWidths=[2.9 * inch, 1.5 * inch, 1.2 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16302b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d8dedb")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8f6")]),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def column_table(real: pd.DataFrame, synthetic: pd.DataFrame) -> Table:
    rows = [["Column", "Real Missing", "Synthetic Missing", "Real Unique", "Synthetic Unique"]]
    for column in real.columns[:18]:
        rows.append(
            [
                str(column)[:28],
                f"{real[column].isna().mean() * 100:.1f}%",
                f"{synthetic[column].isna().mean() * 100:.1f}%",
                f"{real[column].nunique(dropna=True):,}",
                f"{synthetic[column].nunique(dropna=True):,}",
            ]
        )
    table = Table(rows, colWidths=[1.8 * inch, 1.0 * inch, 1.2 * inch, 1.0 * inch, 1.1 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b53")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d8dedb")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table

