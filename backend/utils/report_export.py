from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet


def _safe(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def write_action_report_pdf(records: list[dict[str, Any]], out_path: Path) -> Path:
    """
    Build a PDF report containing actionable rows only.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=landscape(A4),
        leftMargin=10 * mm,
        rightMargin=10 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
    )
    styles = getSampleStyleSheet()
    content = []
    content.append(Paragraph("Election Action Report", styles["Title"]))
    content.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Rows: {len(records)}",
            styles["Normal"],
        )
    )
    content.append(Spacer(1, 6))

    rows = [["Serial", "Name", "House", "Age", "Duplicate", "Anomaly", "Remarks"]]
    for rec in records:
        rows.append(
            [
                _safe(rec.get("serial_no")),
                _safe(rec.get("name")),
                _safe(rec.get("house_no")),
                _safe(rec.get("age")),
                "true" if rec.get("duplicate_flag") else "false",
                "true" if rec.get("anomaly_flag") else "false",
                _safe(rec.get("remarks")),
            ]
        )

    table = Table(
        rows,
        repeatRows=1,
        colWidths=[22 * mm, 44 * mm, 35 * mm, 14 * mm, 20 * mm, 20 * mm, 90 * mm],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    content.append(table)
    doc.build(content)
    return out_path
