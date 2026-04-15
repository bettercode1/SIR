from __future__ import annotations

import io
import os
import random
import re
from datetime import date as date_type
from datetime import datetime
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from services import anomaly, booth_insights, nlp, routing
from services.duplicate import (
    DEFAULT_NAME_THRESHOLD,
    DuplicateConfig,
    detect_duplicates_from_records,
    summarize,
)
from utils import file_handler
from utils import pdf_tables
from utils import report_export

app = FastAPI(title="Voter Duplicate Demo", version="1.0.0")

DEFAULT_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)
FRONTEND_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(",")
    if origin.strip()
)
FRONTEND_ORIGIN_REGEX = os.getenv("FRONTEND_ORIGIN_REGEX", r"https://.*\.netlify\.app").strip() or None

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(FRONTEND_ORIGINS),
    allow_origin_regex=FRONTEND_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    file_handler.ensure_storage_dirs()


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1)


class OptimizeRouteRequest(BaseModel):
    booth_id: str = Field(..., min_length=1)


class ScheduleSurveyRequest(BaseModel):
    booth_id: str = Field(..., min_length=1)
    date: str = Field(..., min_length=1)
    time: str | None = None


class CompleteSurveyRequest(BaseModel):
    schedule_id: str = Field(..., min_length=1)


_BOOTH_CANDIDATES: tuple[str, ...] = (
    "booth_id",
    "booth",
    "booth_no",
    "booth number",
    "polling_booth",
    "polling booth",
    "polling station",
    "ps_no",
    "ps no",
    "part_no",
    "part no",
    "area",
    "ward",
    "constituency",
    "ac",
    "बूथ",
    "भाग क्रमांक",
)

_SERIAL_CANDIDATES: tuple[str, ...] = (
    "serial_no",
    "serial number",
    "serial",
    "sl no",
    "sl_no",
    "sr no",
    "sr_no",
    "क्रमांक",
)


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {_normalize_header(col): col for col in columns}
    for cand in candidates:
        key = _normalize_header(cand)
        if key in normalized:
            return normalized[key]
    return None


def ensure_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add or backfill lat/lng by creating booth-wise geographic clusters.
    """
    updated = df.copy()
    lat_col = _find_column(list(updated.columns), ("lat", "latitude"))
    lng_col = _find_column(list(updated.columns), ("lng", "lon", "long", "longitude"))
    booth_col = _find_column(list(updated.columns), _BOOTH_CANDIDATES)

    if lat_col is None:
        lat_col = "lat"
        updated[lat_col] = ""
    if lng_col is None:
        lng_col = "lng"
        updated[lng_col] = ""

    if booth_col is None:
        updated[lat_col] = updated[lat_col].replace("", "18.5204")
        updated[lng_col] = updated[lng_col].replace("", "73.8567")
        return updated

    booth_centers: dict[str, tuple[float, float]] = {}
    for idx, row in updated.iterrows():
        current_lat = str(row.get(lat_col, "")).strip()
        current_lng = str(row.get(lng_col, "")).strip()
        if current_lat and current_lng:
            continue

        booth_id = str(row.get(booth_col, "")).strip() or "__UNSPECIFIED__"
        if booth_id not in booth_centers:
            seed = sum(ord(ch) for ch in booth_id)
            rng = random.Random(seed)
            center_lat = 18.5000 + rng.uniform(-0.15, 0.15)
            center_lng = 73.8500 + rng.uniform(-0.15, 0.15)
            booth_centers[booth_id] = (center_lat, center_lng)

        point_rng = random.Random((sum(ord(ch) for ch in booth_id) * 1000003) + idx)
        center_lat, center_lng = booth_centers[booth_id]
        updated.at[idx, lat_col] = f"{center_lat + point_rng.uniform(-0.0035, 0.0035):.6f}"
        updated.at[idx, lng_col] = f"{center_lng + point_rng.uniform(-0.0035, 0.0035):.6f}"

    return updated


def bootstrap_row_intelligence(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure Level-2 fields exist after duplicate detection."""
    normalized: list[dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        row_anomaly_flag = bool(row.get("anomaly_flag"))
        row["anomaly_flag"] = row_anomaly_flag
        if bool(row.get("duplicate_flag")) and row_anomaly_flag:
            row["remarks"] = "Duplicate Detected; Manual Review Required"
        elif bool(row.get("duplicate_flag")):
            row["remarks"] = "Duplicate Detected"
        elif row_anomaly_flag:
            row["remarks"] = "Manual Review Required"
        else:
            row["remarks"] = ""
        apply_reason_and_confidence(row)
        original = row.get("original_row_data")
        if isinstance(original, dict):
            lat_val = original.get("lat")
            lng_val = original.get("lng")
            row["lat"] = float(lat_val) if lat_val not in (None, "") else None
            row["lng"] = float(lng_val) if lng_val not in (None, "") else None
        normalized.append(row)
    return normalized


def build_full_meta(records: list[dict[str, Any]]) -> dict[str, Any]:
    meta = summarize(records)
    meta["total_objections"] = len(file_handler.read_objections_json())
    meta["total_anomalies"] = sum(
        1 for item in file_handler.read_anomalies_json() if item.get("anomaly_flag")
    )
    return meta


def apply_reason_and_confidence(row: dict[str, Any]) -> None:
    """Add explainability and confidence without changing existing fields."""
    duplicate_flag = bool(row.get("duplicate_flag"))
    anomaly_flag = bool(row.get("anomaly_flag"))

    if duplicate_flag and anomaly_flag:
        row["reason"] = "Duplicate + High Risk"
    elif duplicate_flag:
        row["reason"] = "Duplicate Voter"
    elif anomaly_flag:
        row["reason"] = "High Voter Density"
    else:
        row["reason"] = "Clean"

    score = 0
    if duplicate_flag:
        score += 60
    if anomaly_flag:
        score += 40
    row["confidence_score"] = min(score, 100)


def execute_anomaly_update() -> dict[str, Any]:
    """Recompute booth anomalies, persist JSON, and merge row-level flags."""
    data = file_handler.read_processed_json()
    records: list[dict[str, Any]] = list(data.get("records", []))
    if not records:
        file_handler.write_anomalies_json([])
        data["records"] = []
        data["meta"] = build_full_meta([])
        file_handler.write_processed_json(data)
        return {"anomalies": [], "meta": data["meta"]}

    booth_col = anomaly.booth_column_for_records(records)
    anomalies = anomaly.detect_booth_anomalies(records)
    file_handler.write_anomalies_json(anomalies)

    anomaly_booths = {
        str(item.get("booth_id", "")).strip()
        for item in anomalies
        if bool(item.get("anomaly_flag"))
    }

    updated: list[dict[str, Any]] = []
    rows_marked_anomaly = 0
    for row in records:
        next_row = dict(row)
        booth_id = anomaly.resolve_booth_id(next_row, booth_col)
        next_row["booth_id"] = booth_id

        row_anomaly_flag = booth_id in anomaly_booths
        next_row["anomaly_flag"] = row_anomaly_flag
        if row_anomaly_flag:
            rows_marked_anomaly += 1

        duplicate_flag = bool(next_row.get("duplicate_flag"))
        if duplicate_flag and row_anomaly_flag:
            next_row["remarks"] = "Duplicate + High Risk Area"
        elif duplicate_flag:
            next_row["remarks"] = "Duplicate Detected"
        elif row_anomaly_flag:
            next_row["remarks"] = "High Voter Density"
        else:
            next_row["remarks"] = "Clean"

        apply_reason_and_confidence(next_row)
        updated.append(next_row)

    print(f"[anomaly] total booths: {len(anomalies)}")
    print(f"[anomaly] anomaly booths count: {len(anomaly_booths)}")
    print(f"[anomaly] rows marked as anomaly: {rows_marked_anomaly}")

    insights = booth_insights.compute_booth_insights(updated)
    file_handler.write_booth_insights_json(insights)
    updated = booth_insights.apply_booth_risk_scores(updated, insights)
    data["records"] = updated
    data["meta"] = build_full_meta(updated)
    file_handler.write_processed_json(data)
    return {"anomalies": anomalies, "booth_insights": insights, "meta": data["meta"]}


def is_actionable_row(row: dict[str, Any]) -> bool:
    """Rows shown for operations: duplicates, anomalies, or rows with remarks."""
    return bool(row.get("duplicate_flag") or row.get("anomaly_flag") or str(row.get("remarks", "")).strip())


@app.post("/upload")
async def upload_csv(
    file: UploadFile = File(...),
    name_threshold: int = Form(default=DEFAULT_NAME_THRESHOLD),
) -> dict:
    """
    Accept voter CSV, XLSX, or PDF (table extracted via pdfplumber), persist to data/input/voters.csv,
    process, write JSON output.
    name_threshold: fuzzy name match cutoff (token_sort_ratio), default 85.
    """
    try:
        cfg = DuplicateConfig(name_threshold=int(name_threshold))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid name_threshold") from None

    if not file.filename:
        raise HTTPException(status_code=400, detail="A file is required")

    name_lower = file.filename.lower()
    if not (
        name_lower.endswith(".csv")
        or name_lower.endswith(".xlsx")
        or name_lower.endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Upload a .csv, .xlsx, or a .pdf with an extractable text table.",
        )

    raw = await file.read()
    source = "csv"
    try:
        if name_lower.endswith(".csv"):
            file_handler.save_uploaded_csv(raw, file.filename)
            df = file_handler.read_voters_csv()
        elif name_lower.endswith(".xlsx"):
            source = "excel"
            try:
                df = pd.read_excel(io.BytesIO(raw), dtype=str, engine="openpyxl").fillna("")
            except Exception as exc:  # noqa: BLE001
                raise ValueError("Could not parse Excel file. Please upload a valid .xlsx.") from exc
            df = ensure_coordinates(df)
            file_handler.write_voters_dataframe(df)
        else:
            source = "pdf+llm"
            header_hint = (
                "SRNO., घर क्रमांक, मतदार चे पुर्णनांव, "
                "नाते नातेवाईक चे पुर्णनांव, लिंग, वय, ओळख पत्र क्रमांक"
            )
            try:
                page_texts = pdf_tables.extract_pdf_text_pages(raw)
                llm_rows = nlp.extract_voter_rows_from_pages(page_texts, header_hint=header_hint)
                df = pdf_tables.dataframe_from_llm_rows(llm_rows)
            except Exception:
                # Backup path: deterministic table extraction when LLM can't parse enough text.
                source = "pdf"
                df = pdf_tables.dataframe_from_pdf_bytes(raw)
            df = ensure_coordinates(df)
            file_handler.write_voters_dataframe(df)
        if name_lower.endswith(".csv"):
            df = ensure_coordinates(df)
            file_handler.write_voters_dataframe(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        records = file_handler.dataframe_to_records(df)
        processed = detect_duplicates_from_records(records, cfg)
        processed = bootstrap_row_intelligence(processed)
        meta = build_full_meta(processed)
        payload = {"records": processed, "meta": meta}
        file_handler.write_processed_json(payload)
        file_handler.write_anomalies_json([])
        file_handler.write_booth_insights_json([])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface processing errors to client
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc

    return {
        "status": "ok",
        "source": source,
        "input_path": str(file_handler.INPUT_CSV_PATH.resolve()),
        "output_path": str(file_handler.OUTPUT_JSON_PATH.resolve()),
        "meta": meta,
    }


@app.get("/duplicates")
def get_duplicates() -> dict:
    """Return only rows flagged as duplicates."""
    data = file_handler.read_processed_json()
    records = data.get("records", [])
    dupes = [r for r in records if r.get("duplicate_flag")]
    meta = build_full_meta(records)
    return {"records": dupes, "meta": meta}


@app.get("/processed-data")
def get_processed_data() -> dict:
    """Return the full processed dataset plus summary meta."""
    data = file_handler.read_processed_json()
    records = data.get("records", [])
    data["meta"] = build_full_meta(records)
    return data


@app.get("/download-output-pdf")
def download_output_pdf() -> FileResponse:
    """Generate and download PDF containing actionable rows only."""
    data = file_handler.read_processed_json()
    records = data.get("records", [])
    actionable = [row for row in records if is_actionable_row(row)]
    if not actionable:
        raise HTTPException(status_code=400, detail="No actionable rows to export.")
    out_path = report_export.write_action_report_pdf(actionable, file_handler.REPORT_PDF_PATH)
    return FileResponse(
        path=str(out_path),
        media_type="application/pdf",
        filename="action_report.pdf",
    )


@app.post("/classify")
def classify_objection_endpoint(body: ClassifyRequest) -> dict:
    """Classify a free-text objection with hosted LLM and persist the result."""
    cleaned = body.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="text is required")
    try:
        category = nlp.classify_objection(cleaned)
    except Exception as exc:  # noqa: BLE001
        print(f"[nlp] classify endpoint fallback: {exc}")
        category = "Data Error"

    file_handler.append_objection_record(cleaned, category)
    data = file_handler.read_processed_json()
    data["meta"] = build_full_meta(data.get("records", []))
    file_handler.write_processed_json(data)
    return {"category": category}


@app.get("/objections")
def list_objections() -> dict:
    """Return all AI-classified objections."""
    return {"objections": file_handler.read_objections_json()}


@app.get("/anomalies")
def get_anomalies() -> dict:
    """Run booth-level anomaly detection and return the summary table."""
    payload = execute_anomaly_update()
    return {"anomalies": payload["anomalies"], "meta": payload["meta"]}


@app.get("/booth-insights")
def get_booth_insights() -> dict:
    """Return booth-level intelligence and count of high-risk booths."""
    insights = file_handler.read_booth_insights_json()
    high_risk_count = sum(1 for item in insights if int(item.get("risk_score", 0)) > 60)
    return {"booth_insights": insights, "high_risk_booths": high_risk_count}


@app.post("/run-analysis")
def run_analysis() -> dict:
    """Explicitly rerun anomaly detection and refresh processed_data.json."""
    payload = execute_anomaly_update()
    return {
        "status": "ok",
        "anomalies": payload["anomalies"],
        "booth_insights": payload["booth_insights"],
        "meta": payload["meta"],
    }


@app.post("/optimize-route")
def optimize_route_endpoint(body: OptimizeRouteRequest) -> dict:
    data = file_handler.read_processed_json()
    records: list[dict[str, Any]] = list(data.get("records", []))
    if not records:
        raise HTTPException(status_code=400, detail="No processed records available. Upload data first.")

    booth_col = booth_insights._resolve_booth_column(records)  # noqa: SLF001
    serial_col = _find_column(
        list(records[0].get("original_row_data", {}).keys()) if records else [],
        _SERIAL_CANDIDATES,
    )

    requested_booth = body.booth_id.strip()
    points: list[dict[str, Any]] = []
    for row in records:
        if booth_insights.resolve_booth_id(row, booth_col) != requested_booth:
            continue
        lat_val = row.get("lat")
        lng_val = row.get("lng")
        if lat_val in (None, "") or lng_val in (None, ""):
            continue
        original = row.get("original_row_data")
        serial_no = row.get("serial_no")
        if serial_no in (None, "") and isinstance(original, dict) and serial_col:
            serial_no = original.get(serial_col)
        points.append({"serial_no": serial_no, "lat": float(lat_val), "lng": float(lng_val)})

    if not points:
        raise HTTPException(status_code=404, detail=f"No route points found for booth {requested_booth}.")

    ordered_route = routing.optimize_route(points)
    routes_data = file_handler.read_routes_json()
    routes_data = [item for item in routes_data if str(item.get("booth_id")) != requested_booth]
    routes_data.append({"booth_id": requested_booth, "route": ordered_route})
    file_handler.write_routes_json(routes_data)

    return {
        "booth_id": requested_booth,
        "route": ordered_route,
        "total_points": len(ordered_route),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.get("/")
def root() -> dict:
    """Basic service metadata for quick browser checks."""
    return {"service": "voter-duplicate-backend", "status": "ok", "health_path": "/health"}


@app.post("/schedule-survey")
def schedule_survey(body: ScheduleSurveyRequest) -> dict:
    booth_id = body.booth_id.strip()
    date_raw = body.date.strip()
    time_raw = body.time.strip() if isinstance(body.time, str) else ""

    if not booth_id:
        raise HTTPException(status_code=400, detail="booth_id is required")
    try:
        parsed_date = date_type.fromisoformat(date_raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="date must be in YYYY-MM-DD format") from exc

    surveys = file_handler.read_scheduled_surveys_json()
    schedule_record = {
        "schedule_id": str(uuid4()),
        "booth_id": booth_id,
        "date": parsed_date.isoformat(),
        "time": time_raw or None,
        "status": "pending",
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "completed_at": None,
    }
    surveys.append(schedule_record)
    file_handler.write_scheduled_surveys_json(surveys)
    return {"status": "ok", "schedule": schedule_record}


@app.get("/schedule-survey")
def get_scheduled_surveys() -> dict:
    surveys = file_handler.read_scheduled_surveys_json()
    normalized: list[dict[str, Any]] = []
    for item in surveys:
        normalized.append(
            {
                "schedule_id": str(item.get("schedule_id", "")).strip(),
                "booth_id": str(item.get("booth_id", "")).strip(),
                "date": str(item.get("date", "")).strip(),
                "time": str(item.get("time", "")).strip() if item.get("time") else None,
                "status": "completed" if str(item.get("status", "")).strip().lower() == "completed" else "pending",
                "created_at": item.get("created_at"),
                "completed_at": item.get("completed_at"),
            }
        )
    normalized.sort(key=lambda x: (x.get("date") or "", x.get("time") or ""))
    return {"schedules": normalized}


@app.post("/complete-survey")
def complete_survey(body: CompleteSurveyRequest) -> dict:
    schedule_id = body.schedule_id.strip()
    if not schedule_id:
        raise HTTPException(status_code=400, detail="schedule_id is required")

    surveys = file_handler.read_scheduled_surveys_json()
    updated_record: dict[str, Any] | None = None
    for index, item in enumerate(surveys):
        if str(item.get("schedule_id", "")).strip() != schedule_id:
            continue
        next_item = dict(item)
        next_item["status"] = "completed"
        next_item["completed_at"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        surveys[index] = next_item
        updated_record = next_item
        break

    if updated_record is None:
        raise HTTPException(status_code=404, detail="Scheduled survey not found")

    file_handler.write_scheduled_surveys_json(surveys)
    return {"status": "ok", "schedule": updated_record}
