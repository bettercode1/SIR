from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Paths relative to backend working directory
DATA_DIR = Path("data")
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
INPUT_CSV_PATH = INPUT_DIR / "voters.csv"
OUTPUT_JSON_PATH = OUTPUT_DIR / "processed_data.json"
OBJECTIONS_JSON_PATH = OUTPUT_DIR / "objections.json"
ANOMALIES_JSON_PATH = OUTPUT_DIR / "anomalies.json"
BOOTH_INSIGHTS_JSON_PATH = OUTPUT_DIR / "booth_insights.json"
ROUTES_JSON_PATH = OUTPUT_DIR / "routes.json"
SCHEDULED_SURVEYS_JSON_PATH = OUTPUT_DIR / "scheduled_surveys.json"
REPORT_PDF_PATH = OUTPUT_DIR / "action_report.pdf"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety cap for demo


def ensure_storage_dirs() -> None:
    """Create input/output folders if missing."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)


def write_voters_dataframe(df: pd.DataFrame) -> Path:
    """Write extracted/normalized voter rows to the canonical CSV path."""
    if len(df.columns) == 0:
        raise ValueError("No columns to write")
    ensure_storage_dirs()
    df.to_csv(INPUT_CSV_PATH, index=False, encoding="utf-8-sig")
    return INPUT_CSV_PATH


def save_uploaded_csv(file_bytes: bytes, original_filename: str) -> Path:
    """
    Persist CSV bytes to the canonical input path (always voters.csv).
    Overwrites previous upload per requirements.
    """
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File too large (max {MAX_UPLOAD_BYTES} bytes)")

    ensure_storage_dirs()
    if not original_filename.lower().endswith(".csv"):
        raise ValueError("Only .csv uploads are supported")

    INPUT_CSV_PATH.write_bytes(file_bytes)
    return INPUT_CSV_PATH


def read_voters_csv(path: Path | None = None) -> pd.DataFrame:
    """Load voter CSV with UTF-8 (common for Indian language names)."""
    csv_path = path or INPUT_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found at {csv_path}")

    return pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig").fillna("")


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame rows to plain dicts (JSON-serializable)."""
    # Use string keys as in CSV headers; convert numpy types away
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        item: dict[str, Any] = {}
        for col, val in row.items():
            item[str(col)] = "" if val is None else str(val)
        records.append(item)
    return records


def write_processed_json(payload: dict[str, Any], path: Path | None = None) -> Path:
    """Overwrite processed output JSON."""
    out_path = path or OUTPUT_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def read_processed_json(path: Path | None = None) -> dict[str, Any]:
    """Read processed JSON from disk."""
    out_path = path or OUTPUT_JSON_PATH
    if not out_path.exists():
        return {
            "records": [],
            "meta": {
                "total_records": 0,
                "total_duplicates_found": 0,
                "total_duplicate_groups": 0,
                "total_objections": 0,
                "total_anomalies": 0,
            },
        }
    return json.loads(out_path.read_text(encoding="utf-8"))


def read_objections_json(path: Path | None = None) -> list[dict[str, Any]]:
    """Load classified objections history."""
    out_path = path or OBJECTIONS_JSON_PATH
    if not out_path.exists():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def write_objections_json(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist objections list."""
    out_path = path or OBJECTIONS_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def append_objection_record(input_text: str, category: str) -> list[dict[str, Any]]:
    """Append one objection classification and return the full list."""
    items = read_objections_json()
    items.append({"input_text": input_text, "category": category})
    write_objections_json(items)
    return items


def read_anomalies_json(path: Path | None = None) -> list[dict[str, Any]]:
    """Load booth-level anomaly summaries."""
    out_path = path or ANOMALIES_JSON_PATH
    if not out_path.exists():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def write_anomalies_json(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist anomaly summaries."""
    out_path = path or ANOMALIES_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def read_booth_insights_json(path: Path | None = None) -> list[dict[str, Any]]:
    """Load booth-level intelligence summaries."""
    out_path = path or BOOTH_INSIGHTS_JSON_PATH
    if not out_path.exists():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def write_booth_insights_json(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist booth-level intelligence summaries."""
    out_path = path or BOOTH_INSIGHTS_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def read_routes_json(path: Path | None = None) -> list[dict[str, Any]]:
    """Load previously generated route outputs."""
    out_path = path or ROUTES_JSON_PATH
    if not out_path.exists():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def write_routes_json(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist optimized routes by booth."""
    out_path = path or ROUTES_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def read_scheduled_surveys_json(path: Path | None = None) -> list[dict[str, Any]]:
    """Load scheduled booth surveys."""
    out_path = path or SCHEDULED_SURVEYS_JSON_PATH
    if not out_path.exists():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def write_scheduled_surveys_json(items: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Persist scheduled booth surveys."""
    out_path = path or SCHEDULED_SURVEYS_JSON_PATH
    ensure_storage_dirs()
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
