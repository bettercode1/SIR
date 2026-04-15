from __future__ import annotations

import io
import json
import re
from typing import Any

import pandas as pd
import pdfplumber


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().replace("\n", " ")
    return text


def _dedupe_columns(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in names:
        base = raw.strip() if raw.strip() else "column"
        count = seen.get(base, 0)
        seen[base] = count + 1
        out.append(base if count == 0 else f"{base}_{count}")
    return out


def _normalize_header_name(name: str) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-_/.]+", "", text)
    return text


_CANONICAL_HEADER_MAP: dict[str, tuple[str, ...]] = {
    "serial_no": ("serialno", "serialnumber", "serial", "srno", "slno", "क्रमांक", "srno."),
    "name": ("name", "votername", "fullname", "मतदाराचेनाव", "मतदारचेपुर्णनांव", "नाव"),
    "house_no": ("houseno", "housenumber", "house", "घरक्रमांक", "घरक्रमांकमतदारचे"),
    "relative_name": ("नातेनातेवाईकचेपुर्णनांव", "नातेवाईकचेपुर्णनांव", "relative", "fathername"),
    "gender": ("लिंग", "लाग", "gender", "sex"),
    "voter_id": ("ओळखपत्रक्रमांक", "ओळखपत्र", "epic", "voterid", "id"),
    "age": ("age", "वय", "वयो"),
    "booth_id": ("booth", "boothid", "boothno", "partno", "ward", "area", "बूथ", "भागक्रमांक"),
}


def _canonicalize_columns(columns: list[str]) -> list[str]:
    out: list[str] = []
    for col in columns:
        n = _normalize_header_name(col)
        mapped = None
        for canonical, aliases in _CANONICAL_HEADER_MAP.items():
            if n in aliases:
                mapped = canonical
                break
        out.append(mapped or str(col).strip())
    return _dedupe_columns(out)


def _table_to_dataframe(table: list[list[Any]]) -> pd.DataFrame | None:
    if not table or len(table) < 2:
        return None
    header_cells = [_clean_cell(c) for c in table[0]]
    if not any(header_cells):
        return None
    headers = [h if h else f"column_{idx}" for idx, h in enumerate(header_cells)]
    headers = _canonicalize_columns(headers)
    rows: list[list[str]] = []
    for raw_row in table[1:]:
        cells = [_clean_cell(c) for c in raw_row]
        if len(cells) < len(headers):
            cells.extend([""] * (len(headers) - len(cells)))
        elif len(cells) > len(headers):
            cells = cells[: len(headers)]
        if any(cells):
            rows.append(cells)
    if not rows:
        return None
    return pd.DataFrame(rows, columns=headers)


def _merge_all_groups(groups: dict[tuple[str, ...], list[pd.DataFrame]]) -> pd.DataFrame:
    merged_parts: list[pd.DataFrame] = []
    for dfs in groups.values():
        merged_parts.append(pd.concat(dfs, ignore_index=True))
    if not merged_parts:
        raise ValueError("No mergeable table groups found in PDF.")
    combined = pd.concat(merged_parts, ignore_index=True)
    combined = combined.drop_duplicates().reset_index(drop=True)
    return combined


def extract_pdf_text(file_bytes: bytes, max_chars: int = 120000) -> str:
    """Extract plain text from all pages (best effort) for fallback parsing."""
    try:
        pdf_file = pdfplumber.open(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Could not open PDF. The file may be corrupt or not a PDF.") from exc

    chunks: list[str] = []
    with pdf_file as pdf:
        for page in pdf.pages:
            text = (page.extract_text() or "").strip()
            if text:
                chunks.append(text)
            if sum(len(c) for c in chunks) >= max_chars:
                break
    return "\n\n".join(chunks)[:max_chars]


def extract_pdf_text_pages(
    file_bytes: bytes,
    max_pages: int = 500,
    max_chars_per_page: int = 2800,
) -> list[str]:
    """Extract page-wise text chunks for low-token LLM parsing."""
    try:
        pdf_file = pdfplumber.open(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Could not open PDF. The file may be corrupt or not a PDF.") from exc

    pages: list[str] = []
    with pdf_file as pdf:
        for idx, page in enumerate(pdf.pages):
            if idx >= max_pages:
                break
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text[:max_chars_per_page])
    return pages


def dataframe_from_llm_json(text: str) -> pd.DataFrame:
    """
    Parse LLM output JSON array into a DataFrame.
    Expected shape: [{"serial_no":"...", "name":"...", ...}, ...]
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM fallback output was not valid JSON.") from exc
    if not isinstance(payload, list):
        raise ValueError("LLM fallback output must be a JSON array.")
    rows: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        row = {str(k): "" if v is None else str(v) for k, v in item.items()}
        if any(str(v).strip() for v in row.values()):
            rows.append(row)
    if not rows:
        raise ValueError("LLM fallback returned no usable rows.")
    df = pd.DataFrame(rows).fillna("")
    df.columns = _canonicalize_columns([str(c) for c in df.columns])
    return df.astype(str)


def dataframe_from_llm_rows(rows: list[dict[str, str]]) -> pd.DataFrame:
    """Convert parsed LLM row objects into normalized dataframe."""
    if not rows:
        raise ValueError("No rows returned by Ollama extraction.")
    df = pd.DataFrame(rows).fillna("")
    df.columns = _canonicalize_columns([str(c) for c in df.columns])
    # remove obviously empty rows and duplicates
    value_cols = [c for c in ("serial_no", "name", "house_no", "voter_id") if c in df.columns]
    if value_cols:
        keep_mask = df[value_cols].apply(lambda row: any(str(x).strip() for x in row), axis=1)
        df = df[keep_mask]
    df = df.drop_duplicates().reset_index(drop=True)
    return df.astype(str)


def dataframe_from_pdf_bytes(file_bytes: bytes) -> pd.DataFrame:
    """
    Extract voter-style tables from a PDF and merge all detected table groups.
    Supports Marathi/English header aliases for key voter fields.
    """
    groups: dict[tuple[str, ...], list[pd.DataFrame]] = {}

    try:
        pdf_file = pdfplumber.open(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Could not open PDF. The file may be corrupt or not a PDF.") from exc

    with pdf_file as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                df = _table_to_dataframe(table)
                if df is None or df.empty:
                    continue
                key = tuple(str(c) for c in df.columns)
                groups.setdefault(key, []).append(df)

    if not groups:
        raise ValueError(
            "No tables found in the PDF. The file may be scanned images only, or tables are not "
            "detectable. Try a text-based PDF, or export the list to CSV from the source application."
        )

    all_rows = _merge_all_groups(groups)
    return all_rows.astype(str).fillna("")
