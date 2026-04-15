from __future__ import annotations

import re
from typing import Any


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

_FALLBACK_KEY = "__UNSPECIFIED__"
_MIN_USUAL_HOUSEHOLD_SIZE = 8
_HOUSEHOLD_STD_MULTIPLIER = 1.5


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def _resolve_booth_column(records: list[dict[str, Any]]) -> str | None:
    if not records:
        return None
    candidate_keys = {_normalize_header(item) for item in _BOOTH_CANDIDATES}
    for rec in records:
        original = rec.get("original_row_data")
        if not isinstance(original, dict):
            continue
        for key in original.keys():
            if _normalize_header(str(key)) in candidate_keys:
                return str(key)
    return None


def resolve_booth_id(record: dict[str, Any], booth_col: str | None) -> str:
    original = record.get("original_row_data")
    if isinstance(original, dict) and booth_col and booth_col in original:
        value = str(original.get(booth_col, "")).strip()
        if value:
            return value
    if booth_col and booth_col in record:
        value = str(record.get(booth_col, "")).strip()
        if value:
            return value
    return _FALLBACK_KEY


def _is_high_household_row(
    row: dict[str, Any],
    usual_household_threshold: int,
) -> bool:
    household_size = int(row.get("household_size", 0) or 0)
    household_anomaly_flag = bool(row.get("household_anomaly_flag"))
    household_types = {
        str(item).strip().upper()
        for item in (row.get("household_anomaly_types") or [])
        if str(item).strip()
    }
    has_size_signal = "HOUSEHOLD_SIZE_HIGH" in household_types or household_size > usual_household_threshold
    return household_anomaly_flag and has_size_signal


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, variance ** 0.5


def _derive_usual_household_threshold(records: list[dict[str, Any]]) -> int:
    observed_sizes = [
        float(int(row.get("household_size", 0) or 0))
        for row in records
        if int(row.get("household_size", 0) or 0) > 0
    ]
    if len(observed_sizes) < 30:
        return _MIN_USUAL_HOUSEHOLD_SIZE
    mean_size, std_size = _mean_std(observed_sizes)
    return max(
        _MIN_USUAL_HOUSEHOLD_SIZE,
        int(round(mean_size + (_HOUSEHOLD_STD_MULTIPLIER * std_size))),
    )


def _raw_risk_score(duplicate_count: int, repeated_high_household_count: int) -> int:
    # Repeated large households are a stronger risk signal than single anomalies.
    return (duplicate_count * 2) + (repeated_high_household_count * 3)


def compute_booth_insights(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build booth-level intelligence from processed voter rows.
    Risk score is based on repeated high household-size signals + duplicate volume
    and then min-max normalized into 0..100 across booths in the current file.
    """
    if not records:
        return []

    booth_col = _resolve_booth_column(records)
    usual_household_threshold = _derive_usual_household_threshold(records)
    grouped: dict[str, dict[str, int]] = {}
    for row in records:
        booth_id = resolve_booth_id(row, booth_col)
        bucket = grouped.setdefault(
            booth_id,
            {
                "total_voters": 0,
                "duplicate_count": 0,
                "anomaly_count": 0,
                "high_household_count": 0,
            },
        )
        bucket["total_voters"] += 1
        if bool(row.get("duplicate_flag")):
            bucket["duplicate_count"] += 1
        if bool(row.get("anomaly_flag")):
            bucket["anomaly_count"] += 1
        if _is_high_household_row(row, usual_household_threshold):
            bucket["high_household_count"] += 1

    raw_scores: dict[str, int] = {}
    for booth_id, stats in grouped.items():
        raw_scores[booth_id] = _raw_risk_score(
            stats["duplicate_count"],
            stats["high_household_count"],
        )

    score_values = list(raw_scores.values())
    min_score = min(score_values) if score_values else 0
    max_score = max(score_values) if score_values else 0

    insights: list[dict[str, Any]] = []
    for booth_id in sorted(grouped.keys()):
        stats = grouped[booth_id]
        clean_voters = max(
            0,
            stats["total_voters"] - stats["duplicate_count"] - stats["anomaly_count"],
        )
        raw_score = raw_scores.get(booth_id, 0)
        if max_score == min_score:
            normalized = 0 if raw_score == 0 else 100
        else:
            normalized = int(round(((raw_score - min_score) / (max_score - min_score)) * 100))
        insights.append(
            {
                "booth_id": booth_id,
                "total_voters": stats["total_voters"],
                "duplicate_count": stats["duplicate_count"],
                "anomaly_count": stats["anomaly_count"],
                "high_household_count": stats["high_household_count"],
                "usual_household_threshold": usual_household_threshold,
                "clean_voters": clean_voters,
                "risk_score": normalized,
            }
        )
    return insights


def apply_booth_risk_scores(
    records: list[dict[str, Any]],
    insights: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach booth_risk_score to every row based on computed booth insights."""
    if not records:
        return []
    booth_col = _resolve_booth_column(records)
    score_by_booth = {str(item.get("booth_id")): int(item.get("risk_score", 0)) for item in insights}
    updated: list[dict[str, Any]] = []
    for row in records:
        booth_id = resolve_booth_id(row, booth_col)
        next_row = dict(row)
        next_row["booth_risk_score"] = score_by_booth.get(booth_id, 0)
        updated.append(next_row)
    return updated
