from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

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
ANOMALY_SCORE_STEP = 20
ANOMALY_SCORE_CAP = 100


def _normalize_text(value: str | None) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def _last_name(value: str | None) -> str:
    parts = [part for part in _normalize_text(value).split(" ") if part]
    if not parts:
        return ""
    return parts[-1]


def _names_differ_strongly(name_a: str | None, name_b: str | None) -> bool:
    last_a = _last_name(name_a)
    last_b = _last_name(name_b)
    if not last_a or not last_b:
        return False
    if last_a == last_b:
        return False
    return int(fuzz.ratio(last_a, last_b)) < 35


def _distinct_non_empty(values: list[str]) -> set[str]:
    return {v for v in values if v}


def _relative_names_highly_inconsistent(values: list[str], household_size: int) -> bool:
    non_empty = [value for value in values if value]
    if not non_empty:
        return False
    unique_count = len(set(non_empty))
    return (unique_count / max(1, household_size)) > 0.6


class anomaly_detector:
    """Rule-based anomaly detector that runs after duplicate grouping."""

    @staticmethod
    def detect(
        rows: list[dict[str, Any]],
        pair_scores: list[dict[str, Any]],
        groups: dict[int, list[int]],
    ) -> dict[int, dict[str, Any]]:
        by_row: dict[int, set[str]] = {idx: set() for idx in range(len(rows))}
        household_by_row: dict[int, set[str]] = {idx: set() for idx in range(len(rows))}
        household_size_by_row: dict[int, int] = {idx: 0 for idx in range(len(rows))}
        household_level_by_row: dict[int, str] = {idx: "" for idx in range(len(rows))}

        house_groups: dict[str, list[int]] = {}
        for idx, row in enumerate(rows):
            house_id = str(row.get("_house_norm", "")).strip()
            if not house_id:
                continue
            house_groups.setdefault(house_id, []).append(idx)

        household_sizes = [len(member_indices) for member_indices in house_groups.values()]
        mean_household = 0.0
        std_household = 0.0
        if len(household_sizes) >= 30:
            mean_household, std_household = _mean_std([float(size) for size in household_sizes])

        for pair in pair_scores:
            i = int(pair["i"])
            j = int(pair["j"])
            name_score = int(pair.get("name_score", 0))
            relative_score = int(pair.get("relative_score", 0))
            house_score = int(pair.get("house_score", 0))
            age_score = int(pair.get("age_score", 0))
            age_diff = int(pair.get("age_diff", 0))

            # A. Name mismatch in same context.
            if name_score < 60 and house_score > 80 and age_score > 80:
                by_row[i].add("NAME_MISMATCH_SAME_CONTEXT")
                by_row[j].add("NAME_MISMATCH_SAME_CONTEXT")

            # B. Identity pattern conflict (last-name and relation mismatch).
            if (
                name_score < 65
                and relative_score < 50
                and _names_differ_strongly(rows[i].get("_name_norm"), rows[j].get("_name_norm"))
            ):
                by_row[i].add("IDENTITY_PATTERN_CONFLICT")
                by_row[j].add("IDENTITY_PATTERN_CONFLICT")

            # C. Age outlier in same-name pairs.
            if name_score > 85 and age_diff > 15:
                by_row[i].add("AGE_OUTLIER")
                by_row[j].add("AGE_OUTLIER")

            # D. House conflict for strongly matching names.
            if name_score > 85 and house_score < 40:
                by_row[i].add("HOUSE_CONFLICT")
                by_row[j].add("HOUSE_CONFLICT")

            # E. Relation conflict for strongly matching names.
            if name_score > 85 and relative_score < 50:
                by_row[i].add("RELATION_CONFLICT")
                by_row[j].add("RELATION_CONFLICT")

        for member_indices in house_groups.values():
            household_size = len(member_indices)
            if household_size <= 8:
                continue

            level = "HIGH" if household_size > 12 else "MEDIUM"
            household_flags: set[str] = set()
            if household_size > 12:
                household_flags.add("HOUSEHOLD_SIZE_HIGH")
            else:
                household_flags.add("HOUSEHOLD_SIZE_MEDIUM")

            last_names = [_last_name(rows[idx].get("_name_norm")) for idx in member_indices]
            unique_last_names = _distinct_non_empty(last_names)
            diversity_ratio = len(unique_last_names) / max(1, household_size)
            relative_names = [str(rows[idx].get("_relative_name_norm", "")) for idx in member_indices]
            relative_inconsistent = _relative_names_highly_inconsistent(relative_names, household_size)

            if diversity_ratio > 0.5 or relative_inconsistent:
                household_flags.add("HOUSEHOLD_DIVERSITY_CONFLICT")
                level = "HIGH"

            if std_household > 0 and household_size > (mean_household + (2 * std_household)):
                household_flags.add("HOUSEHOLD_STATISTICAL_OUTLIER")
                level = "HIGH"

            for idx in member_indices:
                household_by_row[idx].update(household_flags)
                household_size_by_row[idx] = household_size
                household_level_by_row[idx] = level

        # F. Group inconsistency post Union-Find grouping.
        for member_indices in groups.values():
            if len(member_indices) <= 5:
                continue

            ages = [rows[idx].get("_age") for idx in member_indices if rows[idx].get("_age") is not None]
            houses = _distinct_non_empty([str(rows[idx].get("_house_norm", "")) for idx in member_indices])
            relatives = _distinct_non_empty(
                [str(rows[idx].get("_relative_name_norm", "")) for idx in member_indices]
            )

            age_inconsistent = False
            if ages:
                age_inconsistent = (max(ages) - min(ages)) > 15

            house_inconsistent = len(houses) > max(2, int(math.ceil(len(member_indices) * 0.6)))
            relative_inconsistent = len(relatives) > max(2, int(math.ceil(len(member_indices) * 0.6)))

            if age_inconsistent or house_inconsistent or relative_inconsistent:
                for idx in member_indices:
                    by_row[idx].add("GROUP_INCONSISTENT")

        result: dict[int, dict[str, Any]] = {}
        for idx, anomaly_types in by_row.items():
            household_types = sorted(household_by_row[idx])
            combined_types = sorted(set(anomaly_types).union(household_types))
            anomaly_score = min(len(combined_types) * ANOMALY_SCORE_STEP, ANOMALY_SCORE_CAP)
            result[idx] = {
                "anomaly_flag": bool(combined_types),
                "anomaly_types": combined_types,
                "anomaly_score": anomaly_score,
                "household_size": int(household_size_by_row[idx]),
                "household_anomaly_flag": bool(household_types),
                "household_anomaly_level": household_level_by_row[idx],
                "household_anomaly_types": household_types,
            }
        return result


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    normalized = {_normalize_header(c): c for c in df.columns}
    for cand in candidates:
        key = _normalize_header(cand)
        if key in normalized:
            return normalized[key]
    return None


def _resolve_booth_column(records: list[dict[str, Any]]) -> str | None:
    if not records:
        return None
    originals = [r.get("original_row_data") or {} for r in records]
    df = pd.DataFrame.from_records(originals)
    if df.empty or len(df.columns) == 0:
        return None
    return _find_column(df, _BOOTH_CANDIDATES)


def resolve_booth_id(record: dict[str, Any], booth_col: str | None) -> str:
    original = record.get("original_row_data") or {}
    if booth_col and booth_col in original:
        val = str(original.get(booth_col, "")).strip()
        if val:
            return val
    if booth_col and booth_col in record:
        val = str(record.get(booth_col, "")).strip()
        if val:
            return val
    return _FALLBACK_KEY


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def detect_booth_anomalies(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Group voters by booth/area when a column is detected; compute z-scores on counts.
    Marks anomaly when |z-score| > 1.0 for demo-friendly visibility.
    """
    if not records:
        return []

    booth_col = _resolve_booth_column(records)
    counts: dict[str, int] = {}
    for rec in records:
        booth_id = resolve_booth_id(rec, booth_col)
        counts[booth_id] = counts.get(booth_id, 0) + 1

    voter_counts = [float(c) for c in counts.values()]
    mean, std = _mean_std(voter_counts)

    results: list[dict[str, Any]] = []
    for booth_id in sorted(counts.keys()):
        voter_count = counts[booth_id]
        if std > 0:
            z_score = (float(voter_count) - mean) / std
        else:
            z_score = 0.0
        results.append(
            {
                "booth_id": booth_id,
                "voter_count": int(voter_count),
                "z_score": round(z_score, 4),
                "anomaly_flag": bool(abs(z_score) > 1.0),
            }
        )
    if results and not any(item.get("anomaly_flag") for item in results):
        max_item = max(results, key=lambda item: abs(float(item.get("z_score", 0))))
        max_item["anomaly_flag"] = True
    return results


def build_remarks(duplicate_flag: bool, anomaly_flag: bool) -> str:
    parts: list[str] = []
    if duplicate_flag:
        parts.append("Duplicate Detected")
    if anomaly_flag:
        parts.append("High Voter Density")
    return "; ".join(parts)


def apply_anomaly_insights(
    records: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
    booth_col: str | None,
) -> list[dict[str, Any]]:
    anomalous_booths = {a["booth_id"] for a in anomalies if a.get("anomaly_flag")}
    updated: list[dict[str, Any]] = []
    for rec in records:
        new_rec = dict(rec)
        booth_id = resolve_booth_id(rec, booth_col)
        anomaly_flag = booth_id in anomalous_booths
        new_rec["anomaly_flag"] = anomaly_flag
        new_rec["remarks"] = build_remarks(bool(new_rec.get("duplicate_flag")), anomaly_flag)
        updated.append(new_rec)
    return updated


def booth_column_for_records(records: list[dict[str, Any]]) -> str | None:
    return _resolve_booth_column(records)
