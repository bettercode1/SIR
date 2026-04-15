from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from rapidfuzz import fuzz
from services.anomaly import anomaly_detector

# Defaults align with updated requirements.
DEFAULT_NAME_THRESHOLD = 85
DEFAULT_HOUSE_THRESHOLD = 70
DEFAULT_MAX_AGE_DIFF = 2
DEFAULT_MAX_GROUP_SIZE = 5
DEFAULT_MIN_STRONG_MATCHES_PER_GROUP = 2


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    normalized = {_normalize_header(c): c for c in df.columns}
    for cand in candidates:
        key = _normalize_header(cand)
        if key in normalized:
            return normalized[key]
    return None


def _parse_int(value: str | int | float | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _normalize_text(value: str | None) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _normalize_house(value: str | None) -> str:
    """Normalize house numbers for exact-ish comparison."""
    text = _normalize_text(value)
    text = re.sub(r"[\s\-_/]+", "", text)
    return text


@dataclass(frozen=True)
class DuplicateConfig:
    name_threshold: int = DEFAULT_NAME_THRESHOLD
    house_threshold: int = DEFAULT_HOUSE_THRESHOLD
    max_age_diff: int = DEFAULT_MAX_AGE_DIFF
    max_group_size: int = DEFAULT_MAX_GROUP_SIZE
    min_strong_matches_per_group: int = DEFAULT_MIN_STRONG_MATCHES_PER_GROUP


class UnionFind:
    """Disjoint-set for grouping duplicate rows by index."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size
        self.size = [1] * size

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
            self.size[rb] += self.size[ra]
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
            self.size[ra] += self.size[rb]
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
            self.size[ra] += self.size[rb]

    def component_size(self, x: int) -> int:
        return self.size[self.find(x)]


def _name_parts(name: str | None) -> tuple[str, str]:
    tokens = [t for t in _normalize_text(name).split(" ") if t]
    if not tokens:
        return "", ""
    if len(tokens) == 1:
        return tokens[0], tokens[0]
    return tokens[0], tokens[-1]


def _houses_match(
    house_a: str,
    house_b: str,
    raw_a: str,
    raw_b: str,
    cfg: DuplicateConfig,
) -> bool:
    norm_a = _normalize_house(house_a)
    norm_b = _normalize_house(house_b)
    if norm_a and norm_b and norm_a == norm_b:
        return True
    score = fuzz.token_sort_ratio(raw_a or "", raw_b or "")
    return score >= cfg.house_threshold


def _house_similarity(raw_a: str, raw_b: str) -> int:
    return int(fuzz.partial_ratio(raw_a or "", raw_b or ""))


def _ages_compatible(age_a: int | None, age_b: int | None, cfg: DuplicateConfig) -> bool:
    if age_a is None or age_b is None:
        # If age missing, do not block matching on age (still gated by name+house)
        return True
    return abs(age_a - age_b) <= cfg.max_age_diff


def _names_match(name_a: str, name_b: str, cfg: DuplicateConfig) -> tuple[bool, int]:
    score = int(fuzz.token_sort_ratio(name_a or "", name_b or ""))
    # Threshold is inclusive: score must meet or exceed configured cutoff.
    return score >= cfg.name_threshold, score


def build_duplicate_edges(
    rows: list[dict[str, Any]],
    cfg: DuplicateConfig,
) -> tuple[list[tuple[int, int, int]], UnionFind, list[dict[str, Any]]]:
    """
    Compare row pairs and union only strong matches.
    Returns list of edges (i, j, name_score) for score aggregation.
    """
    n = len(rows)
    uf = UnionFind(n)
    edges: list[tuple[int, int, int]] = []
    pair_scores: list[dict[str, Any]] = []

    ages = [r.get("_age") for r in rows]
    names = [str(r.get("_name", "")) for r in rows]
    relatives = [str(r.get("_relative_name", "")) for r in rows]
    houses_raw = [str(r.get("_house_raw", "")) for r in rows]

    for i in range(n):
        for j in range(i + 1, n):
            age_i = ages[i]
            age_j = ages[j]
            if age_i is None or age_j is None:
                continue

            name_score = int(fuzz.token_sort_ratio(names[i] or "", names[j] or ""))
            relative_score = int(
                fuzz.token_sort_ratio(relatives[i] or "", relatives[j] or "")
            )
            house_similarity = int(
                fuzz.partial_ratio(houses_raw[i] or "", houses_raw[j] or "")
            )
            age_diff = abs(age_i - age_j)
            if age_diff <= 2:
                age_score = 100
            elif age_diff <= 5:
                age_score = 80
            elif age_diff <= 10:
                age_score = 60
            else:
                age_score = 30
            pair_scores.append(
                {
                    "i": i,
                    "j": j,
                    "name_score": name_score,
                    "relative_score": relative_score,
                    "house_score": house_similarity,
                    "age_score": age_score,
                    "age_diff": age_diff,
                }
            )

            if name_score < 75:
                continue

            final_score = int(
                round(
                    (0.45 * name_score)
                    + (0.20 * relative_score)
                    + (0.20 * age_score)
                    + (0.15 * house_similarity)
                )
            )

            first_i, last_i = _name_parts(names[i])
            first_j, last_j = _name_parts(names[j])
            if last_i and last_j and last_i == last_j and first_i and first_j and first_i != first_j:
                final_score -= 20

            final_score = max(0, min(100, final_score))

            if final_score <= 75:
                continue

            # Raise classification thresholds to reduce over-grouping.
            if final_score > 92:
                pass
            elif final_score > 85:
                pass
            elif final_score > 75:
                pass
            else:
                continue

            strict_merge = (
                final_score > 90
                or (
                    name_score > 85
                    and relative_score > 80
                    and house_similarity > 60
                )
            )
            if not strict_merge:
                continue

            root_i = uf.find(i)
            root_j = uf.find(j)
            if root_i != root_j:
                # Limit chain explosion for already-large groups.
                if (
                    max(uf.component_size(root_i), uf.component_size(root_j)) > 10
                    and final_score <= 95
                ):
                    continue

            uf.union(i, j)
            edges.append((i, j, final_score))

    return edges, uf, pair_scores


def _components(uf: UnionFind, n: int) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for idx in range(n):
        root = uf.find(idx)
        groups.setdefault(root, []).append(idx)
    return groups


def _group_strong_match_counts(
    uf: UnionFind, edges: list[tuple[int, int, int]]
) -> dict[int, int]:
    counts: dict[int, int] = {}
    for i, j, _ in edges:
        root = uf.find(i)
        if root != uf.find(j):
            continue
        counts[root] = counts.get(root, 0) + 1
    return counts


def _incident_max_scores(n: int, edges: list[tuple[int, int, int]]) -> list[int]:
    best = [0] * n
    for i, j, score in edges:
        if score > best[i]:
            best[i] = score
        if score > best[j]:
            best[j] = score
    return best


def detect_duplicates_from_records(
    records: list[dict[str, Any]],
    cfg: DuplicateConfig | None = None,
) -> list[dict[str, Any]]:
    """
    Run duplicate detection on normalized internal rows and return enriched records.
    Each output item mirrors API contract with original_row_data + duplicate fields.
    """
    cfg = cfg or DuplicateConfig()
    working = _normalize_records_batch(records)
    n = len(working)
    if n == 0:
        return []

    edges, uf, pair_scores = build_duplicate_edges(working, cfg)
    comps = _components(uf, n)
    group_match_counts = _group_strong_match_counts(uf, edges)
    best_scores = _incident_max_scores(n, edges)
    anomaly_by_idx = anomaly_detector.detect(working, pair_scores, comps)

    valid_roots: set[int] = set()
    for root, members in comps.items():
        group_size = len(members)
        strong_match_count = group_match_counts.get(root, 0)
        if 1 < group_size and strong_match_count >= cfg.min_strong_matches_per_group:
            valid_roots.add(root)

    # Stable group ids sorted by minimum serial in group
    duplicate_roots: list[int] = []
    for root, members in comps.items():
        if root in valid_roots and len(members) > 1:
            duplicate_roots.append(root)

    def sort_key(root: int) -> tuple[int, int]:
        serials = [_parse_int(working[i].get("_serial")) for i in comps[root]]
        min_serial = min((s for s in serials if s is not None), default=10**9)
        return (min_serial, root)

    duplicate_roots.sort(key=sort_key)
    root_to_group_id = {
        root: f"DUP_{idx + 1}" for idx, root in enumerate(duplicate_roots)
    }

    output: list[dict[str, Any]] = []
    for idx, src in enumerate(working):
        original = src["_original"]
        serial = _parse_int(src.get("_serial"))
        name = str(src.get("_name", ""))
        house = str(src.get("_house_raw", ""))
        age_val = src.get("_age")

        root = uf.find(idx)
        members = comps[root]
        is_dup = root in valid_roots and len(members) > 1
        group_id = root_to_group_id.get(root) if is_dup else None

        matched_serials: list[int] = []
        if is_dup:
            for other_idx in members:
                if other_idx == idx:
                    continue
                other_serial = _parse_int(working[other_idx].get("_serial"))
                if other_serial is not None:
                    matched_serials.append(other_serial)
            matched_serials.sort()

        row_out: dict[str, Any] = {
            "serial_no": serial,
            "name": name,
            "house_no": house,
            "age": age_val,
            "original_row_data": original,
            "duplicate_flag": is_dup,
            "duplicate_group_id": group_id,
            "matched_with_rows": matched_serials,
            "similarity_score": int(best_scores[idx]) if is_dup else 0,
            "anomaly_flag": bool(anomaly_by_idx.get(idx, {}).get("anomaly_flag")),
            "anomaly_types": list(anomaly_by_idx.get(idx, {}).get("anomaly_types", [])),
            "anomaly_score": int(anomaly_by_idx.get(idx, {}).get("anomaly_score", 0)),
            "household_size": int(anomaly_by_idx.get(idx, {}).get("household_size", 0)),
            "household_anomaly_flag": bool(
                anomaly_by_idx.get(idx, {}).get("household_anomaly_flag", False)
            ),
            "household_anomaly_level": str(
                anomaly_by_idx.get(idx, {}).get("household_anomaly_level", "")
            ),
            "household_anomaly_types": list(
                anomaly_by_idx.get(idx, {}).get("household_anomaly_types", [])
            ),
        }
        output.append(row_out)

    return output


def _resolve_voter_columns(
    df: pd.DataFrame,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
    """Detect likely serial/name/house/age/relative columns once for the whole file."""
    serial_col = _find_column(
        df,
        (
            "serial_no",
            "serial",
            "serial number",
            "sl no",
            "sl_no",
            "sr no",
            "sr_no",
            "क्रमांक",
        ),
    )
    name_col = _find_column(
        df,
        (
            "name",
            "voter name",
            "voter_name",
            "full name",
            "name of voter",
            "मतदाराचे पूर्ण नाव",
        ),
    )
    house_col = _find_column(
        df,
        (
            "house_no",
            "house number",
            "house_no.",
            "house",
            "घर क्रमांक",
        ),
    )
    age_col = _find_column(df, ("age", "वय"))
    relative_col = _find_column(
        df,
        (
            "relative_full_name",
            "relative full name",
            "relative_name",
            "relative name",
            "father_name",
            "father name",
            "husband_name",
            "husband name",
            "mother_name",
            "mother name",
            "नाते नातेवाईक चे पुर्णनांव",
        ),
    )
    gender_col = _find_column(
        df,
        (
            "gender",
            "sex",
            "लिंग",
        ),
    )

    cols = list(df.columns)
    if serial_col is None and cols:
        serial_col = cols[0]
    if name_col is None and len(cols) > 1:
        name_col = cols[1]
    if house_col is None and len(cols) > 2:
        house_col = cols[2]
    if age_col is None and len(cols) > 3:
        age_col = cols[3]

    return serial_col, name_col, house_col, age_col, relative_col, gender_col


def _normalize_records_batch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map CSV rows to internal fields using a single column resolution pass."""
    if not records:
        return []

    df = pd.DataFrame.from_records(records)
    serial_col, name_col, house_col, age_col, relative_col, gender_col = _resolve_voter_columns(df)

    working: list[dict[str, Any]] = []
    for rec in records:
        serial_val = rec.get(serial_col, "") if serial_col else ""
        name_val = rec.get(name_col, "") if name_col else ""
        house_val = rec.get(house_col, "") if house_col else ""
        age_val = rec.get(age_col, "") if age_col else ""
        relative_val = rec.get(relative_col, "") if relative_col else rec.get("relative_full_name", "")
        gender_val = rec.get(gender_col, "") if gender_col else ""
        name_text = str(name_val)
        house_text = str(house_val)
        relative_text = str(relative_val)

        working.append(
            {
                "_original": dict(rec),
                "_serial": serial_val,
                "_name": name_text,
                "_name_norm": _normalize_text(name_text),
                "_relative_name_norm": _normalize_text(relative_text),
                "_house_norm": _normalize_house(house_text),
                "_gender_norm": _normalize_text(str(gender_val)),
                "_house_raw": house_text,
                "_age": _parse_int(age_val),
                "_relative_name": relative_text,
                "_gender": str(gender_val),
            }
        )

    return working


def prepare_records_for_detection(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize a batch of CSV rows for duplicate detection."""
    return _normalize_records_batch(records)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute dashboard meta counts."""
    dup_flags = [bool(r.get("duplicate_flag")) for r in records]
    group_ids = {
        str(r.get("duplicate_group_id"))
        for r in records
        if r.get("duplicate_group_id")
    }
    return {
        "total_records": len(records),
        "total_duplicates_found": sum(1 for f in dup_flags if f),
        "total_duplicate_groups": len(group_ids),
    }
