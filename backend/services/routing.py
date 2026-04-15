from __future__ import annotations

import math
from typing import Any


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    lat_a = float(a["lat"])
    lng_a = float(a["lng"])
    lat_b = float(b["lat"])
    lng_b = float(b["lng"])
    return math.sqrt((lat_a - lat_b) ** 2 + (lng_a - lng_b) ** 2)


def optimize_route(locations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build an ordered route using nearest-neighbor traversal.
    The first input point is used as the start position.
    """
    if not locations:
        return []

    pending = [dict(item) for item in locations]
    route: list[dict[str, Any]] = []
    current = pending.pop(0)
    route.append(current)

    while pending:
        next_idx = min(range(len(pending)), key=lambda idx: _distance(current, pending[idx]))
        current = pending.pop(next_idx)
        route.append(current)

    return [
        {
            "step": idx + 1,
            "serial_no": point.get("serial_no"),
            "lat": float(point["lat"]),
            "lng": float(point["lng"]),
        }
        for idx, point in enumerate(route)
    ]
