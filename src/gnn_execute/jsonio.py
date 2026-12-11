"""Strict JSON for scientific inputs and native evidence."""

import json
import math
from typing import Any


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError(f"duplicate JSON key: {name}")
        obj[name] = value
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def loads(raw: str | bytes) -> Any:
    return json.loads(
        raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite
    )
