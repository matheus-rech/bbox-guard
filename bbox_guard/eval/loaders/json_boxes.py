"""Load bbox-guard native JSON format.

Expected schema::

    {
        "meta": {"pagesize": [w, h], "origin": "bottom-left", "units": "pt"},
        "boxes": {
            "<key>": {"page": int, "bbox": [x1, y1, x2, y2], "text": str},
            ...
        }
    }
"""
from __future__ import annotations

import json
from typing import Dict


def load_boxes(path: str) -> Dict[str, dict]:
    """Return the ``boxes`` dict from a bbox-guard JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "boxes" not in data:
        raise KeyError(f"Expected top-level 'boxes' key in {path}")
    return data["boxes"]


def load_meta(path: str) -> dict:
    """Return the ``meta`` dict (pagesize, origin, units)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("meta", {})
