"""Unified loader registry.

Loaders convert engine-specific output into the canonical bbox-guard format::

    {
        "meta": {"pagesize": [w, h], "origin": "bottom-left", "units": "pt"},
        "boxes": {
            "<key>": {"page": int, "bbox": [x1, y1, x2, y2], "text": str},
            ...
        }
    }

Usage::

    from bbox_guard.eval.loaders import load, detect_format

    fmt = detect_format("output.tei.xml")
    boxes = load("output.tei.xml", fmt=fmt)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Literal, Optional

from .json_boxes import load_boxes as _load_json
from .grobid import load_grobid_tei as _load_grobid
from .nougat import load_nougat as _load_nougat
from .marker import load_marker as _load_marker

Format = Literal["json", "grobid", "nougat", "marker"]


def detect_format(path: str) -> Format:
    """Heuristic format detection from file extension / content."""
    p = Path(path)
    suffix = p.suffix.lower()
    name = p.name.lower()

    # TEI XML → GROBID
    if suffix == ".xml" or "tei" in name:
        return "grobid"

    if suffix == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return "json"

        # Marker v2: list of page dicts with "blocks"
        if isinstance(data, list) and len(data) > 0 and "blocks" in data[0]:
            return "marker"

        # Marker v2 alternative: dict with "pages" key
        if isinstance(data, dict) and "pages" in data:
            return "marker"

        # Nougat: has "predictions" key or list of {"text":..., "bboxes":...}
        if isinstance(data, dict) and "predictions" in data:
            return "nougat"
        if isinstance(data, list) and len(data) > 0 and "bboxes" in data[0]:
            return "nougat"

        # Default JSON (bbox-guard native format)
        return "json"

    if suffix == ".mmd":  # Nougat markdown
        return "nougat"

    return "json"


_LOADERS = {
    "json": _load_json,
    "grobid": _load_grobid,
    "nougat": _load_nougat,
    "marker": _load_marker,
}


def load(
    path: str,
    fmt: Optional[Format] = None,
    *,
    pdf_path: Optional[str] = None,
) -> Dict[str, dict]:
    """Load boxes from *path* in the given format.

    Parameters
    ----------
    path : str
        Path to the engine output file.
    fmt : str, optional
        One of ``"json"``, ``"grobid"``, ``"nougat"``, ``"marker"``.
        Auto-detected if omitted.
    pdf_path : str, optional
        Path to the source PDF.  Some loaders use it for page geometry.
    """
    if fmt is None:
        fmt = detect_format(path)
    loader = _LOADERS.get(fmt)
    if loader is None:
        raise ValueError(f"Unknown format: {fmt!r}")

    import inspect
    sig = inspect.signature(loader)
    kwargs = {}
    if "pdf_path" in sig.parameters and pdf_path is not None:
        kwargs["pdf_path"] = pdf_path
    return loader(path, **kwargs)
