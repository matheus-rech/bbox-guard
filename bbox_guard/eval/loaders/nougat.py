"""Nougat output loader.

Nougat primarily outputs Markdown (``.mmd``), but when run with
``--bboxes`` or via the API with bbox export, it can produce a JSON
structure like::

    [
        {
            "page": 0,
            "text": "...",
            "bboxes": [
                {"x": float, "y": float, "width": float, "height": float, "label": str}
            ]
        },
        ...
    ]

Or the newer format with a top-level ``predictions`` key::

    {
        "predictions": [
            {"page": 0, "text": "...", "bboxes": [...]}
        ]
    }

Nougat bbox coordinates are typically in **pixel** space at the model's
input resolution (default 1792 x 1792 for the base model, but varies).
The loader normalises to PDF points (72 DPI) with **bottom-left** origin.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from bbox_guard.eval.normalize_coords import normalize_bbox


def load_nougat(
    path: str,
    *,
    page_height_pt: float = 792.0,
    source_dpi: float = 96.0,
    pdf_path: Optional[str] = None,
) -> Dict[str, dict]:
    """Parse Nougat bbox-export JSON into bbox-guard format.

    Parameters
    ----------
    path : str
        Path to the Nougat output JSON.
    page_height_pt : float
        Default page height in PDF points (used for Y-flip). Overridden if
        *pdf_path* is given.
    source_dpi : float
        DPI of Nougat's coordinate space. Default 96.
    pdf_path : str, optional
        Source PDF — if given, page heights are read from it for accurate flip.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    # Normalise top-level structure
    if isinstance(raw, dict) and "predictions" in raw:
        pages = raw["predictions"]
    elif isinstance(raw, list):
        pages = raw
    else:
        raise ValueError(f"Unexpected Nougat JSON structure in {path}")

    # Per-page heights from PDF
    page_heights: Dict[int, float] = {}
    if pdf_path:
        try:
            import fitz
            doc = fitz.open(pdf_path)
            for i in range(doc.page_count):
                page_heights[i] = doc.load_page(i).rect.height
            doc.close()
        except Exception:
            pass

    boxes: Dict[str, dict] = {}
    idx = 0

    for page_data in pages:
        page_idx = page_data.get("page", idx)
        page_text = page_data.get("text", "")
        bboxes = page_data.get("bboxes", [])

        if not bboxes:
            # If no explicit bboxes, create one entry for the whole page text
            if page_text.strip():
                boxes[f"nougat_page_{page_idx}"] = {
                    "page": page_idx,
                    "bbox": [0, 0, 0, 0],
                    "text": page_text.strip(),
                }
            idx += 1
            continue

        ph = page_heights.get(page_idx, page_height_pt)

        for bi, bb in enumerate(bboxes):
            x = float(bb.get("x", bb.get("x0", 0)))
            y = float(bb.get("y", bb.get("y0", 0)))
            w = float(bb.get("width", bb.get("w", 0)))
            h = float(bb.get("height", bb.get("h", 0)))
            label = bb.get("label", bb.get("type", ""))
            text = bb.get("text", label)

            raw_bbox = (x, y, x + w, y + h)
            norm = normalize_bbox(
                raw_bbox,
                page_height=ph,
                source_origin="top-left",
                from_dpi=source_dpi,
                to_dpi=72.0,
            )

            key = f"nougat_{label}_{page_idx}_{bi}" if label else f"nougat_{page_idx}_{bi}"
            boxes[key] = {
                "page": page_idx,
                "bbox": list(norm),
                "text": text,
            }
        idx += 1

    return boxes
