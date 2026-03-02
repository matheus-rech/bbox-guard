"""Marker v2 JSON output loader.

Marker v2 (https://github.com/VikParuchuri/marker) can output JSON via
``marker_single --output_format json``.  The structure is typically::

    {                           # single-file output
        "pages": [
            {
                "page": 0,
                "blocks": [
                    {
                        "type": "text" | "table" | "figure" | ...,
                        "bbox": [x1, y1, x2, y2],
                        "text": "...",
                        "lines": [...]   # optional sub-line detail
                    },
                    ...
                ]
            },
            ...
        ]
    }

Or alternatively, a flat list of page dicts::

    [
        {"page": 0, "blocks": [...]},
        ...
    ]

Marker coordinates are in **PDF points** with **top-left** origin by default.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from bbox_guard.eval.normalize_coords import flip_y_bbox


def load_marker(
    path: str,
    *,
    flip_y: bool = True,
    page_height: float = 792.0,
    pdf_path: Optional[str] = None,
    include_lines: bool = False,
) -> Dict[str, dict]:
    """Parse Marker v2 JSON output into bbox-guard format.

    Parameters
    ----------
    path : str
        Path to the Marker JSON output.
    flip_y : bool
        Convert top-left Y to bottom-left. Default True.
    page_height : float
        Fallback page height if *pdf_path* is not given.
    pdf_path : str, optional
        Read per-page heights from the actual PDF.
    include_lines : bool
        If True and blocks contain ``lines``, emit individual line-level
        boxes in addition to block-level boxes.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    # Normalise structure
    if isinstance(raw, dict) and "pages" in raw:
        pages = raw["pages"]
    elif isinstance(raw, list):
        pages = raw
    else:
        raise ValueError(f"Unexpected Marker JSON structure in {path}")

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

    for pi, page_data in enumerate(pages):
        page_idx = page_data.get("page", pi)
        blocks = page_data.get("blocks", [])
        ph = page_heights.get(page_idx, page_height)

        for bi, block in enumerate(blocks):
            btype = block.get("type", "unknown")
            bbox = block.get("bbox")
            text = block.get("text", "")

            if bbox is None or len(bbox) < 4:
                continue

            bbox_tuple = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if flip_y:
                bbox_tuple = flip_y_bbox(bbox_tuple, ph)

            key = f"marker_{btype}_{page_idx}_{bi}"
            boxes[key] = {
                "page": page_idx,
                "bbox": list(bbox_tuple),
                "text": text,
            }
            idx += 1

            # Optional line-level detail
            if include_lines:
                for li, line in enumerate(block.get("lines", [])):
                    lbbox = line.get("bbox")
                    if lbbox is None or len(lbbox) < 4:
                        continue
                    lbbox_t = (float(lbbox[0]), float(lbbox[1]), float(lbbox[2]), float(lbbox[3]))
                    if flip_y:
                        lbbox_t = flip_y_bbox(lbbox_t, ph)
                    lkey = f"marker_{btype}_{page_idx}_{bi}_L{li}"
                    boxes[lkey] = {
                        "page": page_idx,
                        "bbox": list(lbbox_t),
                        "text": line.get("text", ""),
                    }

    return boxes
