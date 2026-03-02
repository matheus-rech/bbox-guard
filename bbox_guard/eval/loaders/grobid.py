"""GROBID TEI-XML + coordinates loader.

GROBID (with ``-includeRawAffiliations`` / ``-teiCoordinates``) annotates
elements with a ``coords`` attribute of the form::

    coords="page,x,y,w,h;page,x,y,w,h;..."

Coordinates are in PDF **points** with a **top-left** origin.

This loader:
1. Parses all elements with a ``coords`` attribute.
2. Splits multi-token coordinate strings and emits one box per token.
3. Optionally flips Y if you want bottom-left output (default: True).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

from bbox_guard.eval.normalize_coords import flip_y_bbox

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

# coords="page,x,y,w,h" — may have multiple semicolon-separated tokens
_COORD_TOKEN = re.compile(
    r"(\d+)\s*,\s*"        # page (1-based in GROBID)
    r"([\d.]+)\s*,\s*"     # x
    r"([\d.]+)\s*,\s*"     # y
    r"([\d.]+)\s*,\s*"     # w
    r"([\d.]+)"            # h
)


def _parse_coords(coords_str: str) -> List[Tuple[int, float, float, float, float]]:
    """Parse a GROBID coords attribute into a list of (page, x, y, w, h)."""
    tokens = []
    for m in _COORD_TOKEN.finditer(coords_str):
        page = int(m.group(1))
        x, y, w, h = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
        tokens.append((page, x, y, w, h))
    return tokens


def _merge_tokens(tokens: List[Tuple[int, float, float, float, float]]) -> Tuple[int, list]:
    """Merge multiple coordinate tokens on the same page into one enclosing bbox."""
    if not tokens:
        return (0, [0, 0, 0, 0])
    page = tokens[0][0]
    x1 = min(t[1] for t in tokens)
    y1 = min(t[2] for t in tokens)
    x2 = max(t[1] + t[3] for t in tokens)
    y2 = max(t[2] + t[4] for t in tokens)
    return (page, [x1, y1, x2, y2])


def _element_text(el: ET.Element) -> str:
    """Recursively extract all text from an element."""
    return "".join(el.itertext()).strip()


def load_grobid_tei(
    tei_path: str,
    *,
    flip_y: bool = True,
    page_height: float = 792.0,
    merge_tokens: bool = True,
    pdf_path: Optional[str] = None,
) -> Dict[str, dict]:
    """Parse a GROBID TEI-XML file with coordinates into bbox-guard format.

    Parameters
    ----------
    tei_path : str
        Path to the TEI XML file.
    flip_y : bool
        Convert GROBID's top-left Y to bottom-left (PDF default). Default True.
    page_height : float
        Page height in points (used if flip_y and no pdf_path given).
    merge_tokens : bool
        Merge multi-token coords into one enclosing bbox per element.
    pdf_path : str, optional
        If given, read per-page heights from the actual PDF for accurate Y-flip.
    """
    tree = ET.parse(tei_path)
    root = tree.getroot()

    # Get per-page heights from PDF if available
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

    # Search with and without namespace
    elements = root.findall(".//*[@coords]")
    if not elements:
        elements = root.findall(".//tei:*[@coords]", TEI_NS)

    for el in elements:
        coords_str = el.attrib.get("coords", "")
        tokens = _parse_coords(coords_str)
        if not tokens:
            continue

        text = _element_text(el)
        tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag

        if merge_tokens:
            page_1based, bbox = _merge_tokens(tokens)
            page_0 = page_1based - 1
            if flip_y:
                ph = page_heights.get(page_0, page_height)
                bbox = list(flip_y_bbox(tuple(bbox), ph))
            key = f"grobid_{tag}_{idx}"
            boxes[key] = {"page": page_0, "bbox": bbox, "text": text}
            idx += 1
        else:
            for ti, (page_1, x, y, w, h) in enumerate(tokens):
                page_0 = page_1 - 1
                bbox = [x, y, x + w, y + h]
                if flip_y:
                    ph = page_heights.get(page_0, page_height)
                    bbox = list(flip_y_bbox(tuple(bbox), ph))
                key = f"grobid_{tag}_{idx}_t{ti}"
                boxes[key] = {"page": page_0, "bbox": bbox, "text": text}
            idx += 1

    return boxes
