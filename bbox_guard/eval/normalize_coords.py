"""Coordinate normalisation utilities for heterogeneous PDF extraction engines.

Handles:
- Y-axis flip (top-left ↔ bottom-left origin)
- DPI-based rescaling (e.g., 72 DPI points ↔ 150 DPI pixels)
- Arbitrary resolution rescaling
- MediaBox / CropBox awareness via PyMuPDF
"""
from __future__ import annotations

from typing import Optional, Tuple

BBox = Tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Basic transforms
# ---------------------------------------------------------------------------

def rescale_bbox(
    b: BBox,
    from_size: Tuple[float, float],
    to_size: Tuple[float, float],
) -> BBox:
    """Rescale bbox from one coordinate space to another (same origin)."""
    fx, fy = from_size
    tx, ty = to_size
    sx = tx / fx if fx else 1.0
    sy = ty / fy if fy else 1.0
    return (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)


def flip_y_bbox(b: BBox, page_height: float) -> BBox:
    """Convert between top-left and bottom-left y origins.
    Works symmetrically: applying twice returns the original bbox."""
    x1, y1, x2, y2 = b
    return (x1, page_height - y2, x2, page_height - y1)


def dpi_rescale_bbox(
    b: BBox,
    from_dpi: float,
    to_dpi: float,
) -> BBox:
    """Rescale a bbox between two DPI spaces (e.g., 150-DPI pixels → 72-DPI pt)."""
    factor = to_dpi / from_dpi if from_dpi else 1.0
    return (b[0] * factor, b[1] * factor, b[2] * factor, b[3] * factor)


# ---------------------------------------------------------------------------
# PDF-aware helpers (require PyMuPDF)
# ---------------------------------------------------------------------------

def get_page_geometry(pdf_path: str, page_idx: int = 0) -> dict:
    """Return MediaBox, CropBox, rotation, and effective size for a page."""
    import fitz
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_idx)
    media = page.mediabox  # fitz.Rect
    crop = page.cropbox
    rot = page.rotation
    # Effective visible size (after rotation)
    rect = page.rect  # accounts for rotation
    info = {
        "mediabox": (media.x0, media.y0, media.x1, media.y1),
        "cropbox": (crop.x0, crop.y0, crop.x1, crop.y1),
        "rotation": rot,
        "width": rect.width,
        "height": rect.height,
    }
    doc.close()
    return info


def normalize_to_mediabox(
    b: BBox,
    pdf_path: str,
    page_idx: int = 0,
    *,
    source_origin: str = "top-left",
) -> BBox:
    """Normalize a bbox into PDF-point coordinates with bottom-left origin,
    accounting for CropBox offset if present."""
    geo = get_page_geometry(pdf_path, page_idx)
    cx0, cy0 = geo["cropbox"][0], geo["cropbox"][1]
    # Shift from CropBox-relative to MediaBox-relative
    b = (b[0] + cx0, b[1] + cy0, b[2] + cx0, b[3] + cy0)
    if source_origin == "top-left":
        b = flip_y_bbox(b, geo["height"])
    return b


def normalize_bbox(
    b: BBox,
    *,
    page_height: float,
    source_origin: str = "top-left",
    from_dpi: Optional[float] = None,
    to_dpi: float = 72.0,
    from_size: Optional[Tuple[float, float]] = None,
    to_size: Optional[Tuple[float, float]] = None,
) -> BBox:
    """All-in-one normalizer: DPI rescale → resolution rescale → y-flip.
    Call with only the transforms you need (the rest are identity)."""
    if from_dpi is not None:
        b = dpi_rescale_bbox(b, from_dpi, to_dpi)
    if from_size is not None and to_size is not None:
        b = rescale_bbox(b, from_size, to_size)
    if source_origin == "top-left":
        b = flip_y_bbox(b, page_height)
    return b
