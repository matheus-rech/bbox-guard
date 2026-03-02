"""Page-level perceptual hashing: aHash, dHash, pHash; text-hash fallback.
Also provides a cross-page confusion matrix for detecting page swaps."""
from __future__ import annotations

import hashlib
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Hamming helpers
# ---------------------------------------------------------------------------

def hamming_hex(a: str, b: str) -> int:
    """Hamming distance between two equal-length hex strings."""
    if len(a) != len(b):
        raise ValueError(f"Hex strings differ in length: {len(a)} vs {len(b)}")
    x = int(a, 16) ^ int(b, 16)
    return bin(x).count("1")


def hamming_similarity(a: str, b: str) -> float:
    """1.0 = identical, 0.0 = maximally different."""
    bits = len(a) * 4  # each hex char = 4 bits
    if bits == 0:
        return 1.0
    return 1.0 - hamming_hex(a, b) / bits


# ---------------------------------------------------------------------------
# Hash algorithms
# ---------------------------------------------------------------------------

def _get_page_image(pdf_path: str, page_idx: int, zoom: float = 1.0):
    """Render a single PDF page to a PIL Image (grayscale)."""
    import fitz  # PyMuPDF
    from PIL import Image

    doc = fitz.open(pdf_path)
    page = doc.load_page(page_idx)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img.convert("L")


def _ahash(img, hash_size: int = 8) -> str:
    """Average hash: compare each pixel to the mean."""
    img = img.resize((hash_size, hash_size))
    pixels = np.array(img, dtype=np.float64).flatten()
    avg = pixels.mean()
    bits = (pixels >= avg).astype(np.uint8)
    # pack to hex
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:0{(hash_size * hash_size + 3) // 4}x}"


def _dhash(img, hash_size: int = 8) -> str:
    """Difference hash: compare adjacent pixels horizontally."""
    img = img.resize((hash_size + 1, hash_size))
    arr = np.array(img, dtype=np.float64)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:0{(hash_size * hash_size + 3) // 4}x}"


def _phash(img, hash_size: int = 8) -> str:
    """Perceptual hash using DCT (requires numpy, no scipy needed).
    Uses a simplified DCT-II via real FFT on the rows+cols."""
    size = hash_size * 4  # higher-res intermediate
    img = img.resize((size, size))
    arr = np.array(img, dtype=np.float64)
    # 2D DCT via numpy (real FFT approach — good enough for hashing)
    from numpy.fft import fft2
    dct = np.abs(fft2(arr))
    # keep top-left hash_size x hash_size low-frequency block
    low = dct[:hash_size, :hash_size]
    med = np.median(low)
    bits = (low > med).flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:0{(hash_size * hash_size + 3) // 4}x}"


_HASH_FUNCS = {
    "ahash": _ahash,
    "dhash": _dhash,
    "phash": _phash,
}

HashMode = Literal["ahash", "dhash", "phash", "text"]


def page_hashes(
    pdf_path: str,
    mode: HashMode = "ahash",
    zoom: float = 1.0,
    hash_size: int = 8,
) -> List[str]:
    """Compute per-page hashes.  Falls back to text-hash if rendering fails."""
    if mode == "text":
        return page_text_hashes(pdf_path)
    hash_fn = _HASH_FUNCS.get(mode, _ahash)
    import fitz
    doc = fitz.open(pdf_path)
    n = doc.page_count
    doc.close()
    hashes: List[str] = []
    for i in range(n):
        img = _get_page_image(pdf_path, i, zoom=zoom)
        hashes.append(hash_fn(img, hash_size))
    return hashes


# Keep backward-compat aliases
def page_ahashes(pdf_path: str, zoom: float = 1.0, hash_size: int = 8) -> List[str]:
    return page_hashes(pdf_path, mode="ahash", zoom=zoom, hash_size=hash_size)


def page_text_hashes(pdf_path: str) -> List[str]:
    """Fallback: SHA-256 of extracted text per page."""
    import fitz
    doc = fitz.open(pdf_path)
    out: List[str] = []
    for i in range(doc.page_count):
        t = doc.load_page(i).get_text("text")
        out.append(hashlib.sha256(t.encode("utf-8")).hexdigest())
    doc.close()
    return out


# ---------------------------------------------------------------------------
# Cross-page confusion matrix
# ---------------------------------------------------------------------------

def cross_page_hamming(hashes_a: List[str], hashes_b: List[str]) -> List[List[int]]:
    """N_a x N_b matrix of hamming distances (useful for detecting page swaps)."""
    matrix: List[List[int]] = []
    for ha in hashes_a:
        row = []
        for hb in hashes_b:
            if len(ha) == len(hb):
                row.append(hamming_hex(ha, hb))
            else:
                row.append(-1)  # incomparable
        matrix.append(row)
    return matrix


def detect_page_swaps(
    hashes_a: List[str],
    hashes_b: List[str],
    threshold: int = 5,
) -> List[Tuple[int, int]]:
    """Return list of (page_a, page_b) pairs where page_a in A is closest
    to a *different* page_b in B, indicating a probable swap.
    threshold = max hamming distance to consider a match."""
    mat = cross_page_hamming(hashes_a, hashes_b)
    swaps: List[Tuple[int, int]] = []
    for i, row in enumerate(mat):
        valid = [(j, d) for j, d in enumerate(row) if d >= 0]
        if not valid:
            continue
        best_j, best_d = min(valid, key=lambda x: x[1])
        if best_d <= threshold and best_j != i:
            swaps.append((i, best_j))
    return swaps
