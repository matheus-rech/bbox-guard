"""Core bounding-box metrics: IoU, GIoU, center-shift, text similarity,
precision/recall/F1 at IoU thresholds, and per-page aggregation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2) PDF-points, bottom-left origin


# ---------------------------------------------------------------------------
# Elementary geometry
# ---------------------------------------------------------------------------

def iou(a: BBox, b: BBox) -> float:
    """Intersection-over-Union for two axis-aligned bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def giou(a: BBox, b: BBox) -> float:
    """Generalized IoU (Rezatofighi et al., 2019).  Range [-1, 1]."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    # Intersection
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    # Enclosing box
    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if c_area == 0:
        return 0.0
    iou_val = inter / union if union > 0 else 0.0
    return iou_val - (c_area - union) / c_area


def center_shift(a: BBox, b: BBox) -> float:
    """Euclidean distance between bbox centres (pt)."""
    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0
    return math.hypot(ax - bx, ay - by)


def area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


# ---------------------------------------------------------------------------
# Text similarity (Levenshtein, normalised)
# ---------------------------------------------------------------------------

def _levenshtein(s: str, t: str) -> int:
    """Standard edit-distance (no external deps)."""
    n, m = len(s), len(t)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if s[i - 1] == t[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def text_similarity(a: str, b: str) -> float:
    """Normalised text similarity in [0, 1].  1 = identical."""
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - _levenshtein(a, b) / max_len


# ---------------------------------------------------------------------------
# Box-level match structure
# ---------------------------------------------------------------------------

@dataclass
class BoxMatch:
    key: str
    page: int
    truth: BBox
    pred: BBox
    iou: float
    giou: float
    center_shift: float
    text_sim: float = 1.0
    truth_text: str = ""
    pred_text: str = ""


def score_boxes(
    truth: Dict[str, dict],
    pred: Dict[str, dict],
    *,
    compute_text_sim: bool = True,
) -> List[BoxMatch]:
    """Match truth→pred by key, compute per-box metrics."""
    matches: List[BoxMatch] = []
    for k, t in truth.items():
        if k not in pred:
            continue
        tb = tuple(t["bbox"])
        pb = tuple(pred[k]["bbox"])
        tt = t.get("text", "")
        pt = pred[k].get("text", "")
        ts = text_similarity(tt, pt) if compute_text_sim else 1.0
        matches.append(
            BoxMatch(
                key=k,
                page=int(t["page"]),
                truth=tb,
                pred=pb,
                iou=iou(tb, pb),
                giou=giou(tb, pb),
                center_shift=center_shift(tb, pb),
                text_sim=ts,
                truth_text=tt,
                pred_text=pt,
            )
        )
    return matches


# ---------------------------------------------------------------------------
# Precision / Recall / F1 at IoU threshold
# ---------------------------------------------------------------------------

@dataclass
class PRF:
    threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def precision_recall_f1(
    truth: Dict[str, dict],
    pred: Dict[str, dict],
    matches: List[BoxMatch],
    iou_threshold: float = 0.5,
) -> PRF:
    """Compute P/R/F1 at a single IoU threshold, treating unmatched keys as FP/FN."""
    tp = sum(1 for m in matches if m.iou >= iou_threshold)
    # False negatives: truth keys with no pred OR below threshold
    matched_above = {m.key for m in matches if m.iou >= iou_threshold}
    fn = len(truth) - len(matched_above)
    # False positives: pred keys with no truth OR below threshold
    pred_matched_above = {m.key for m in matches if m.iou >= iou_threshold}
    fp = len(pred) - len(pred_matched_above)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_val = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return PRF(
        threshold=iou_threshold,
        tp=tp, fp=fp, fn=fn,
        precision=prec, recall=rec, f1=f1_val,
    )


# ---------------------------------------------------------------------------
# Summary / aggregation
# ---------------------------------------------------------------------------

def _percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = int(round((len(s) - 1) * p))
    return s[max(0, min(len(s) - 1, i))]


def summarize(matches: List[BoxMatch]) -> dict:
    if not matches:
        return {"n": 0}
    ious = [m.iou for m in matches]
    gious = [m.giou for m in matches]
    shifts = [m.center_shift for m in matches]
    tsims = [m.text_sim for m in matches]
    return {
        "n": len(matches),
        "iou_min": min(ious),
        "iou_mean": sum(ious) / len(ious),
        "iou_median": _percentile(ious, 0.5),
        "iou_p10": _percentile(ious, 0.1),
        "iou_p90": _percentile(ious, 0.9),
        "giou_mean": sum(gious) / len(gious),
        "center_shift_max": max(shifts),
        "center_shift_mean": sum(shifts) / len(shifts),
        "center_shift_median": _percentile(shifts, 0.5),
        "text_sim_mean": sum(tsims) / len(tsims),
        "text_sim_min": min(tsims),
    }


def summarize_per_page(matches: List[BoxMatch]) -> Dict[int, dict]:
    """Return summarize() for each page independently."""
    pages: Dict[int, List[BoxMatch]] = {}
    for m in matches:
        pages.setdefault(m.page, []).append(m)
    return {pg: summarize(ms) for pg, ms in sorted(pages.items())}
