"""Comparison harness: load truth + prediction, score, gate, emit report.

Supports:
- Loader auto-detection or explicit format selection
- YAML-based threshold configuration
- Multi-engine comparison (compare N predictions against one truth)
- Exit-code gating for CI (exit 1 if thresholds breached)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from bbox_guard.eval.bbox_metrics import (
    BoxMatch,
    precision_recall_f1,
    score_boxes,
    summarize,
    summarize_per_page,
)
from bbox_guard.eval.loaders import load, detect_format
from bbox_guard.eval.page_hash import (
    cross_page_hamming,
    detect_page_swaps,
    hamming_hex,
    page_hashes,
    page_text_hashes,
)

# ---------------------------------------------------------------------------
# Default thresholds (overridable via YAML config)
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLDS = {
    "iou_median_min": 0.90,
    "iou_p10_min": 0.70,
    "center_shift_max_max": 5.0,
    "center_shift_median_max": 2.0,
    "text_sim_mean_min": 0.80,
    "f1_at_50_min": 0.80,
    "f1_at_75_min": 0.60,
}


def _load_config(config_path: Optional[str]) -> dict:
    """Load YAML config file (thresholds + options)."""
    if config_path is None:
        return {}
    try:
        import yaml
    except ImportError:
        print("WARNING: pyyaml not installed; ignoring config file.", file=sys.stderr)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _check_thresholds(summary: dict, prf_50: Any, prf_75: Any, thresholds: dict) -> List[str]:
    """Return a list of threshold violations (empty = pass)."""
    violations: List[str] = []
    t = thresholds

    def check(metric_val, key, cmp=">="):
        if key not in t:
            return
        limit = t[key]
        if cmp == ">=" and metric_val < limit:
            violations.append(f"{key}: {metric_val:.4f} < {limit}")
        elif cmp == "<=" and metric_val > limit:
            violations.append(f"{key}: {metric_val:.4f} > {limit}")

    check(summary.get("iou_median", 0), "iou_median_min", ">=")
    check(summary.get("iou_p10", 0), "iou_p10_min", ">=")
    check(summary.get("center_shift_max", 999), "center_shift_max_max", "<=")
    check(summary.get("center_shift_median", 999), "center_shift_median_max", "<=")
    check(summary.get("text_sim_mean", 0), "text_sim_mean_min", ">=")
    check(prf_50.f1 if prf_50 else 0, "f1_at_50_min", ">=")
    check(prf_75.f1 if prf_75 else 0, "f1_at_75_min", ">=")
    return violations


def run_single_compare(
    pdf_path: str,
    truth_path: str,
    pred_path: str,
    *,
    truth_fmt: Optional[str] = None,
    pred_fmt: Optional[str] = None,
    hash_mode: str = "ahash",
    thresholds: Optional[dict] = None,
) -> dict:
    """Run a single truth-vs-pred comparison.  Returns the full report dict."""
    truth_boxes = load(truth_path, fmt=truth_fmt, pdf_path=pdf_path)
    pred_boxes = load(pred_path, fmt=pred_fmt, pdf_path=pdf_path)

    matches = score_boxes(truth_boxes, pred_boxes)
    summ = summarize(matches)
    per_page = summarize_per_page(matches)
    prf_50 = precision_recall_f1(truth_boxes, pred_boxes, matches, 0.50)
    prf_75 = precision_recall_f1(truth_boxes, pred_boxes, matches, 0.75)

    # Page hashes
    try:
        hashes = page_hashes(pdf_path, mode=hash_mode)
    except Exception:
        hashes = page_text_hashes(pdf_path)
        hash_mode = "text"

    swaps = detect_page_swaps(hashes, hashes)

    # Threshold gating
    thresh = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    violations = _check_thresholds(summ, prf_50, prf_75, thresh)

    report = {
        "pass": len(violations) == 0,
        "violations": violations,
        "thresholds": thresh,
        "summary": summ,
        "per_page": {str(k): v for k, v in per_page.items()},
        "prf": {
            "iou_0.50": {"precision": prf_50.precision, "recall": prf_50.recall, "f1": prf_50.f1,
                         "tp": prf_50.tp, "fp": prf_50.fp, "fn": prf_50.fn},
            "iou_0.75": {"precision": prf_75.precision, "recall": prf_75.recall, "f1": prf_75.f1,
                         "tp": prf_75.tp, "fp": prf_75.fp, "fn": prf_75.fn},
        },
        "hash_mode": hash_mode,
        "page_hashes": hashes,
        "page_swaps_detected": swaps,
        "truth_keys": sorted(truth_boxes.keys()),
        "pred_keys": sorted(pred_boxes.keys()),
        "missing_in_pred": sorted(set(truth_boxes) - set(pred_boxes)),
        "extra_in_pred": sorted(set(pred_boxes) - set(truth_boxes)),
        "matches": [
            {
                "key": m.key,
                "page": m.page,
                "truth": list(m.truth),
                "pred": list(m.pred),
                "iou": round(m.iou, 6),
                "giou": round(m.giou, 6),
                "center_shift": round(m.center_shift, 4),
                "text_sim": round(m.text_sim, 4),
            }
            for m in matches
        ],
    }
    return report


def main():
    ap = argparse.ArgumentParser(
        prog="bbox-guard-compare",
        description="Compare predicted bboxes against ground truth.",
    )
    ap.add_argument("--pdf", required=True, help="Source PDF")
    ap.add_argument("--truth", required=True, help="Ground-truth boxes file")
    ap.add_argument("--pred", required=True, nargs="+", help="Predicted boxes file(s)")
    ap.add_argument("--out", required=True, help="Output report JSON path")
    ap.add_argument("--truth-fmt", default=None, choices=["json", "grobid", "nougat", "marker"])
    ap.add_argument("--pred-fmt", default=None, choices=["json", "grobid", "nougat", "marker"])
    ap.add_argument("--hash-mode", choices=["ahash", "dhash", "phash", "text"], default="ahash")
    ap.add_argument("--config", default=None, help="YAML config file with thresholds")
    ap.add_argument("--gate", action="store_true", help="Exit 1 if thresholds breached")
    args = ap.parse_args()

    config = _load_config(args.config)
    thresholds = {**DEFAULT_THRESHOLDS, **config.get("thresholds", {})}

    if len(args.pred) == 1:
        report = run_single_compare(
            args.pdf, args.truth, args.pred[0],
            truth_fmt=args.truth_fmt, pred_fmt=args.pred_fmt,
            hash_mode=args.hash_mode, thresholds=thresholds,
        )
    else:
        # Multi-engine comparison
        report = {"engines": {}}
        for pred_path in args.pred:
            engine_name = Path(pred_path).stem
            engine_report = run_single_compare(
                args.pdf, args.truth, pred_path,
                truth_fmt=args.truth_fmt, pred_fmt=args.pred_fmt,
                hash_mode=args.hash_mode, thresholds=thresholds,
            )
            report["engines"][engine_name] = engine_report
        # Overall pass = all engines pass
        report["pass"] = all(r["pass"] for r in report["engines"].values())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print summary
    if "engines" in report:
        for name, r in report["engines"].items():
            status = "PASS" if r["pass"] else "FAIL"
            print(f"[{status}] {name}: {json.dumps(r['summary'], indent=2)}")
    else:
        status = "PASS" if report["pass"] else "FAIL"
        print(f"[{status}]")
        print(json.dumps(report["summary"], indent=2))
        if report["violations"]:
            print("Violations:")
            for v in report["violations"]:
                print(f"  - {v}")

    if args.gate and not report.get("pass", True):
        sys.exit(1)


if __name__ == "__main__":
    main()
