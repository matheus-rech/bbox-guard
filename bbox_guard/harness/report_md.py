"""Render a comparison report as Markdown.

Includes:
- Summary stats with pass/fail badge
- Precision/Recall/F1 table
- Per-box results table (sorted by IoU ascending)
- ASCII histogram of IoU distribution
- Page hash matrix
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional


def _ascii_histogram(values: List[float], bins: int = 10, width: int = 40) -> str:
    """Render a simple ASCII histogram."""
    if not values:
        return "(no data)"
    lo, hi = 0.0, 1.0  # IoU is always [0, 1]
    bin_width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(int((v - lo) / bin_width), bins - 1)
        counts[idx] = counts[idx] + 1
    max_count = max(counts) if counts else 1
    lines = []
    for i, c in enumerate(counts):
        lo_edge = lo + i * bin_width
        hi_edge = lo_edge + bin_width
        bar_len = int(c / max_count * width) if max_count > 0 else 0
        bar = "█" * bar_len
        lines.append(f"  [{lo_edge:.2f}-{hi_edge:.2f}) {bar} {c}")
    return "\n".join(lines)


def render_report(report_json_path: str, out_md_path: str) -> None:
    """Generate a full Markdown report from a JSON report file."""
    rp = json.loads(Path(report_json_path).read_text(encoding="utf-8"))

    # Handle multi-engine reports
    if "engines" in rp:
        _render_multi_engine(rp, out_md_path)
        return

    lines = _render_single(rp)
    Path(out_md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _badge(passed: bool) -> str:
    return "**✅ PASS**" if passed else "**❌ FAIL**"


def _render_single(rp: dict, engine_name: Optional[str] = None) -> List[str]:
    s = rp.get("summary", {})
    prf = rp.get("prf", {})
    matches = rp.get("matches", [])

    lines: List[str] = []
    header = "# BBox Guard Report"
    if engine_name:
        header = f"## Engine: {engine_name}"
    lines.append(header)
    lines.append("")
    lines.append(f"Result: {_badge(rp.get('pass', True))}")
    lines.append("")

    # Violations
    violations = rp.get("violations", [])
    if violations:
        lines.append("### Threshold Violations")
        lines.append("")
        for v in violations:
            lines.append(f"- ⚠️  {v}")
        lines.append("")

    # Summary
    lines.append("### Summary")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Boxes matched | {s.get('n', 0)} |")
    if s.get("n", 0):
        lines.append(f"| IoU median | {s['iou_median']:.4f} |")
        lines.append(f"| IoU mean | {s['iou_mean']:.4f} |")
        lines.append(f"| IoU min | {s['iou_min']:.4f} |")
        lines.append(f"| IoU p10 / p90 | {s['iou_p10']:.4f} / {s['iou_p90']:.4f} |")
        lines.append(f"| GIoU mean | {s['giou_mean']:.4f} |")
        lines.append(f"| Center shift median | {s['center_shift_median']:.2f} pt |")
        lines.append(f"| Center shift max | {s['center_shift_max']:.2f} pt |")
        lines.append(f"| Text similarity mean | {s['text_sim_mean']:.4f} |")
        lines.append(f"| Text similarity min | {s['text_sim_min']:.4f} |")
    lines.append(f"| Hash mode | {rp.get('hash_mode', 'n/a')} |")

    missing = rp.get("missing_in_pred", [])
    extra = rp.get("extra_in_pred", [])
    if missing:
        lines.append(f"| Missing in pred | {len(missing)} |")
    if extra:
        lines.append(f"| Extra in pred | {len(extra)} |")
    lines.append("")

    # P/R/F1
    if prf:
        lines.append("### Precision / Recall / F1")
        lines.append("")
        lines.append("| IoU Threshold | Precision | Recall | F1 | TP | FP | FN |")
        lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for key, vals in sorted(prf.items()):
            lines.append(
                f"| {key} | {vals['precision']:.3f} | {vals['recall']:.3f} | "
                f"{vals['f1']:.3f} | {vals['tp']} | {vals['fp']} | {vals['fn']} |"
            )
        lines.append("")

    # Per-page
    per_page = rp.get("per_page", {})
    if per_page:
        lines.append("### Per-Page Summary")
        lines.append("")
        lines.append("| Page | n | IoU med | Shift med | Text sim |")
        lines.append("|:---:|:---:|:---:|:---:|:---:|")
        for pg, ps in sorted(per_page.items(), key=lambda x: int(x[0])):
            lines.append(
                f"| {pg} | {ps['n']} | {ps.get('iou_median',0):.4f} | "
                f"{ps.get('center_shift_median',0):.2f} | {ps.get('text_sim_mean',0):.4f} |"
            )
        lines.append("")

    # IoU histogram
    if matches:
        lines.append("### IoU Distribution")
        lines.append("")
        lines.append("```")
        ious = [m["iou"] for m in matches]
        lines.append(_ascii_histogram(ious))
        lines.append("```")
        lines.append("")

    # Per-box table
    if matches:
        lines.append("### Per-Box Results (sorted by IoU)")
        lines.append("")
        lines.append("| Key | Page | IoU | GIoU | Shift | Text Sim |")
        lines.append("|-----|:---:|:---:|:---:|:---:|:---:|")
        for m in sorted(matches, key=lambda x: x.get("iou", 0)):
            lines.append(
                f"| `{m['key']}` | {m['page']} | {m['iou']:.4f} | "
                f"{m.get('giou', 0):.4f} | {m['center_shift']:.2f} | "
                f"{m.get('text_sim', 1.0):.4f} |"
            )
        lines.append("")

    # Page hashes
    page_hashes_list = rp.get("page_hashes", [])
    if page_hashes_list:
        lines.append("### Page Hashes")
        lines.append("")
        for i, h in enumerate(page_hashes_list):
            lines.append(f"- Page {i}: `{h[:16]}...`")
        lines.append("")

    swaps = rp.get("page_swaps_detected", [])
    if swaps:
        lines.append("### ⚠️  Page Swaps Detected")
        lines.append("")
        for a, b in swaps:
            lines.append(f"- Page {a} ↔ Page {b}")
        lines.append("")

    return lines


def _render_multi_engine(rp: dict, out_md_path: str) -> None:
    lines = ["# BBox Guard Report — Multi-Engine Comparison", ""]
    lines.append(f"Overall: {_badge(rp.get('pass', True))}")
    lines.append("")

    # Comparison table
    engines = rp.get("engines", {})
    if engines:
        lines.append("## Engine Comparison")
        lines.append("")
        lines.append("| Engine | Pass | IoU med | Shift max | F1@50 | F1@75 |")
        lines.append("|--------|:---:|:---:|:---:|:---:|:---:|")
        for name, er in engines.items():
            es = er.get("summary", {})
            ep = er.get("prf", {})
            f1_50 = ep.get("iou_0.50", {}).get("f1", 0)
            f1_75 = ep.get("iou_0.75", {}).get("f1", 0)
            lines.append(
                f"| {name} | {'✅' if er.get('pass') else '❌'} | "
                f"{es.get('iou_median',0):.4f} | {es.get('center_shift_max',0):.2f} | "
                f"{f1_50:.3f} | {f1_75:.3f} |"
            )
        lines.append("")

    # Detailed sections per engine
    for name, er in engines.items():
        lines.append("---")
        lines.extend(_render_single(er, engine_name=name))

    Path(out_md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
