"""Render a rich HTML report with inline SVG bbox overlays on PDF page renders.

Generates a self-contained HTML file with:
- Summary dashboard with pass/fail status
- Interactive per-page SVG overlays (truth=green, pred=red)
- Sortable per-box table
- IoU histogram (SVG)
"""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _render_page_to_png_b64(pdf_path: str, page_idx: int, zoom: float = 1.5) -> str:
    """Render a PDF page to a base64-encoded PNG."""
    import fitz
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_idx)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    buf = BytesIO()
    from PIL import Image
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img.save(buf, format="PNG")
    doc.close()
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _svg_overlay(
    matches: List[dict],
    page_idx: int,
    page_width: float,
    page_height: float,
    zoom: float = 1.5,
    png_b64: Optional[str] = None,
) -> str:
    """Generate an SVG element with truth (green) and pred (red) boxes overlaid on page image."""
    w = page_width * zoom
    h = page_height * zoom

    parts = [f'<svg width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.0f} {h:.0f}" '
             f'xmlns="http://www.w3.org/2000/svg" style="border:1px solid #ccc;">']

    if png_b64:
        parts.append(f'<image href="data:image/png;base64,{png_b64}" '
                     f'width="{w:.0f}" height="{h:.0f}"/>')

    page_matches = [m for m in matches if m.get("page") == page_idx]
    for m in page_matches:
        # Truth box (green) — convert from bottom-left to top-left for SVG
        tx1, ty1, tx2, ty2 = m["truth"]
        sx1 = tx1 * zoom
        sy1 = (page_height - ty2) * zoom  # flip Y
        sw = (tx2 - tx1) * zoom
        sh = (ty2 - ty1) * zoom
        parts.append(f'<rect x="{sx1:.1f}" y="{sy1:.1f}" width="{sw:.1f}" height="{sh:.1f}" '
                     f'fill="none" stroke="lime" stroke-width="2" opacity="0.8"/>')

        # Pred box (red)
        px1, py1, px2, py2 = m["pred"]
        rx1 = px1 * zoom
        ry1 = (page_height - py2) * zoom
        rw = (px2 - px1) * zoom
        rh = (py2 - py1) * zoom
        parts.append(f'<rect x="{rx1:.1f}" y="{ry1:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
                     f'fill="none" stroke="red" stroke-width="2" opacity="0.7" stroke-dasharray="4,2"/>')

        # Label
        iou_val = m.get("iou", 0)
        parts.append(f'<text x="{sx1:.1f}" y="{sy1 - 2:.1f}" font-size="10" fill="lime">'
                     f'{m["key"]} IoU={iou_val:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _iou_histogram_svg(matches: List[dict], width: int = 500, height: int = 200) -> str:
    """SVG bar chart of IoU distribution."""
    bins = 10
    counts = [0] * bins
    for m in matches:
        idx = min(int(m.get("iou", 0) * bins), bins - 1)
        counts[idx] += 1
    max_c = max(counts) if counts else 1
    bar_w = width / bins

    parts = [f'<svg width="{width}" height="{height + 30}" xmlns="http://www.w3.org/2000/svg">']
    parts.append(f'<rect width="{width}" height="{height + 30}" fill="#f8f9fa" rx="4"/>')
    for i, c in enumerate(counts):
        bar_h = (c / max_c * height) if max_c > 0 else 0
        x = i * bar_w
        y = height - bar_h
        color = "#28a745" if (i / bins) >= 0.7 else ("#ffc107" if (i / bins) >= 0.4 else "#dc3545")
        parts.append(f'<rect x="{x + 2:.0f}" y="{y:.0f}" width="{bar_w - 4:.0f}" '
                     f'height="{bar_h:.0f}" fill="{color}" rx="2"/>')
        if c > 0:
            parts.append(f'<text x="{x + bar_w / 2:.0f}" y="{y - 3:.0f}" '
                         f'font-size="10" text-anchor="middle" fill="#333">{c}</text>')
        lo = i / bins
        parts.append(f'<text x="{x + bar_w / 2:.0f}" y="{height + 15:.0f}" '
                     f'font-size="9" text-anchor="middle" fill="#666">{lo:.1f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_report(
    report_json_path: str,
    out_html_path: str,
    pdf_path: Optional[str] = None,
    zoom: float = 1.5,
) -> None:
    """Generate a self-contained HTML report with SVG overlays."""
    rp = json.loads(Path(report_json_path).read_text(encoding="utf-8"))

    # Get page dimensions
    page_width, page_height = 612.0, 792.0
    n_pages = 0
    page_pngs: Dict[int, str] = {}
    if pdf_path:
        try:
            import fitz
            doc = fitz.open(pdf_path)
            n_pages = doc.page_count
            pg0 = doc.load_page(0)
            page_width = pg0.rect.width
            page_height = pg0.rect.height
            doc.close()
            for i in range(n_pages):
                page_pngs[i] = _render_page_to_png_b64(pdf_path, i, zoom=zoom)
        except Exception:
            pass

    s = rp.get("summary", {})
    matches = rp.get("matches", [])
    prf = rp.get("prf", {})
    passed = rp.get("pass", True)
    violations = rp.get("violations", [])

    badge_color = "#28a745" if passed else "#dc3545"
    badge_text = "PASS" if passed else "FAIL"

    html_parts = [f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BBox Guard Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       max-width: 1200px; margin: 0 auto; padding: 20px; background: #fff; color: #333; }}
h1 {{ border-bottom: 2px solid #eee; padding-bottom: 10px; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 4px;
          color: white; font-weight: bold; font-size: 14px; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f5f5f5; }}
tr:hover {{ background: #f9f9f9; }}
.violation {{ color: #dc3545; }}
.metric-good {{ color: #28a745; }}
.metric-warn {{ color: #ffc107; }}
.metric-bad {{ color: #dc3545; }}
.page-overlay {{ margin: 20px 0; overflow-x: auto; }}
.legend {{ font-size: 12px; margin: 8px 0; }}
.legend span {{ display: inline-block; width: 20px; height: 12px; margin-right: 4px; vertical-align: middle; }}
</style>
</head>
<body>
<h1>BBox Guard Report <span class="badge" style="background:{badge_color}">{badge_text}</span></h1>
"""]

    # Violations
    if violations:
        html_parts.append("<h2>Threshold Violations</h2><ul>")
        for v in violations:
            html_parts.append(f'<li class="violation">⚠️ {v}</li>')
        html_parts.append("</ul>")

    # Summary table
    html_parts.append("<h2>Summary</h2>")
    html_parts.append("<table><tr><th>Metric</th><th>Value</th></tr>")
    html_parts.append(f"<tr><td>Boxes matched</td><td>{s.get('n', 0)}</td></tr>")
    if s.get("n", 0):
        for label, key, fmt_str in [
            ("IoU median", "iou_median", ".4f"), ("IoU mean", "iou_mean", ".4f"),
            ("IoU min", "iou_min", ".4f"), ("IoU p10", "iou_p10", ".4f"),
            ("IoU p90", "iou_p90", ".4f"), ("GIoU mean", "giou_mean", ".4f"),
            ("Center shift median", "center_shift_median", ".2f"),
            ("Center shift max", "center_shift_max", ".2f"),
            ("Text similarity mean", "text_sim_mean", ".4f"),
            ("Text similarity min", "text_sim_min", ".4f"),
        ]:
            val = s.get(key, 0)
            html_parts.append(f"<tr><td>{label}</td><td>{val:{fmt_str}}</td></tr>")
    html_parts.append("</table>")

    # P/R/F1
    if prf:
        html_parts.append("<h2>Precision / Recall / F1</h2>")
        html_parts.append("<table><tr><th>IoU Threshold</th><th>P</th><th>R</th>"
                          "<th>F1</th><th>TP</th><th>FP</th><th>FN</th></tr>")
        for key, vals in sorted(prf.items()):
            html_parts.append(
                f"<tr><td>{key}</td><td>{vals['precision']:.3f}</td><td>{vals['recall']:.3f}</td>"
                f"<td>{vals['f1']:.3f}</td><td>{vals['tp']}</td><td>{vals['fp']}</td>"
                f"<td>{vals['fn']}</td></tr>"
            )
        html_parts.append("</table>")

    # IoU histogram
    if matches:
        html_parts.append("<h2>IoU Distribution</h2>")
        html_parts.append(_iou_histogram_svg(matches))

    # Page overlays
    if page_pngs:
        html_parts.append("<h2>Page Overlays</h2>")
        html_parts.append('<div class="legend">'
                          '<span style="background:lime"></span> Truth  '
                          '<span style="background:red"></span> Prediction (dashed)</div>')
        for page_idx in sorted(page_pngs.keys()):
            html_parts.append(f"<h3>Page {page_idx}</h3>")
            html_parts.append(f'<div class="page-overlay">')
            html_parts.append(_svg_overlay(
                matches, page_idx, page_width, page_height,
                zoom=zoom, png_b64=page_pngs[page_idx],
            ))
            html_parts.append("</div>")

    # Per-box table
    if matches:
        html_parts.append("<h2>Per-Box Results</h2>")
        html_parts.append("<table><tr><th>Key</th><th>Page</th><th>IoU</th>"
                          "<th>GIoU</th><th>Shift</th><th>Text Sim</th></tr>")
        for m in sorted(matches, key=lambda x: x.get("iou", 0)):
            iou_val = m.get("iou", 0)
            cls = "metric-good" if iou_val >= 0.9 else ("metric-warn" if iou_val >= 0.5 else "metric-bad")
            html_parts.append(
                f'<tr><td><code>{m["key"]}</code></td><td>{m["page"]}</td>'
                f'<td class="{cls}">{iou_val:.4f}</td>'
                f'<td>{m.get("giou", 0):.4f}</td>'
                f'<td>{m["center_shift"]:.2f}</td>'
                f'<td>{m.get("text_sim", 1.0):.4f}</td></tr>'
            )
        html_parts.append("</table>")

    html_parts.append("</body></html>")

    Path(out_html_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html_path).write_text("\n".join(html_parts), encoding="utf-8")
