"""Generate demo PDF + ground-truth / prediction JSON files.

Uses ReportLab to create a 2-page PDF with known bounding boxes, then
emits truth and prediction JSON in bbox-guard format.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def make_demo_pdf(out_pdf: str, out_truth_json: str) -> None:
    """Generate a 2-page demo PDF and matching ground-truth boxes JSON."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter

    width, height = letter  # 612 x 792 pt
    c = canvas.Canvas(out_pdf, pagesize=letter)
    boxes = {}

    # ---- Page 1: Title + PICO line + outcome ----
    c.setFont("Helvetica-Bold", 16)
    title = "Demo RCT: Cerebellar Stroke Rehab"
    x, y = 72, 720
    c.drawString(x, y, title)
    boxes["p1_title"] = {"page": 0, "bbox": [x, y - 4, x + 380, y + 16], "text": title}

    c.setFont("Helvetica", 12)
    pico = "P: adults with cerebellar infarct  I: VR rehab  C: standard PT  O: mRS at 90d"
    x2, y2 = 72, 690
    c.drawString(x2, y2, pico)
    boxes["p1_pico"] = {"page": 0, "bbox": [x2, y2 - 3, x2 + 510, y2 + 12], "text": pico}

    outcome = "Outcome: mRS improved by 1.2 points (95% CI 0.7 to 1.7)."
    x3, y3 = 72, 660
    c.drawString(x3, y3, outcome)
    boxes["p1_outcome"] = {"page": 0, "bbox": [x3, y3 - 3, x3 + 430, y3 + 12], "text": outcome}

    # Add more content on page 1 for richer testing
    c.setFont("Helvetica", 10)
    abstract = "Methods: Single-centre parallel RCT (n=50). Randomised 1:1."
    x4, y4 = 72, 630
    c.drawString(x4, y4, abstract)
    boxes["p1_methods"] = {"page": 0, "bbox": [x4, y4 - 3, x4 + 380, y4 + 10], "text": abstract}

    conclusion = "Conclusion: VR rehab is superior to standard PT for cerebellar stroke."
    x5, y5 = 72, 610
    c.drawString(x5, y5, conclusion)
    boxes["p1_conclusion"] = {"page": 0, "bbox": [x5, y5 - 3, x5 + 420, y5 + 10], "text": conclusion}

    c.showPage()

    # ---- Page 2: Table-like block ----
    c.setFont("Helvetica-Bold", 14)
    hdr = "Table 1. Baseline characteristics"
    x, y = 72, 730
    c.drawString(x, y, hdr)
    boxes["p2_table_header"] = {"page": 1, "bbox": [x, y - 4, x + 320, y + 14], "text": hdr}

    c.setFont("Helvetica", 11)
    rows = [
        "Age, mean (SD)   64.2 (9.1)",
        "Male, n (%)      28 (56%)",
        "NIHSS, median     4 [2\u20137]",
        "Diabetes, n (%)   12 (24%)",
        "Hypertension      31 (62%)",
    ]
    x, y = 90, 700
    for i, r in enumerate(rows):
        yy = y - i * 18
        c.drawString(x, yy, r)
        boxes[f"p2_row_{i + 1}"] = {"page": 1, "bbox": [x, yy - 3, x + 260, yy + 11], "text": r}

    c.save()

    payload = {
        "meta": {"pagesize": [width, height], "origin": "bottom-left", "units": "pt"},
        "boxes": boxes,
    }
    Path(out_truth_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_truth_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def make_pred_from_truth(
    truth_json: str,
    out_pred_json: str,
    dx: float = 0.0,
    dy: float = 0.0,
    *,
    drop_keys: Optional[list] = None,
    text_noise: float = 0.0,
) -> None:
    """Create a prediction file from truth, optionally introducing drift.

    Parameters
    ----------
    dx, dy : float
        Shift all bboxes by (dx, dy) points.
    drop_keys : list, optional
        Keys to drop from predictions (simulates missing boxes).
    text_noise : float
        Fraction of characters to corrupt (0.0 = perfect, 0.1 = 10%).
    """
    import random

    data = json.loads(Path(truth_json).read_text(encoding="utf-8"))
    if drop_keys:
        for k in drop_keys:
            data["boxes"].pop(k, None)

    for b in data["boxes"].values():
        x1, y1, x2, y2 = b["bbox"]
        b["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        if text_noise > 0 and b.get("text"):
            chars = list(b["text"])
            n_corrupt = max(1, int(len(chars) * text_noise))
            for _ in range(n_corrupt):
                idx = random.randint(0, len(chars) - 1)
                chars[idx] = random.choice("abcdefghijklmnopqrstuvwxyz0123456789")
            b["text"] = "".join(chars)

    Path(out_pred_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_pred_json).write_text(json.dumps(data, indent=2), encoding="utf-8")


def cli_main():
    """CLI entry point for demo generation."""
    import argparse

    ap = argparse.ArgumentParser(prog="bbox-guard-demo",
                                 description="Generate demo PDF + ground-truth boxes.")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory (default: bbox_guard/demo/)")
    ap.add_argument("--dx", type=float, default=0.0, help="X drift for prediction")
    ap.add_argument("--dy", type=float, default=0.0, help="Y drift for prediction")
    args = ap.parse_args()

    if args.out_dir:
        demo_dir = Path(args.out_dir)
    else:
        demo_dir = Path(__file__).resolve().parent

    demo_dir.mkdir(parents=True, exist_ok=True)
    pdf = str(demo_dir / "sample.pdf")
    truth = str(demo_dir / "truth_boxes.json")
    pred = str(demo_dir / "pred_boxes.json")

    make_demo_pdf(pdf, truth)
    make_pred_from_truth(truth, pred, dx=args.dx, dy=args.dy)
    print(f"Wrote: {pdf}\n       {truth}\n       {pred}")


if __name__ == "__main__":
    cli_main()
