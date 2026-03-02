# bbox-guard

**Bounding-box drift and page-misalignment regression harness for PDF extraction pipelines.**

Detects regressions in PDF extraction engines (GROBID, Nougat, Marker, or custom) by comparing predicted bounding boxes against ground truth, with CI-ready threshold gating and provenance tracking.

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  Source PDF  │───▶│  Extraction  │───▶│  pred.json   │
│              │    │  Engine      │    │  (bboxes)    │
└─────────────┘    └──────────────┘    └──────┬───────┘
                                              │
                   ┌──────────────┐           │
                   │  truth.json  │───────────┼──▶ ┌──────────────────┐
                   │  (ground     │           │    │  bbox-guard      │
                   │   truth)     │           │    │  ┌─────────────┐ │
                   └──────────────┘           └───▶│  │ IoU, GIoU   │ │
                                                   │  │ Center shift│ │
                                                   │  │ Text sim    │ │
                                                   │  │ P/R/F1      │ │
                                                   │  │ Page hashes │ │
                                                   │  └─────────────┘ │
                                                   │         │        │
                                                   │    ┌────▼─────┐  │
                                                   │    │  PASS /  │  │
                                                   │    │  FAIL    │  │
                                                   │    └──────────┘  │
                                                   └──────────────────┘
```

## Features

| Feature | Description |
|---------|-------------|
| **IoU + GIoU** | Standard and Generalized Intersection-over-Union |
| **Center shift** | Euclidean distance between bbox centres (pt) |
| **Text similarity** | Normalised Levenshtein distance |
| **P/R/F1** | Precision, Recall, F1 at configurable IoU thresholds |
| **Per-page aggregation** | Metrics broken down by page |
| **Page hashing** | aHash, dHash, pHash for visual page-level drift; text-hash fallback |
| **Page swap detection** | Cross-page confusion matrix to catch reordering |
| **GROBID loader** | TEI-XML with `coords` attribute parsing (multi-token, Y-flip) |
| **Nougat loader** | JSON bbox export with DPI normalisation |
| **Marker loader** | Marker v2 JSON blocks + optional line-level detail |
| **Auto-detect format** | Heuristic loader selection from file extension + content |
| **YAML config** | Configurable thresholds for CI gating |
| **CI gate** | `--gate` flag exits non-zero on threshold breach |
| **Multi-engine** | Compare N prediction files against one truth |
| **Markdown report** | Summary, per-box table, ASCII histogram, page hashes |
| **HTML report** | Self-contained HTML with SVG bbox overlays on rendered pages |
| **Provenance** | PROV-JSON / PROV-N sidecar with input tracking and chain support |
| **GitHub Actions CI** | Matrix (3.10–3.12), drift-detection job, artifact upload |

## Installation

```bash
pip install -e ".[dev]"
```

Dependencies: `numpy`, `pillow`, `pymupdf`, `pyyaml`. Dev extras add `pytest`, `pytest-cov`, and `reportlab` (for demo PDF generation).

## Quickstart

```bash
# Generate demo PDF + ground-truth + perfect prediction
python -m bbox_guard.demo.generate_demo

# Run tests
pytest -v

# Compare prediction against truth
bbox-guard-compare \
  --pdf bbox_guard/demo/sample.pdf \
  --truth bbox_guard/demo/truth_boxes.json \
  --pred bbox_guard/demo/pred_boxes.json \
  --out out/report.json \
  --gate

# Generate reports
bbox-guard-report-md out/report.json -o out/report.md
bbox-guard-report-html out/report.json -o out/report.html --pdf bbox_guard/demo/sample.pdf

# Emit provenance
bbox-guard-provenance bbox_guard/demo/pred_boxes.json \
  -o out/pred_boxes.prov.json \
  --name demo-run --engine synthetic \
  --inputs bbox_guard/demo/sample.pdf
```

## Simulate Drift

```bash
# Introduce 8pt horizontal drift — should FAIL CI thresholds
python -c "
from bbox_guard.demo.generate_demo import make_pred_from_truth
make_pred_from_truth(
    'bbox_guard/demo/truth_boxes.json',
    'bbox_guard/demo/pred_drifted.json',
    dx=8, dy=0
)"

bbox-guard-compare \
  --pdf bbox_guard/demo/sample.pdf \
  --truth bbox_guard/demo/truth_boxes.json \
  --pred bbox_guard/demo/pred_drifted.json \
  --out out/drift_report.json \
  --gate
# → exit code 1, violations listed
```

## Multi-Engine Comparison

```bash
bbox-guard-compare \
  --pdf paper.pdf \
  --truth truth.json \
  --pred grobid_pred.json nougat_pred.json marker_pred.json \
  --out out/multi_report.json \
  --gate
```

## Wiring Real Engines

### GROBID

```bash
# Run GROBID with coordinates
curl -X POST "http://localhost:8070/api/processFulltextDocument" \
  -F "input=@paper.pdf" \
  -F "teiCoordinates=true" \
  -o grobid_output.tei.xml

# bbox-guard auto-detects TEI XML
bbox-guard-compare --pdf paper.pdf --truth truth.json --pred grobid_output.tei.xml --out report.json
```

### Nougat

```bash
# Run Nougat with bbox export
nougat paper.pdf --bboxes -o nougat_output.json

# bbox-guard auto-detects Nougat format
bbox-guard-compare --pdf paper.pdf --truth truth.json --pred nougat_output.json --out report.json
```

### Marker

```bash
# Run Marker v2 with JSON output
marker_single paper.pdf --output_format json -o marker_output.json

# bbox-guard auto-detects Marker format
bbox-guard-compare --pdf paper.pdf --truth truth.json --pred marker_output.json --out report.json
```

### Custom Engine

Produce a JSON file in bbox-guard's native format:

```json
{
  "meta": {
    "pagesize": [612.0, 792.0],
    "origin": "bottom-left",
    "units": "pt"
  },
  "boxes": {
    "title_0": {
      "page": 0,
      "bbox": [72, 716, 452, 736],
      "text": "Paper Title Here"
    }
  }
}
```

## Configuration

Create `bbox_guard.yml` or pass `--config path/to/config.yml`:

```yaml
thresholds:
  iou_median_min: 0.90
  iou_p10_min: 0.70
  center_shift_max_max: 5.0
  center_shift_median_max: 2.0
  text_sim_mean_min: 0.80
  f1_at_50_min: 0.80
  f1_at_75_min: 0.60

hash_mode: ahash  # ahash | dhash | phash | text
```

## CLI Reference

| Command | Description |
|---------|-------------|
| `bbox-guard-compare` | Run truth vs. prediction comparison with threshold gating |
| `bbox-guard-report-md` | Generate Markdown report from JSON |
| `bbox-guard-report-html` | Generate HTML report with SVG overlays |
| `bbox-guard-provenance` | Emit PROV-JSON/PROV-N sidecar |
| `bbox-guard-demo` | Generate demo PDF + boxes |

### `bbox-guard-compare`

```
bbox-guard-compare --pdf FILE --truth FILE --pred FILE [FILE ...] --out FILE
                   [--truth-fmt {json,grobid,nougat,marker}]
                   [--pred-fmt {json,grobid,nougat,marker}]
                   [--hash-mode {ahash,dhash,phash,text}]
                   [--config FILE]
                   [--gate]
```

- `--gate`: Exit with code 1 if any threshold is breached (for CI).
- `--pred`: Accepts multiple files for multi-engine comparison.
- `--config`: YAML file overriding default thresholds.

## Project Structure

```
bbox_guard/
├── __init__.py
├── cli.py                          # CLI entry points
├── bbox_guard.yml                  # Default config
├── demo/
│   ├── generate_demo.py            # Demo PDF + boxes generator
│   ├── sample.pdf                  # Generated demo PDF
│   ├── truth_boxes.json            # Ground truth
│   └── pred_boxes.json             # Default prediction (perfect)
├── eval/
│   ├── bbox_metrics.py             # IoU, GIoU, center-shift, text-sim, P/R/F1
│   ├── page_hash.py                # aHash, dHash, pHash, text-hash, page-swap detection
│   ├── normalize_coords.py         # Y-flip, DPI rescale, MediaBox/CropBox
│   └── loaders/
│       ├── __init__.py             # Unified loader registry + auto-detect
│       ├── json_boxes.py           # Native bbox-guard JSON
│       ├── grobid.py               # GROBID TEI-XML + coords
│       ├── nougat.py               # Nougat JSON bbox export
│       └── marker.py               # Marker v2 JSON blocks
├── harness/
│   ├── run_compare.py              # Comparison engine + threshold gating
│   ├── report_md.py                # Markdown report renderer
│   └── report_html.py              # HTML report with SVG overlays
└── provenance/
    └── prov_emit.py                # PROV-JSON / PROV-N sidecar emitter

tests/
└── test_regression.py              # Comprehensive test suite

.github/workflows/
└── bbox-ci.yml                     # CI: matrix, drift-detection, badges
```

## Coordinate Convention

This project uses PDF points (1 pt = 1/72 inch) with **bottom-left origin** as the canonical coordinate system. All loaders normalise to this convention. Use the normalisation utilities when integrating:

```python
from bbox_guard.eval.normalize_coords import flip_y_bbox, dpi_rescale_bbox, normalize_bbox

# Flip GROBID's top-left Y to bottom-left
bbox = flip_y_bbox((72, 100, 272, 120), page_height=792)

# Convert Nougat's 96-DPI pixels to 72-DPI PDF points
bbox = dpi_rescale_bbox((96, 128, 480, 192), from_dpi=96, to_dpi=72)

# All-in-one
bbox = normalize_bbox(
    (96, 128, 480, 192),
    page_height=792,
    source_origin="top-left",
    from_dpi=96,
    to_dpi=72,
)
```

## License

MIT
