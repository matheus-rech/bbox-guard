"""Comprehensive test suite for bbox-guard.

Covers:
- Metric correctness (IoU, GIoU, center-shift, text-similarity)
- Precision/Recall/F1 at IoU thresholds
- Parametric drift tests
- Loader round-trips (JSON, GROBID, Nougat, Marker)
- Edge cases (empty, missing keys, page mismatch)
- Page hash stability
- Threshold gating
- Provenance emission
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest

from bbox_guard.eval.bbox_metrics import (
    BoxMatch,
    area,
    center_shift,
    giou,
    iou,
    precision_recall_f1,
    score_boxes,
    summarize,
    summarize_per_page,
    text_similarity,
)
from bbox_guard.eval.normalize_coords import (
    dpi_rescale_bbox,
    flip_y_bbox,
    normalize_bbox,
    rescale_bbox,
)
from bbox_guard.eval.page_hash import (
    hamming_hex,
    hamming_similarity,
    page_ahashes,
    page_hashes,
    page_text_hashes,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEMO = ROOT / "bbox_guard" / "demo"


# ========================================================================
# Metric unit tests
# ========================================================================

class TestIoU:
    def test_perfect_overlap(self):
        b = (0, 0, 10, 10)
        assert iou(b, b) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = (0, 0, 10, 10)
        b = (5, 5, 15, 15)
        # Intersection = 5*5 = 25, Union = 100+100-25 = 175
        assert iou(a, b) == pytest.approx(25 / 175)

    def test_contained(self):
        outer = (0, 0, 20, 20)
        inner = (5, 5, 10, 10)
        # Inter = 25, Union = 400 + 25 - 25 = 400
        assert iou(outer, inner) == pytest.approx(25 / 400)

    def test_zero_area(self):
        assert iou((0, 0, 0, 0), (0, 0, 10, 10)) == 0.0


class TestGIoU:
    def test_perfect(self):
        b = (0, 0, 10, 10)
        assert giou(b, b) == pytest.approx(1.0)

    def test_no_overlap_penalised(self):
        val = giou((0, 0, 10, 10), (20, 20, 30, 30))
        assert val < 0.0  # GIoU penalises distant boxes

    def test_range(self):
        val = giou((0, 0, 10, 10), (5, 5, 15, 15))
        assert -1.0 <= val <= 1.0


class TestCenterShift:
    def test_same(self):
        b = (0, 0, 10, 10)
        assert center_shift(b, b) == 0.0

    def test_known_shift(self):
        a = (0, 0, 10, 10)  # center = (5, 5)
        b = (3, 4, 13, 14)  # center = (8, 9) → shift = 5.0
        assert center_shift(a, b) == pytest.approx(5.0)


class TestTextSimilarity:
    def test_identical(self):
        assert text_similarity("hello", "hello") == 1.0

    def test_empty(self):
        assert text_similarity("", "") == 1.0

    def test_completely_different(self):
        sim = text_similarity("abc", "xyz")
        assert 0.0 <= sim <= 1.0

    def test_partial(self):
        sim = text_similarity("hello", "hallo")
        assert 0.5 < sim < 1.0


class TestArea:
    def test_normal(self):
        assert area((0, 0, 10, 20)) == 200.0

    def test_degenerate(self):
        assert area((5, 5, 5, 5)) == 0.0


# ========================================================================
# Score + summary tests
# ========================================================================

class TestScoreBoxes:
    def _make_boxes(self, shift=0.0):
        truth = {
            "a": {"page": 0, "bbox": [0, 0, 10, 10], "text": "hello"},
            "b": {"page": 0, "bbox": [20, 20, 40, 40], "text": "world"},
        }
        pred = {
            "a": {"page": 0, "bbox": [0 + shift, 0 + shift, 10 + shift, 10 + shift], "text": "hello"},
            "b": {"page": 0, "bbox": [20 + shift, 20 + shift, 40 + shift, 40 + shift], "text": "world"},
        }
        return truth, pred

    def test_perfect(self):
        truth, pred = self._make_boxes(0.0)
        matches = score_boxes(truth, pred)
        assert len(matches) == 2
        assert all(m.iou == pytest.approx(1.0) for m in matches)

    def test_drift(self):
        truth, pred = self._make_boxes(5.0)
        matches = score_boxes(truth, pred)
        assert all(m.iou < 1.0 for m in matches)
        assert all(m.center_shift > 0 for m in matches)

    def test_missing_key(self):
        truth = {"a": {"page": 0, "bbox": [0, 0, 10, 10], "text": "hi"}}
        pred = {"b": {"page": 0, "bbox": [0, 0, 10, 10], "text": "hi"}}
        matches = score_boxes(truth, pred)
        assert len(matches) == 0


class TestPrecisionRecallF1:
    def test_perfect(self):
        truth = {"a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""}}
        pred = {"a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""}}
        matches = score_boxes(truth, pred)
        prf = precision_recall_f1(truth, pred, matches, 0.5)
        assert prf.precision == 1.0
        assert prf.recall == 1.0
        assert prf.f1 == 1.0

    def test_with_missing(self):
        truth = {
            "a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""},
            "b": {"page": 0, "bbox": [20, 20, 30, 30], "text": ""},
        }
        pred = {"a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""}}
        matches = score_boxes(truth, pred)
        prf = precision_recall_f1(truth, pred, matches, 0.5)
        assert prf.tp == 1
        assert prf.fn == 1  # "b" missing
        assert prf.recall < 1.0


class TestSummarize:
    def test_empty(self):
        s = summarize([])
        assert s["n"] == 0

    def test_basic(self):
        truth, pred = TestScoreBoxes()._make_boxes(0.0)
        matches = score_boxes(truth, pred)
        s = summarize(matches)
        assert s["n"] == 2
        assert s["iou_median"] == pytest.approx(1.0)

    def test_per_page(self):
        truth = {
            "a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""},
            "b": {"page": 1, "bbox": [0, 0, 10, 10], "text": ""},
        }
        pred = {
            "a": {"page": 0, "bbox": [0, 0, 10, 10], "text": ""},
            "b": {"page": 1, "bbox": [0, 0, 10, 10], "text": ""},
        }
        matches = score_boxes(truth, pred)
        pp = summarize_per_page(matches)
        assert 0 in pp
        assert 1 in pp


# ========================================================================
# Coordinate normalisation
# ========================================================================

class TestNormalize:
    def test_flip_y_roundtrip(self):
        b = (10, 20, 50, 80)
        flipped = flip_y_bbox(b, 100)
        back = flip_y_bbox(flipped, 100)
        for a, e in zip(back, b):
            assert a == pytest.approx(e)

    def test_rescale(self):
        b = (0, 0, 100, 100)
        scaled = rescale_bbox(b, (100, 100), (200, 200))
        assert scaled == (0, 0, 200, 200)

    def test_dpi_rescale(self):
        b = (0, 0, 150, 150)
        out = dpi_rescale_bbox(b, from_dpi=150, to_dpi=72)
        assert out[2] == pytest.approx(72.0)

    def test_normalize_all_in_one(self):
        b = (0, 0, 100, 100)
        out = normalize_bbox(b, page_height=200, source_origin="top-left",
                             from_dpi=72, to_dpi=72)
        # Y flip only: (0, 200-100, 100, 200-0) = (0, 100, 100, 200)
        assert out == (0, 100, 100, 200)


# ========================================================================
# Parametric drift tests
# ========================================================================

@pytest.mark.parametrize("dx,dy,expect_pass", [
    (0.0, 0.0, True),
    (0.5, 0.5, True),
    (3.0, 0.0, True),
    (6.0, 0.0, False),   # Should breach thresholds
    (0.0, 8.0, False),
    (10.0, 10.0, False),
])
def test_parametric_drift(dx, dy, expect_pass):
    """Verify that drift above ~5pt triggers threshold failures."""
    truth = json.loads((DEMO / "truth_boxes.json").read_text(encoding="utf-8"))["boxes"]
    # Apply drift to create pred
    pred = {}
    for k, v in truth.items():
        x1, y1, x2, y2 = v["bbox"]
        pred[k] = {**v, "bbox": [x1 + dx, y1 + dy, x2 + dx, y2 + dy]}

    matches = score_boxes(truth, pred)
    s = summarize(matches)

    if expect_pass:
        assert s["iou_median"] >= 0.85
        assert s["center_shift_median"] <= 3.0
    else:
        assert s["iou_median"] < 0.98 or s["center_shift_max"] > 5.0


# ========================================================================
# Page hash tests
# ========================================================================

class TestPageHash:
    def test_ahash_stability(self):
        pdf = str(DEMO / "sample.pdf")
        hashes = page_ahashes(pdf)
        assert len(hashes) >= 2
        # Self-comparison = 0 hamming
        assert hamming_hex(hashes[0], hashes[0]) == 0

    def test_text_hash(self):
        pdf = str(DEMO / "sample.pdf")
        hashes = page_text_hashes(pdf)
        assert len(hashes) >= 2
        assert all(len(h) == 64 for h in hashes)  # SHA-256

    @pytest.mark.parametrize("mode", ["ahash", "dhash", "phash"])
    def test_hash_modes(self, mode):
        pdf = str(DEMO / "sample.pdf")
        hashes = page_hashes(pdf, mode=mode)
        assert len(hashes) >= 2

    def test_hamming_similarity(self):
        assert hamming_similarity("ff", "ff") == 1.0
        assert hamming_similarity("ff", "00") < 1.0

    def test_different_pages_differ(self):
        pdf = str(DEMO / "sample.pdf")
        hashes = page_ahashes(pdf)
        if len(hashes) >= 2 and len(hashes[0]) == len(hashes[1]):
            # Pages should not be identical
            assert hamming_hex(hashes[0], hashes[1]) > 0


# ========================================================================
# Loader tests
# ========================================================================

class TestJsonLoader:
    def test_load(self):
        from bbox_guard.eval.loaders.json_boxes import load_boxes
        boxes = load_boxes(str(DEMO / "truth_boxes.json"))
        assert len(boxes) >= 5
        assert "p1_title" in boxes

    def test_load_meta(self):
        from bbox_guard.eval.loaders.json_boxes import load_meta
        meta = load_meta(str(DEMO / "truth_boxes.json"))
        assert meta["origin"] == "bottom-left"


class TestGrobidLoader:
    def test_parse_minimal_tei(self, tmp_path):
        """Create a minimal TEI XML and verify the loader extracts boxes."""
        tei = tmp_path / "test.tei.xml"
        tei.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader/>
  <text>
    <body>
      <p coords="1,72,100,200,20">Some paragraph text</p>
      <p coords="1,72,130,200,20;1,72,160,200,20">Multi-token element</p>
      <head coords="2,72,50,300,30">Table header</head>
    </body>
  </text>
</TEI>""", encoding="utf-8")

        from bbox_guard.eval.loaders.grobid import load_grobid_tei
        boxes = load_grobid_tei(str(tei), flip_y=False)
        assert len(boxes) >= 3
        # Check pages are 0-indexed
        pages = {b["page"] for b in boxes.values()}
        assert 0 in pages
        assert 1 in pages

    def test_with_flip_y(self, tmp_path):
        tei = tmp_path / "flip.tei.xml"
        tei.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text><body>
    <p coords="1,72,100,200,20">text</p>
  </body></text>
</TEI>""", encoding="utf-8")

        from bbox_guard.eval.loaders.grobid import load_grobid_tei
        no_flip = load_grobid_tei(str(tei), flip_y=False)
        with_flip = load_grobid_tei(str(tei), flip_y=True, page_height=792)
        # Y values should differ
        nf_bbox = list(no_flip.values())[0]["bbox"]
        wf_bbox = list(with_flip.values())[0]["bbox"]
        assert nf_bbox[1] != wf_bbox[1]


class TestNougatLoader:
    def test_parse(self, tmp_path):
        data = [
            {
                "page": 0,
                "text": "Some text",
                "bboxes": [
                    {"x": 10, "y": 20, "width": 100, "height": 50, "label": "paragraph", "text": "Some text"}
                ]
            }
        ]
        f = tmp_path / "nougat_out.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        from bbox_guard.eval.loaders.nougat import load_nougat
        boxes = load_nougat(str(f))
        assert len(boxes) >= 1
        b = list(boxes.values())[0]
        assert b["page"] == 0
        assert len(b["bbox"]) == 4

    def test_predictions_format(self, tmp_path):
        data = {"predictions": [{"page": 0, "text": "t", "bboxes": [
            {"x": 0, "y": 0, "width": 50, "height": 50, "label": "text", "text": "t"}
        ]}]}
        f = tmp_path / "nougat2.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        from bbox_guard.eval.loaders.nougat import load_nougat
        boxes = load_nougat(str(f))
        assert len(boxes) >= 1


class TestMarkerLoader:
    def test_parse(self, tmp_path):
        data = {
            "pages": [
                {
                    "page": 0,
                    "blocks": [
                        {"type": "text", "bbox": [72, 100, 500, 120], "text": "Hello world"},
                        {"type": "table", "bbox": [72, 200, 500, 400], "text": "Table content",
                         "lines": [
                             {"bbox": [72, 200, 500, 220], "text": "Row 1"},
                             {"bbox": [72, 220, 500, 240], "text": "Row 2"},
                         ]},
                    ]
                }
            ]
        }
        f = tmp_path / "marker_out.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        from bbox_guard.eval.loaders.marker import load_marker
        boxes = load_marker(str(f), flip_y=False)
        assert len(boxes) == 2  # 2 blocks, no lines

        boxes_with_lines = load_marker(str(f), flip_y=False, include_lines=True)
        assert len(boxes_with_lines) == 4  # 2 blocks + 2 lines

    def test_flat_list_format(self, tmp_path):
        data = [{"page": 0, "blocks": [
            {"type": "text", "bbox": [0, 0, 100, 100], "text": "x"}
        ]}]
        f = tmp_path / "marker_flat.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        from bbox_guard.eval.loaders.marker import load_marker
        boxes = load_marker(str(f), flip_y=False)
        assert len(boxes) == 1


class TestLoaderRegistry:
    def test_auto_detect_json(self):
        from bbox_guard.eval.loaders import detect_format
        assert detect_format(str(DEMO / "truth_boxes.json")) == "json"

    def test_auto_detect_grobid(self, tmp_path):
        f = tmp_path / "test.tei.xml"
        f.write_text("<TEI/>", encoding="utf-8")
        from bbox_guard.eval.loaders import detect_format
        assert detect_format(str(f)) == "grobid"

    def test_load_json_auto(self):
        from bbox_guard.eval.loaders import load
        boxes = load(str(DEMO / "truth_boxes.json"))
        assert len(boxes) >= 5


# ========================================================================
# Harness / threshold gating
# ========================================================================

class TestThresholdGating:
    def test_perfect_passes(self):
        from bbox_guard.harness.run_compare import run_single_compare
        report = run_single_compare(
            str(DEMO / "sample.pdf"),
            str(DEMO / "truth_boxes.json"),
            str(DEMO / "pred_boxes.json"),
        )
        assert report["pass"] is True
        assert len(report["violations"]) == 0

    def test_drift_fails(self, tmp_path):
        from bbox_guard.demo.generate_demo import make_pred_from_truth
        drifted = str(tmp_path / "drifted.json")
        make_pred_from_truth(str(DEMO / "truth_boxes.json"), drifted, dx=15, dy=15)

        from bbox_guard.harness.run_compare import run_single_compare
        report = run_single_compare(
            str(DEMO / "sample.pdf"),
            str(DEMO / "truth_boxes.json"),
            drifted,
        )
        assert report["pass"] is False
        assert len(report["violations"]) > 0


# ========================================================================
# Provenance
# ========================================================================

class TestProvenance:
    def test_emit_json(self, tmp_path):
        from bbox_guard.provenance.prov_emit import emit_prov
        out = str(tmp_path / "prov.json")
        emit_prov(
            str(DEMO / "pred_boxes.json"),
            {"name": "test-run", "engine": "demo"},
            out,
            input_entities=[str(DEMO / "sample.pdf")],
        )
        prov = json.loads(Path(out).read_text(encoding="utf-8"))
        assert "entity" in prov
        assert "activity" in prov
        assert "wasDerivedFrom" in prov

    def test_emit_provn(self, tmp_path):
        from bbox_guard.provenance.prov_emit import emit_prov
        out = str(tmp_path / "prov.provn")
        emit_prov(
            str(DEMO / "pred_boxes.json"),
            {"name": "test-run", "engine": "demo"},
            out,
            fmt="provn",
        )
        text = Path(out).read_text(encoding="utf-8")
        assert "document" in text
        assert "endDocument" in text

    def test_chain(self, tmp_path):
        from bbox_guard.provenance.prov_emit import emit_prov
        first = str(tmp_path / "first.prov.json")
        second = str(tmp_path / "second.prov.json")

        emit_prov(str(DEMO / "pred_boxes.json"),
                  {"name": "step1", "engine": "a"}, first)
        emit_prov(str(DEMO / "pred_boxes.json"),
                  {"name": "step2", "engine": "b"}, second,
                  chain_from=first)

        prov = json.loads(Path(second).read_text(encoding="utf-8"))
        # Should have a chain entity reference
        chain_ents = [k for k in prov["entity"] if "chain" in k]
        assert len(chain_ents) >= 1


# ========================================================================
# Report generation
# ========================================================================

class TestReports:
    def _get_report_json(self, tmp_path):
        from bbox_guard.harness.run_compare import run_single_compare
        report = run_single_compare(
            str(DEMO / "sample.pdf"),
            str(DEMO / "truth_boxes.json"),
            str(DEMO / "pred_boxes.json"),
        )
        rj = tmp_path / "report.json"
        rj.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return str(rj)

    def test_md_report(self, tmp_path):
        rj = self._get_report_json(tmp_path)
        out_md = str(tmp_path / "report.md")
        from bbox_guard.harness.report_md import render_report
        render_report(rj, out_md)
        text = Path(out_md).read_text(encoding="utf-8")
        assert "BBox Guard Report" in text
        assert "PASS" in text

    def test_html_report(self, tmp_path):
        rj = self._get_report_json(tmp_path)
        out_html = str(tmp_path / "report.html")
        from bbox_guard.harness.report_html import render_html_report
        render_html_report(rj, out_html, pdf_path=str(DEMO / "sample.pdf"))
        text = Path(out_html).read_text(encoding="utf-8")
        assert "<html" in text
        assert "PASS" in text
        assert "<svg" in text  # Should have SVG overlays


# ========================================================================
# Original regression test (backward compat)
# ========================================================================

def test_bbox_iou_and_shift_regression():
    """Original scaffold test — must still pass."""
    truth = json.loads((DEMO / "truth_boxes.json").read_text(encoding="utf-8"))["boxes"]
    pred = json.loads((DEMO / "pred_boxes.json").read_text(encoding="utf-8"))["boxes"]
    matches = score_boxes(truth, pred)
    s = summarize(matches)
    assert s["n"] >= 5
    assert s["iou_median"] >= 0.98
    assert s["center_shift_median"] <= 0.5


def test_page_hash_stability():
    """Original scaffold test — must still pass."""
    pdf = str(DEMO / "sample.pdf")
    try:
        hashes = page_ahashes(pdf)
    except Exception:
        hashes = page_text_hashes(pdf)
    assert len(hashes) == 2
    if len(hashes[0]) == len(hashes[1]):
        assert hamming_hex(hashes[0], hashes[0]) == 0
