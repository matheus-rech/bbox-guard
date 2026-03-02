"""CLI entry points for bbox-guard (mapped in pyproject.toml [project.scripts])."""
from __future__ import annotations

import argparse
import sys


def cli_report_md():
    ap = argparse.ArgumentParser(prog="bbox-guard-report-md",
                                 description="Render a Markdown report from a JSON report.")
    ap.add_argument("report_json", help="Path to the JSON report from bbox-guard-compare")
    ap.add_argument("-o", "--out", required=True, help="Output .md path")
    args = ap.parse_args()

    from bbox_guard.harness.report_md import render_report
    render_report(args.report_json, args.out)
    print(f"Wrote {args.out}")


def cli_report_html():
    ap = argparse.ArgumentParser(prog="bbox-guard-report-html",
                                 description="Render an HTML report with SVG bbox overlays.")
    ap.add_argument("report_json", help="Path to the JSON report from bbox-guard-compare")
    ap.add_argument("-o", "--out", required=True, help="Output .html path")
    ap.add_argument("--pdf", default=None, help="Source PDF (for page overlays)")
    ap.add_argument("--zoom", type=float, default=1.5, help="Zoom for page renders")
    args = ap.parse_args()

    from bbox_guard.harness.report_html import render_html_report
    render_html_report(args.report_json, args.out, pdf_path=args.pdf, zoom=args.zoom)
    print(f"Wrote {args.out}")


def cli_provenance():
    ap = argparse.ArgumentParser(prog="bbox-guard-provenance",
                                 description="Emit a PROV sidecar for a prediction file.")
    ap.add_argument("entity", help="Path to the entity (e.g., pred_boxes.json)")
    ap.add_argument("-o", "--out", required=True, help="Output provenance file path")
    ap.add_argument("--name", default="run", help="Activity name")
    ap.add_argument("--engine", default="unknown", help="Engine name")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input entity paths (PDF, config, etc.)")
    ap.add_argument("--chain-from", default=None, help="Previous provenance file to chain from")
    ap.add_argument("--fmt", choices=["json", "provn"], default="json", help="Output format")
    args = ap.parse_args()

    from bbox_guard.provenance.prov_emit import emit_prov
    emit_prov(
        args.entity,
        {"name": args.name, "engine": args.engine},
        args.out,
        input_entities=args.inputs,
        chain_from=args.chain_from,
        fmt=args.fmt,
    )
    print(f"Wrote {args.out}")
