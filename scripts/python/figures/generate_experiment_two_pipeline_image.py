"""Generate Figure 1: Experiment 2 pipeline overview diagram (SVG -> PDF)."""

from __future__ import annotations

import argparse
import base64
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from Image_Authenticity_prediction.main.Utils.paper_style import PAPER_FIGURES_DIR

DEFAULT_PDF_OUTPUT = PAPER_FIGURES_DIR / "experiment_2_pipeline_overview.pdf"
DEFAULT_STACKED_MAPS = PAPER_FIGURES_DIR / "stacked_maps.png"

FONT_TITLE = "Arial, Helvetica, sans-serif"
FONT_BODY = "Arial, Helvetica, sans-serif"
BG_COLOR = "#ffffff"
BOX_BG = "#ffffff"
STROKE = "#000000"
BOX_WIDTH = 3
ARROW_COLOR = "#000000"
ARROW_WIDTH = 4.5


def build_pipeline_svg(stacked_maps_path: Path) -> str:
    """Construct the Experiment 2 pipeline overview SVG markup."""
    stacked_maps_b64 = base64.b64encode(stacked_maps_path.read_bytes()).decode("ascii")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2160 1240" width="2160" height="1240">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="{ARROW_COLOR}" />
    </marker>
    <radialGradient id="heat-core" cx="50%" cy="50%" r="50%" fx="45%" fy="45%">
      <stop offset="0%" stop-color="#ff3300" stop-opacity="1.0" />
      <stop offset="20%" stop-color="#ff7700" stop-opacity="1.0" />
      <stop offset="45%" stop-color="#ffcc00" stop-opacity="0.95" />
      <stop offset="70%" stop-color="#11aa44" stop-opacity="0.6" />
      <stop offset="90%" stop-color="#2233aa" stop-opacity="0.4" />
      <stop offset="100%" stop-color="#0d1b40" stop-opacity="0.1" />
    </radialGradient>
    <linearGradient id="layer-bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1c2d5a" />
      <stop offset="100%" stop-color="#09132e" />
    </linearGradient>
  </defs>

  <rect width="2160" height="1240" fill="{BG_COLOR}" />

  <g id="connectors" fill="none" stroke="{ARROW_COLOR}" stroke-width="{ARROW_WIDTH}">
    <path d="M 279, 290 L 279, 370" marker-end="url(#arrow)" />
    <path d="M 538, 615 L 605, 615" />
    <path d="M 605, 205 L 605, 1030" />
    <path d="M 605, 205 L 760, 205" marker-end="url(#arrow)" />
    <path d="M 605, 615 L 760, 615" marker-end="url(#arrow)" />
    <path d="M 605, 1030 L 760, 1030" marker-end="url(#arrow)" />
  </g>
  <g font-family="{FONT_BODY}" font-style="italic" font-size="30" font-weight="bold" text-anchor="middle" fill="#000000">
    <text x="682" y="187">Path A</text>
    <text x="682" y="597">Path B</text>
    <text x="682" y="1012">Path C</text>
  </g>

  <g id="box-input-image-set">
    <rect x="20" y="20" width="518" height="270" fill="{BOX_BG}" stroke="{STROKE}" stroke-width="{BOX_WIDTH}" />
    <text x="52" y="82" font-family="{FONT_TITLE}" font-weight="bold" font-size="48" fill="#000000">Input Image Set</text>
    <text x="52" y="148" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="52" dy="0">Held-out test set (N = 273</tspan>
      <tspan x="52" dy="38">images) evaluated by humans</tspan>
      <tspan x="52" dy="38">making authenticity and quality</tspan>
      <tspan x="52" dy="38">ratings.</tspan>
    </text>
  </g>

  <g id="box-generate-explanation-maps">
    <rect x="20" y="380" width="518" height="840" fill="{BOX_BG}" stroke="{STROKE}" stroke-width="{BOX_WIDTH}" />
    <text x="52" y="440" font-family="{FONT_TITLE}" font-weight="bold" font-size="48" fill="#000000">
      <tspan x="52" dy="0">Generate</tspan>
      <tspan x="52" dy="46">Explanation Maps</tspan>
    </text>
    <text x="52" y="555" font-family="{FONT_BODY}" font-size="29" fill="#000000">
      <tspan x="52" dy="0">10 independent model variants</tspan>
      <tspan x="52" dy="36">per architecture across 3 XAI</tspan>
      <tspan x="52" dy="36">paradigms:</tspan>
    </text>
    <text x="52" y="678" font-family="{FONT_BODY}" font-size="29" fill="#000000">
      <tspan font-weight="bold">• Grad-CAM:</tspan><tspan dx="8">Gradient-based</tspan>
      <tspan x="72" dy="34">activation</tspan>
    </text>
    <text x="52" y="765" font-family="{FONT_BODY}" font-size="29" fill="#000000">
      <tspan font-weight="bold">• MPM:</tspan><tspan dx="8">Multi-scale occlusion</tspan>
      <tspan x="72" dy="34">(pixel perturbation)</tspan>
    </text>
    <text x="52" y="852" font-family="{FONT_BODY}" font-size="29" fill="#000000">
      <tspan font-weight="bold">• LIME:</tspan><tspan dx="8">Superpixel surrogate</tspan>
      <tspan x="72" dy="34">modeling</tspan>
    </text>
    <image href="data:image/png;base64,{stacked_maps_b64}" x="92" y="915" width="373" height="280" preserveAspectRatio="xMidYMid meet" />
  </g>

  <g id="box-within-architecture">
    <rect x="770" y="20" width="1370" height="370" fill="{BOX_BG}" stroke="{STROKE}" stroke-width="{BOX_WIDTH}" />
    <text x="812" y="88" font-family="{FONT_TITLE}" font-weight="bold" font-size="48" fill="#000000">Within-Architecture Consistency</text>
    <text x="812" y="156" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Per-image consistency</text>
    <text x="812" y="212" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="812" dy="0">• Within each architecture and method,</tspan>
      <tspan x="834" dy="36">compare the 10 variant maps per image.</tspan>
      <tspan x="812" dy="46">• Uses pairwise spatial correlation and</tspan>
      <tspan x="834" dy="36">Intersection Over Union (IoU).</tspan>
    </text>
    <text x="1480" y="156" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Analyses</text>
    <text x="1480" y="212" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="1480" dy="0">• Mean and SD of intra-model</tspan>
      <tspan x="1502" dy="36">stability.</tspan>
      <tspan x="1480" dy="46">• Relation between explanation</tspan>
      <tspan x="1502" dy="36">consistency and human</tspan>
      <tspan x="1502" dy="36">authenticity ratings.</tspan>
    </text>
  </g>

  <g id="box-across-architecture">
    <rect x="770" y="420" width="1370" height="390" fill="{BOX_BG}" stroke="{STROKE}" stroke-width="{BOX_WIDTH}" />
    <text x="812" y="488" font-family="{FONT_TITLE}" font-weight="bold" font-size="48" fill="#000000">Across-Architecture Consistency</text>
    <text x="812" y="556" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Per-image agreement score</text>
    <text x="812" y="612" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="812" dy="0">• For each architecture and method, average</tspan>
      <tspan x="834" dy="36">the 10 variant maps into an architecture</tspan>
      <tspan x="834" dy="36">prototype.</tspan>
      <tspan x="812" dy="46">• Correlate prototypes across all architecture</tspan>
      <tspan x="834" dy="36">pairs for each explanation method.</tspan>
    </text>
    <text x="1480" y="556" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Analyses</text>
    <text x="1480" y="612" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="1480" dy="0">• Mean and SD of prototype</tspan>
      <tspan x="1502" dy="36">agreement across distinct</tspan>
      <tspan x="1502" dy="36">architectures (pairwise</tspan>
      <tspan x="1502" dy="36">correlation and IoU@15%).</tspan>
    </text>
  </g>

  <g id="box-cross-method">
    <rect x="770" y="840" width="1370" height="380" fill="{BOX_BG}" stroke="{STROKE}" stroke-width="{BOX_WIDTH}" />
    <text x="812" y="902" font-family="{FONT_TITLE}" font-weight="bold" font-size="48" fill="#000000">Cross-Method Agreement</text>
    <text x="812" y="966" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Per-image agreement score</text>
    <text x="812" y="1020" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="812" dy="0">• For each image and architecture, average</tspan>
      <tspan x="834" dy="36">the 10 variant maps into an architecture</tspan>
      <tspan x="834" dy="36">prototype.</tspan>
      <tspan x="812" dy="46">• Correlate prototypes across all XAI</tspan>
      <tspan x="834" dy="36">methods for each architecture.</tspan>
    </text>
    <text x="1480" y="966" font-family="{FONT_TITLE}" font-weight="bold" font-size="33" fill="#000000">Analyses</text>
    <text x="1480" y="1020" font-family="{FONT_BODY}" font-size="30" fill="#000000">
      <tspan x="1480" dy="0">• Mean and SD of prototype</tspan>
      <tspan x="1502" dy="36">agreement across XAI methods</tspan>
      <tspan x="1502" dy="36">within each architecture (pairwise</tspan>
      <tspan x="1502" dy="36">correlation and IoU@15%).</tspan>
    </text>
  </g>
</svg>"""


def render_pipeline_figure(
    output_pdf: Path = DEFAULT_PDF_OUTPUT,
    stacked_maps_path: Path = DEFAULT_STACKED_MAPS,
    *,
    keep_svg: bool = False,
) -> Path:
    """Write SVG and render vector PDF via ``rsvg-convert``."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    svg_text = build_pipeline_svg(stacked_maps_path)
    if keep_svg:
        svg_path = output_pdf.with_suffix(".svg")
        svg_path.write_text(svg_text, encoding="utf-8")
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(output_pdf), str(svg_path)],
            check=True,
        )
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "pipeline.svg"
            svg_path.write_text(svg_text, encoding="utf-8")
            subprocess.run(
                ["rsvg-convert", "-f", "pdf", "-o", str(output_pdf), str(svg_path)],
                check=True,
            )
    return output_pdf


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-pdf", type=Path, default=DEFAULT_PDF_OUTPUT)
    parser.add_argument("--stacked-maps", type=Path, default=DEFAULT_STACKED_MAPS)
    parser.add_argument("--keep-svg", action="store_true")
    args = parser.parse_args(argv)
    out = render_pipeline_figure(
        output_pdf=args.output_pdf,
        stacked_maps_path=args.stacked_maps,
        keep_svg=args.keep_svg,
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
