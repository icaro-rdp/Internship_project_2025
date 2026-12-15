"""Generate the Appendix 3x3 booktabs figure of excluded AIGCIQA2023 examples.

Reads discarded stimulus metadata from ``removed_images_details.csv`` and
``prompt_exclusion_manifest.csv``, selects 9 representative examples (3 per
exclusion rule: Rule 1 Challenge-level, Rule 2 Category-level ``Illustrations``,
Rule 3 Entity & Scene-level), and renders a condensed 3-column ``booktabs``
LaTeX-style figure to vector PDF and 600 DPI PNG alongside a standalone
``.tex`` + ``thumbnails/`` export and a structured JSON manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from PIL import Image

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = (
    _PROJECT_ROOT / "Image_Authenticity_prediction" / "Dataset" / "AIGCIQA2023"
)
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "Outputs" / "paper_figures" / "excluded_examples"
DEFAULT_FILE_STEM = "excluded_dataset_examples"

RULE1_CHALLENGES: tuple[str, ...] = (
    "Imagination",
    "Style & Format",
    "Writing & Symbols",
)
RULE2_CATEGORY = "Illustrations"
RULE_ORDER: tuple[str, ...] = ("rule1", "rule2", "rule3")

RULE_METADATA: dict[str, tuple[str, str]] = {
    "rule1": (
        "Rule 1: Challenge-Level",
        "All prompts within excluded non-photo challenges",
    ),
    "rule2": (
        "Rule 2: Category-Level",
        "Graphic prompts in Illustrations category",
    ),
    "rule3": (
        "Rule 3: Entity & Scene",
        "Surreal, stylized, or toy entities in realistic scenes",
    ),
}

# Ordered 3x3 curated default specification: 3 Rule 1 + 3 Rule 2 + 3 Rule 3.
DEFAULT_SELECTION_SPEC: tuple[tuple[str, str, str, str], ...] = (
    ("rule1", "Imagination", "Produce & Plants", "578.png"),
    ("rule1", "Style & Format", "People", "1804.png"),
    ("rule1", "Writing & Symbols", "Indoor Scenes", "668.png"),
    ("rule2", "Complex", "Illustrations", "507.png"),
    ("rule2", "Fine-grained Detail", "Illustrations", "2146.png"),
    ("rule2", "Perspective", "Illustrations", "744.png"),
    ("rule3", "Fine-grained Detail", "Animals", "520.png"),
    ("rule3", "Complex", "Artifacts", "493.png"),
    ("rule3", "Fine-grained Detail", "World Knowledge", "156.png"),
)

RULE3_SUBTYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "toy": ("teddy bear", "lego"),
    "stylized": ("poster", "anime"),
}

# Palette and booktabs rule styling (Option 3 label/value contrast)
COLOR_RULE_DARK = "#111827"
COLOR_RULE_INTRA = "#E2E8F0"
COLOR_TEXT_DARK = "#0F172A"
COLOR_TEXT_VALUE = "#475569"
COLOR_TEXT_MUTED = "#475569"
COLOR_THUMB_EDGE = "#CBD5E1"


class ExcludedExamplesFigureError(Exception):
    """Base error raised for excluded dataset figure generation failures."""


@dataclass(frozen=True)
class SelectedExample:
    """Metadata and resolved image path for one card in the exclusion figure."""

    rule_id: str
    rule_title: str
    rule_subtitle: str
    challenge: str
    category: str
    prompt: str
    image_filename: str
    image_relpath: str
    image_abs_path: Path
    model: str
    quality: float
    authenticity: float
    correspondence: float


class ManifestRowRecord(TypedDict):
    """Serialized JSON manifest record for a single rendered card."""

    card_index: int
    rule_id: str
    rule_title: str
    rule_subtitle: str
    challenge: str
    category: str
    prompt: str
    image_filename: str
    image_relpath: str
    model: str
    quality: float
    authenticity: float
    correspondence: float


class ManifestMetadata(TypedDict):
    """Top-level metadata block stored in the output JSON manifest."""

    generated_at: str
    layout: str
    selection_mode: str
    seed: int | None
    num_examples: int
    dpi: int
    files: dict[str, str]


class ManifestPayload(TypedDict):
    """Complete JSON manifest structure exported beside the generated figure."""

    metadata: ManifestMetadata
    examples: list[ManifestRowRecord]


def classify_exclusion_rule(challenge: str, category: str) -> str:
    """Assign a removed prompt's (Challenge, Category) to rule1, rule2, or rule3.

    Args:
        challenge: Prompt challenge label from AIGCIQA2023.
        category: Prompt scene category label from AIGCIQA2023.

    Returns:
        Canonical rule key (``"rule1"``, ``"rule2"``, or ``"rule3"``).
    """
    if challenge in RULE1_CHALLENGES:
        return "rule1"
    if category == RULE2_CATEGORY:
        return "rule2"
    return "rule3"


def _classify_rule3_subtype(prompt: str) -> str:
    """Categorize a Rule 3 prompt into toy, stylized, or surreal sub-type."""
    lowered = prompt.lower()
    for subtype, keywords in RULE3_SUBTYPE_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return subtype
    return "surreal"


def resolve_image_path(image_relpath: str, dataset_dir: Path) -> Path:
    """Resolve an image path from ``removed_images_details.csv`` on disk.

    Args:
        image_relpath: Path string stored in the ``image_path`` CSV column.
        dataset_dir: Canonical dataset directory containing ``Image/allimg``.

    Returns:
        Existing resolved image file path.

    Raises:
        ExcludedExamplesFigureError: If no matching image file exists on disk.
    """
    clean_rel = image_relpath.strip().lstrip("./")
    candidates = [
        dataset_dir.parents[1] / clean_rel,
        dataset_dir / "Image" / "allimg" / Path(clean_rel).name,
        dataset_dir / clean_rel,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ExcludedExamplesFigureError(
        f"Excluded image '{image_relpath}' not found under {dataset_dir}."
    )


def load_removed_metadata(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> tuple[pd.DataFrame, set[str]]:
    """Load removed image rows and verified removed prompts from the dataset dir.

    Args:
        dataset_dir: Path to ``Image_Authenticity_prediction/Dataset/AIGCIQA2023``.

    Returns:
        Tuple of ``(removed_details_df, removed_prompts_set)``.

    Raises:
        ExcludedExamplesFigureError: If required CSV files are missing or malformed.
    """
    details_path = dataset_dir / "removed_images_details.csv"
    manifest_path = dataset_dir / "prompt_exclusion_manifest.csv"

    if not details_path.is_file():
        raise ExcludedExamplesFigureError(f"Missing removed images CSV: {details_path}")

    details_df = pd.read_csv(details_path)
    required_cols = {
        "Quality",
        "Authenticity",
        "Correspondence",
        "image_path",
        "model",
        "Challenge",
        "Category",
        "Prompt",
    }
    missing_cols = required_cols - set(details_df.columns)
    if missing_cols:
        raise ExcludedExamplesFigureError(
            f"CSV {details_path} missing columns: {sorted(missing_cols)}"
        )

    details_df = details_df.copy()
    details_df["prompt_clean"] = details_df["Prompt"].astype(str).str.strip()
    details_df["image_filename"] = details_df["image_path"].map(
        lambda val: Path(str(val).strip()).name
    )

    if manifest_path.is_file():
        manifest_df = pd.read_csv(manifest_path)
        removed_mask = manifest_df["Status"].astype(str).str.strip() == "Removed"
        removed_prompts = set(
            manifest_df.loc[removed_mask, "Prompt"].astype(str).str.strip()
        )
    else:
        removed_prompts = set(details_df["prompt_clean"])

    return details_df, removed_prompts


def _row_to_example(
    row: pd.Series,
    dataset_dir: Path,
    rule_id_override: str | None = None,
) -> SelectedExample:
    """Convert one DataFrame row into a validated ``SelectedExample``."""
    challenge = str(row["Challenge"]).strip()
    category = str(row["Category"]).strip()
    rule_id = rule_id_override or classify_exclusion_rule(challenge, category)
    rule_title, rule_subtitle = RULE_METADATA[rule_id]
    image_relpath = str(row["image_path"]).strip()
    image_abs_path = resolve_image_path(image_relpath, dataset_dir)
    return SelectedExample(
        rule_id=rule_id,
        rule_title=rule_title,
        rule_subtitle=rule_subtitle,
        challenge=challenge,
        category=category,
        prompt=str(row["Prompt"]).strip(),
        image_filename=Path(image_relpath).name,
        image_relpath=image_relpath,
        image_abs_path=image_abs_path,
        model=str(row["model"]).strip(),
        quality=float(row["Quality"]),
        authenticity=float(row["Authenticity"]),
        correspondence=float(row["Correspondence"]),
    )


def select_curated_examples(
    details_df: pd.DataFrame,
    removed_prompts: set[str],
    dataset_dir: Path,
) -> list[SelectedExample]:
    """Select the canonical 9 representative excluded examples (3 per Rule).

    Args:
        details_df: Loaded ``removed_images_details.csv`` DataFrame.
        removed_prompts: Verified set of removed prompt strings.
        dataset_dir: Dataset root directory for resolving image paths.

    Returns:
        Ordered list of 9 ``SelectedExample`` entries (3 Rule 1, 3 Rule 2, 3 Rule 3).

    Raises:
        ExcludedExamplesFigureError: If any curated entry cannot be matched uniquely.
    """
    examples: list[SelectedExample] = []
    for rule_id, challenge, category, fname in DEFAULT_SELECTION_SPEC:
        matches = details_df[
            (details_df["Challenge"] == challenge)
            & (details_df["Category"] == category)
            & (details_df["image_filename"] == fname)
        ]
        if len(matches) != 1:
            raise ExcludedExamplesFigureError(
                f"Expected unique match for ({challenge}, {category}, {fname}), "
                f"found {len(matches)}."
            )
        row = matches.iloc[0]
        if str(row["prompt_clean"]) not in removed_prompts:
            raise ExcludedExamplesFigureError(
                f"Prompt '{row['prompt_clean']}' is not marked Removed in manifest."
            )
        examples.append(_row_to_example(row, dataset_dir, rule_id_override=rule_id))
    return examples


def _pick_random_prompt_image(
    candidates_df: pd.DataFrame,
    rng: np.random.Generator,
    used_prompts: set[str],
    dataset_dir: Path,
    rule_id: str,
) -> SelectedExample:
    """Pick one random prompt from candidates (excluding used) and one image."""
    available = candidates_df[~candidates_df["prompt_clean"].isin(used_prompts)]
    pool = available if not available.empty else candidates_df
    if pool.empty:
        raise ExcludedExamplesFigureError(
            f"No candidate excluded images available for {rule_id}."
        )
    unique_prompts = sorted(pool["prompt_clean"].unique().tolist())
    chosen_prompt = str(rng.choice(unique_prompts))
    used_prompts.add(chosen_prompt)

    prompt_rows = pool[pool["prompt_clean"] == chosen_prompt].sort_values(
        "image_filename"
    )
    chosen_idx = int(rng.integers(0, len(prompt_rows)))
    return _row_to_example(
        prompt_rows.iloc[chosen_idx], dataset_dir, rule_id_override=rule_id
    )


def select_random_examples(
    details_df: pd.DataFrame,
    dataset_dir: Path,
    seed: int = 42,
) -> list[SelectedExample]:
    """Sample 9 representative examples stratified across Rules 1, 2, and 3 (3 each).

    Args:
        details_df: Loaded ``removed_images_details.csv`` DataFrame.
        dataset_dir: Dataset root directory for resolving image paths.
        seed: Random seed for reproducible sampling.

    Returns:
        Ordered list of 9 ``SelectedExample`` entries (3 Rule 1, 3 Rule 2, 3 Rule 3).

    Raises:
        ExcludedExamplesFigureError: If any exclusion bucket has no matching rows.
    """
    rng = np.random.default_rng(seed)
    used_prompts: set[str] = set()
    examples: list[SelectedExample] = []

    for challenge in RULE1_CHALLENGES:
        subset = details_df[details_df["Challenge"] == challenge]
        examples.append(
            _pick_random_prompt_image(subset, rng, used_prompts, dataset_dir, "rule1")
        )

    rule2_df = details_df[
        (~details_df["Challenge"].isin(RULE1_CHALLENGES))
        & (details_df["Category"] == RULE2_CATEGORY)
    ]
    for _ in range(3):
        examples.append(
            _pick_random_prompt_image(rule2_df, rng, used_prompts, dataset_dir, "rule2")
        )

    rule3_df = details_df[
        (~details_df["Challenge"].isin(RULE1_CHALLENGES))
        & (details_df["Category"] != RULE2_CATEGORY)
    ].copy()
    rule3_df["subtype"] = rule3_df["prompt_clean"].map(_classify_rule3_subtype)

    for subtype in ("surreal", "stylized", "toy"):
        sub_df = rule3_df[rule3_df["subtype"] == subtype]
        pool_df = sub_df if not sub_df.empty else rule3_df
        examples.append(
            _pick_random_prompt_image(pool_df, rng, used_prompts, dataset_dir, "rule3")
        )

    return examples


def select_explicit_examples(
    details_df: pd.DataFrame,
    dataset_dir: Path,
    image_names: Sequence[str] | None = None,
    prompt_queries: Sequence[str] | None = None,
    seed: int = 42,
) -> list[SelectedExample]:
    """Select examples explicitly by image filename or prompt substring query.

    Args:
        details_df: Loaded ``removed_images_details.csv`` DataFrame.
        dataset_dir: Dataset root directory for resolving image paths.
        image_names: Sequence of image filenames (e.g. ``578.png`` or ``578``).
        prompt_queries: Sequence of case-insensitive prompt substrings.
        seed: Random seed used when picking one image from a matched prompt.

    Returns:
        List of ``SelectedExample`` sorted in Rule 1 -> Rule 2 -> Rule 3 order.

    Raises:
        ExcludedExamplesFigureError: If an image or prompt query has no matches.
    """
    rng = np.random.default_rng(seed)
    examples: list[SelectedExample] = []

    if image_names:
        for raw_name in image_names:
            norm = raw_name.strip()
            if "." not in norm:
                norm = f"{norm}.png"
            matches = details_df[details_df["image_filename"] == norm]
            if matches.empty:
                raise ExcludedExamplesFigureError(
                    f"Image filename '{norm}' not found in removed_images_details.csv."
                )
            examples.append(_row_to_example(matches.iloc[0], dataset_dir))
    elif prompt_queries:
        for query in prompt_queries:
            matches = details_df[
                details_df["prompt_clean"].str.contains(
                    query.strip(), case=False, regex=False
                )
            ].sort_values("image_filename")
            if matches.empty:
                raise ExcludedExamplesFigureError(
                    f"No excluded prompt matched query '{query}'."
                )
            first_prompt = str(matches.iloc[0]["prompt_clean"])
            prompt_rows = matches[matches["prompt_clean"] == first_prompt]
            idx = int(rng.integers(0, len(prompt_rows)))
            examples.append(_row_to_example(prompt_rows.iloc[idx], dataset_dir))

    order_map = {rule_id: idx for idx, rule_id in enumerate(RULE_ORDER)}
    return sorted(examples, key=lambda item: order_map[item.rule_id])


def _measure_text_width_inches(
    text: str,
    fig: Figure,
    font_props: FontProperties,
) -> float:
    """Measure rendered single-line width in inches."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    probe = Text(0.0, 0.0, text, fontproperties=font_props)
    probe.set_figure(fig)
    bbox = probe.get_window_extent(renderer=renderer)
    return float(bbox.width / fig.dpi)


def _measure_text_height_inches(
    text: str,
    fig: Figure,
    font_props: FontProperties,
    linespacing: float = 1.24,
) -> float:
    """Measure rendered multi-line text height in inches."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    probe = Text(
        0.0,
        0.0,
        text,
        fontproperties=font_props,
        linespacing=linespacing,
    )
    probe.set_figure(fig)
    bbox = probe.get_window_extent(renderer=renderer)
    return float(bbox.height / fig.dpi)


def _wrap_plain_text(
    text: str,
    max_width_inches: float,
    fig: Figure,
    font_props: FontProperties,
) -> str:
    """Wrap plain text greedily to fit inside ``max_width_inches``."""
    words = text.split()
    if not words:
        return ""
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if _measure_text_width_inches(candidate, fig, font_props) <= max_width_inches:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return "\n".join(lines)


def _wrap_bullet_lines(
    label: str,
    value: str,
    max_width_inches: float,
    fig: Figure,
    fp_label: FontProperties,
    fp_value: FontProperties,
) -> list[tuple[str, str]]:
    """Wrap a bullet item into ``(prefix, text)`` line pairs with hanging indent."""
    prefix = f"\u2022 {label}: "
    prefix_w = _measure_text_width_inches(prefix, fig, fp_label)
    first_avail = max(0.35, max_width_inches - prefix_w)
    indent = "  "
    indent_w = _measure_text_width_inches(indent, fig, fp_value)
    next_avail = max(0.35, max_width_inches - indent_w)

    words = value.split()
    if not words:
        return [(prefix, "")]

    lines: list[tuple[str, str]] = []
    current = words[0]
    on_first = True
    for word in words[1:]:
        candidate = f"{current} {word}"
        limit = first_avail if on_first else next_avail
        if _measure_text_width_inches(candidate, fig, fp_value) <= limit:
            current = candidate
        else:
            lines.append((prefix if on_first else indent, current))
            current = word
            on_first = False
    lines.append((prefix if on_first else indent, current))
    return lines


def _group_examples_by_rule(
    examples: Sequence[SelectedExample],
) -> list[tuple[str, str, str, list[SelectedExample]]]:
    """Organize examples into ordered columns ``(rule_id, title, subtitle, items)``."""
    by_rule: dict[str, list[SelectedExample]] = {rule_id: [] for rule_id in RULE_ORDER}
    for example in examples:
        by_rule[example.rule_id].append(example)

    columns: list[tuple[str, str, str, list[SelectedExample]]] = []
    for rule_id in RULE_ORDER:
        items = by_rule[rule_id]
        if items:
            title, subtitle = RULE_METADATA[rule_id]
            columns.append((rule_id, title, subtitle, items))
    return columns


def render_booktabs_figure(
    examples: Sequence[SelectedExample],
    output_pdf: Path,
    output_png: Path,
    dpi: int = 600,
) -> None:
    """Render the 3-column ``booktabs`` figure of excluded dataset examples.

    Args:
        examples: Ordered sequence of ``SelectedExample`` items grouped across Rules.
        output_pdf: Destination path for vector PDF export.
        output_png: Destination path for raster PNG export.
        dpi: Resolution in dots per inch for raster PNG output.

    Raises:
        ExcludedExamplesFigureError: If ``examples`` is empty.
    """
    if not examples:
        raise ExcludedExamplesFigureError(
            "At least one example is required to render the figure."
        )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    columns = _group_examples_by_rule(examples)
    n_cols = len(columns)

    fig_w = 10.60 if n_cols == 3 else max(4.2, 3.6 * n_cols)
    margin_x = 0.14
    col_gap = 0.24
    table_w = fig_w - 2 * margin_x
    col_w = (table_w - max(0, n_cols - 1) * col_gap) / n_cols

    thumb_size = 0.92
    thumb_text_gap = 0.10
    text_w = col_w - thumb_size - thumb_text_gap

    fp_col_title = FontProperties(family="serif", weight="bold", size=9.4)
    fp_col_sub = FontProperties(family="serif", style="italic", size=7.9)
    fp_label = FontProperties(family="serif", weight="normal", size=7.6)
    fp_value = FontProperties(family="serif", weight="normal", size=7.6)
    fp_prompt = FontProperties(family="serif", style="italic", size=7.5)

    probe_fig = plt.figure(figsize=(fig_w, 2.0), dpi=300)

    header_blocks: list[tuple[str, str]] = []
    max_hdr_sub_h = 0.0
    title_h = _measure_text_height_inches(
        "Rule 1: Challenge-Level", probe_fig, fp_col_title, 1.15
    )
    for _, title, subtitle, _ in columns:
        sub_wrapped = _wrap_plain_text(subtitle, col_w, probe_fig, fp_col_sub)
        sub_h = _measure_text_height_inches(sub_wrapped, probe_fig, fp_col_sub, 1.20)
        max_hdr_sub_h = max(max_hdr_sub_h, sub_h)
        header_blocks.append((title, sub_wrapped))

    header_pad_top = 0.09
    header_pad_bot = 0.09
    header_gap_ts = 0.03
    header_h = header_pad_top + title_h + header_gap_ts + max_hdr_sub_h + header_pad_bot

    line_step = 0.145
    bullet_gap = 0.028

    prefix_widths = {
        "\u2022 Challenge: ": _measure_text_width_inches(
            "\u2022 Challenge: ", probe_fig, fp_label
        ),
        "\u2022 Category: ": _measure_text_width_inches(
            "\u2022 Category: ", probe_fig, fp_label
        ),
        "\u2022 Prompt: ": _measure_text_width_inches(
            "\u2022 Prompt: ", probe_fig, fp_label
        ),
        "  ": _measure_text_width_inches("  ", probe_fig, fp_value),
    }

    prepared_cols: list[
        list[tuple[SelectedExample, list[tuple[str, str, FontProperties]], float]]
    ] = []
    for _, _, _, items in columns:
        cards: list[
            tuple[SelectedExample, list[tuple[str, str, FontProperties]], float]
        ] = []
        for ex in items:
            segments: list[tuple[str, str, FontProperties]] = []
            for pfx, val in _wrap_bullet_lines(
                "Challenge", ex.challenge, text_w, probe_fig, fp_label, fp_value
            ):
                segments.append((pfx, val, fp_value))
            for pfx, val in _wrap_bullet_lines(
                "Category", ex.category, text_w, probe_fig, fp_label, fp_value
            ):
                segments.append((pfx, val, fp_value))
            for pfx, val in _wrap_bullet_lines(
                "Prompt",
                f"\u201c{ex.prompt}\u201d",
                text_w,
                probe_fig,
                fp_label,
                fp_prompt,
            ):
                segments.append((pfx, val, fp_prompt))

            extra_gaps = sum(
                1 for pfx, _, _ in segments[1:] if pfx.startswith("\u2022")
            )
            txt_h = len(segments) * line_step + extra_gaps * bullet_gap
            card_h = max(thumb_size, txt_h)
            cards.append((ex, segments, card_h))
        prepared_cols.append(cards)
    plt.close(probe_fig)

    max_cards = max(len(col) for col in prepared_cols)
    slot_heights = [
        max((col[r][2] for col in prepared_cols if r < len(col)), default=0.0)
        for r in range(max_cards)
    ]
    card_pad_y = 0.12
    margin_top = 0.08
    margin_bottom = 0.08
    body_pad_top = 0.10
    body_pad_bot = 0.10

    body_h = (
        body_pad_top
        + sum(slot_heights)
        + max(0, max_cards - 1) * (2 * card_pad_y)
        + body_pad_bot
    )
    fig_h = margin_top + header_h + body_h + margin_bottom

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor="white")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, fig_w)
    ax_bg.set_ylim(0.0, fig_h)
    ax_bg.axis("off")

    def draw_hline(x0: float, x1: float, y: float, color: str, lw: float) -> None:
        ax_bg.plot(
            [x0, x1],
            [y, y],
            color=color,
            linewidth=lw,
            solid_capstyle="butt",
            zorder=2,
        )

    y_top = fig_h - margin_top
    draw_hline(margin_x, margin_x + table_w, y_top, COLOR_RULE_DARK, 1.35)

    y_hdr_top = y_top - header_pad_top
    y_hdr_bot = y_top - header_h
    for c_idx, (title, sub_wrapped) in enumerate(header_blocks):
        cx0 = margin_x + c_idx * (col_w + col_gap)
        ax_bg.text(
            cx0,
            y_hdr_top,
            title,
            fontproperties=fp_col_title,
            color=COLOR_TEXT_DARK,
            ha="left",
            va="top",
        )
        ax_bg.text(
            cx0,
            y_hdr_top - title_h - header_gap_ts,
            sub_wrapped,
            fontproperties=fp_col_sub,
            color=COLOR_TEXT_MUTED,
            ha="left",
            va="top",
            linespacing=1.20,
        )
        draw_hline(cx0, cx0 + col_w, y_hdr_bot, COLOR_RULE_DARK, 0.80)

    y_slots_top: list[float] = []
    y_cur = y_hdr_bot - body_pad_top
    for r_idx, slot_h in enumerate(slot_heights):
        y_slots_top.append(y_cur)
        y_cur -= slot_h
        if r_idx < max_cards - 1:
            y_cur -= 2 * card_pad_y

    for c_idx, cards in enumerate(prepared_cols):
        cx0 = margin_x + c_idx * (col_w + col_gap)
        for r_idx, (ex, segments, _) in enumerate(cards):
            y_card_top = y_slots_top[r_idx]
            slot_h = slot_heights[r_idx]
            y_card_mid = y_card_top - slot_h / 2.0

            thumb_y = y_card_mid - thumb_size / 2.0
            ax_im = fig.add_axes(
                [
                    cx0 / fig_w,
                    thumb_y / fig_h,
                    thumb_size / fig_w,
                    thumb_size / fig_h,
                ]
            )
            with Image.open(ex.image_abs_path) as img_handle:
                img_arr = np.asarray(img_handle.convert("RGB"))
            ax_im.imshow(img_arr, aspect="equal")
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for spine in ax_im.spines.values():
                spine.set_edgecolor(COLOR_THUMB_EDGE)
                spine.set_linewidth(0.75)

            tx = cx0 + thumb_size + thumb_text_gap
            extra_gaps = sum(
                1 for pfx, _, _ in segments[1:] if pfx.startswith("\u2022")
            )
            total_txt_h = len(segments) * line_step + extra_gaps * bullet_gap
            y_line = y_card_mid + total_txt_h / 2.0 - line_step * 0.55

            for seg_idx, (pfx, val, fp_val) in enumerate(segments):
                if seg_idx > 0 and pfx.startswith("\u2022"):
                    y_line -= bullet_gap
                if pfx.startswith("\u2022"):
                    ax_bg.text(
                        tx,
                        y_line,
                        pfx,
                        fontproperties=fp_label,
                        color=COLOR_TEXT_DARK,
                        ha="left",
                        va="center",
                    )
                ax_bg.text(
                    tx + prefix_widths[pfx],
                    y_line,
                    val,
                    fontproperties=fp_val,
                    color=COLOR_TEXT_VALUE,
                    ha="left",
                    va="center",
                )
                y_line -= line_step

            if r_idx < len(cards) - 1:
                y_sep = y_card_top - slot_h - card_pad_y
                draw_hline(cx0, cx0 + col_w, y_sep, COLOR_RULE_INTRA, 0.50)

    y_bot = margin_bottom
    draw_hline(margin_x, margin_x + table_w, y_bot, COLOR_RULE_DARK, 1.35)

    fig.savefig(output_pdf, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(output_png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    logger.info("Saved PDF figure to %s", output_pdf)
    logger.info("Saved PNG figure (%d DPI) to %s", dpi, output_png)


def _escape_latex(text: str) -> str:
    """Escape special LaTeX characters in plain metadata or prompt text."""
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    escaped = text
    for old, new in replacements:
        escaped = escaped.replace(old, new)
    return escaped


def export_standalone_latex(
    examples: Sequence[SelectedExample],
    output_dir: Path,
    file_stem: str,
) -> tuple[Path, Path]:
    """Export a self-contained Overleaf ``standalone`` LaTeX 3-column source.

    Args:
        examples: Ordered sequence of ``SelectedExample`` items.
        output_dir: Output root directory where ``<file_stem>.tex`` and
            ``thumbnails/`` will be created.
        file_stem: Base filename without extension.

    Returns:
        Tuple of ``(tex_path, thumbnails_dir)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    thumbnails_dir = output_dir / "thumbnails"
    thumbnails_dir.mkdir(parents=True, exist_ok=True)
    tex_path = output_dir / f"{file_stem}.tex"

    columns = _group_examples_by_rule(examples)
    col_blocks: list[str] = []

    for _, title, subtitle, items in columns:
        card_lines: list[str] = []
        for idx, ex in enumerate(items):
            dest_thumb = thumbnails_dir / ex.image_filename
            shutil.copy2(ex.image_abs_path, dest_thumb)

            img_box = (
                rf"\begin{{minipage}}[c]{{2.2cm}}"
                rf"\includegraphics[width=2.15cm,height=2.15cm,keepaspectratio]"
                rf"{{thumbnails/{ex.image_filename}}}"
                rf"\end{{minipage}}"
            )
            bullets_box = (
                r"\begin{minipage}[c]{4.8cm}"
                r"\footnotesize\raggedright"
                r"\begin{itemize}[leftmargin=1.0em,itemsep=2pt,topsep=0pt,parsep=0pt]"
                rf"\item Challenge: \textcolor{{slatevalue}}{{{_escape_latex(ex.challenge)}}}"
                rf"\item Category: \textcolor{{slatevalue}}{{{_escape_latex(ex.category)}}}"
                rf"\item Prompt: \textcolor{{slatevalue}}{{\textit{{``{_escape_latex(ex.prompt)}''}}}}"
                r"\end{itemize}"
                r"\end{minipage}"
            )
            card_lines.append(f"{img_box}\\hfill{bullets_box}")
            if idx < len(items) - 1:
                card_lines.append(
                    r"\par\vspace{5pt}\textcolor{rulelight}{\hrule height 0.4pt}\vspace{5pt}"
                )

        col_tex = "\n".join(
            [
                r"\begin{minipage}[t]{7.3cm}",
                rf"\textbf{{{_escape_latex(title)}}}\\*[2pt]",
                rf"{{\footnotesize\textit{{\textcolor{{slatevalue}}{{{_escape_latex(subtitle)}}}}}}}\\[4pt]",
                r"\hrule height 0.75pt\vspace{6pt}",
                *card_lines,
                r"\end{minipage}",
            ]
        )
        col_blocks.append(col_tex)

    tex_content = "\n".join(
        [
            r"\documentclass[border=6pt]{standalone}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{graphicx}",
            r"\usepackage{enumitem}",
            r"\usepackage{xcolor}",
            r"\definecolor{slatevalue}{HTML}{475569}",
            r"\definecolor{rulelight}{HTML}{E2E8F0}",
            r"\begin{document}",
            r"\begin{minipage}{22.8cm}",
            r"\hrule height 1.2pt\vspace{6pt}",
            "\n\\hfill\n".join(col_blocks),
            r"\par\vspace{6pt}\hrule height 1.2pt",
            r"\end{minipage}",
            r"\end{document}",
            "",
        ]
    )
    tex_path.write_text(tex_content, encoding="utf-8")
    logger.info("Saved standalone LaTeX table to %s", tex_path)
    return tex_path, thumbnails_dir


def write_manifest(
    examples: Sequence[SelectedExample],
    output_json: Path,
    selection_mode: str,
    seed: int | None,
    dpi: int,
    files: dict[str, str],
) -> ManifestPayload:
    """Write a structured JSON manifest recording all selected examples.

    Args:
        examples: Ordered sequence of rendered ``SelectedExample`` entries.
        output_json: Output path for the JSON manifest file.
        selection_mode: Selection mode identifier (``curated``, ``random_stratified``,
            or ``explicit``).
        seed: Random seed used if stochastic sampling occurred, otherwise ``None``.
        dpi: Raster export DPI.
        files: Relative filenames of exported artifacts.

    Returns:
        The written ``ManifestPayload`` dictionary.
    """
    rows_payload: list[ManifestRowRecord] = []
    for card_idx, ex in enumerate(examples, start=1):
        ex_dict = asdict(ex)
        rows_payload.append(
            {
                "card_index": card_idx,
                "rule_id": str(ex_dict["rule_id"]),
                "rule_title": str(ex_dict["rule_title"]),
                "rule_subtitle": str(ex_dict["rule_subtitle"]),
                "challenge": str(ex_dict["challenge"]),
                "category": str(ex_dict["category"]),
                "prompt": str(ex_dict["prompt"]),
                "image_filename": str(ex_dict["image_filename"]),
                "image_relpath": str(ex_dict["image_relpath"]),
                "model": str(ex_dict["model"]),
                "quality": round(float(ex_dict["quality"]), 4),
                "authenticity": round(float(ex_dict["authenticity"]), 4),
                "correspondence": round(float(ex_dict["correspondence"]), 4),
            }
        )

    payload: ManifestPayload = {
        "metadata": {
            "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "layout": "3x3_condensed_booktabs",
            "selection_mode": selection_mode,
            "seed": seed,
            "num_examples": len(rows_payload),
            "dpi": dpi,
            "files": files,
        },
        "examples": rows_payload,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved manifest JSON to %s", output_json)
    return payload


def run_pipeline(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    file_stem: str = DEFAULT_FILE_STEM,
    random_prompts: bool = False,
    seed: int = 42,
    images: Sequence[str] | None = None,
    prompts: Sequence[str] | None = None,
    dpi: int = 600,
) -> tuple[Path, Path, Path, Path]:
    """Execute selection, 3x3 rendering, standalone LaTeX export, and manifest write.

    Args:
        dataset_dir: AIGCIQA2023 dataset folder.
        output_dir: Destination folder for PDF, PNG, ``.tex``, thumbnails, and JSON.
        file_stem: Base filename without extension for generated files.
        random_prompts: Whether to sample representative prompts randomly by seed.
        seed: Random seed for stochastic prompt/image selection.
        images: Optional explicit sequence of image filenames to display.
        prompts: Optional explicit sequence of prompt substrings to display.
        dpi: Raster PNG resolution in DPI.

    Returns:
        Tuple of ``(pdf_path, png_path, tex_path, manifest_path)``.
    """
    details_df, removed_prompts = load_removed_metadata(dataset_dir)

    if images or prompts:
        selection_mode = "explicit"
        used_seed: int | None = seed if prompts else None
        selected = select_explicit_examples(
            details_df,
            dataset_dir=dataset_dir,
            image_names=images,
            prompt_queries=prompts,
            seed=seed,
        )
    elif random_prompts:
        selection_mode = "random_stratified"
        used_seed = seed
        selected = select_random_examples(
            details_df,
            dataset_dir=dataset_dir,
            seed=seed,
        )
    else:
        selection_mode = "curated"
        used_seed = None
        selected = select_curated_examples(
            details_df,
            removed_prompts=removed_prompts,
            dataset_dir=dataset_dir,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{file_stem}.pdf"
    png_path = output_dir / f"{file_stem}.png"
    manifest_path = output_dir / f"{file_stem}_manifest.json"

    render_booktabs_figure(
        examples=selected,
        output_pdf=pdf_path,
        output_png=png_path,
        dpi=dpi,
    )
    tex_path, thumbnails_dir = export_standalone_latex(
        examples=selected,
        output_dir=output_dir,
        file_stem=file_stem,
    )
    write_manifest(
        examples=selected,
        output_json=manifest_path,
        selection_mode=selection_mode,
        seed=used_seed,
        dpi=dpi,
        files={
            "pdf": pdf_path.name,
            "png": png_path.name,
            "tex": tex_path.name,
            "thumbnails_dir": thumbnails_dir.name,
        },
    )
    return pdf_path, png_path, tex_path, manifest_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for excluded examples figure generation.

    Args:
        argv: Optional list of command-line argument tokens.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate the Appendix 3x3 booktabs figure of excluded AIGCIQA2023 "
            "dataset examples (PDF, 600 DPI PNG, standalone .tex, and JSON manifest)."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to AIGCIQA2023 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write exported figure, standalone .tex, and manifest.",
    )
    parser.add_argument(
        "--file-stem",
        type=str,
        default=DEFAULT_FILE_STEM,
        help="Base filename without extension for generated artifacts.",
    )
    parser.add_argument(
        "--random-prompts",
        action="store_true",
        help="Sample prompts randomly per rule bucket instead of curated defaults.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified or prompt-query image selection.",
    )
    parser.add_argument(
        "--images",
        type=str,
        default=None,
        help="Comma-separated list of excluded image filenames to render explicitly.",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Pipe-separated ('|') prompt substrings to select explicitly.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Output PNG resolution in DPI (default: 600).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI entrypoint to generate the Appendix excluded-examples figure.

    Args:
        argv: Optional list of CLI argument strings.

    Returns:
        Zero exit status code on completion.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    args = parse_args(argv)

    images_list = (
        [tok.strip() for tok in args.images.split(",") if tok.strip()]
        if args.images
        else None
    )
    prompts_list = (
        [tok.strip() for tok in args.prompts.split("|") if tok.strip()]
        if args.prompts
        else None
    )

    run_pipeline(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        file_stem=args.file_stem,
        random_prompts=args.random_prompts,
        seed=args.seed,
        images=images_list,
        prompts=prompts_list,
        dpi=args.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
