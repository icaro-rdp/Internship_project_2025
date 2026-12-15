"""Unit tests for the Appendix 3x3 excluded-examples figure generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.python.generate_excluded_examples_figure import (
    DEFAULT_SELECTION_SPEC,
    ExcludedExamplesFigureError,
    classify_exclusion_rule,
    load_removed_metadata,
    main,
    parse_args,
    run_pipeline,
    select_curated_examples,
    select_random_examples,
)


def _create_synthetic_dataset(tmp_path: Path) -> Path:
    """Create minimal synthetic AIGCIQA2023 exclusion CSVs and PNG images."""
    dataset_dir = tmp_path / "Dataset" / "AIGCIQA2023"
    allimg_dir = dataset_dir / "Image" / "allimg"
    allimg_dir.mkdir(parents=True)

    rows = [
        (
            "Imagination",
            "Produce & Plants",
            "an orange wearing a cowboy hat",
            "578.png",
            "DallE",
        ),
        (
            "Style & Format",
            "People",
            "a portrait of a man wearing sunglasses and a business suit, painting in pop art style",
            "1804.png",
            "Stable diff",
        ),
        (
            "Writing & Symbols",
            "Indoor Scenes",
            "a yellow wall with 'Hello, world.' written on it",
            "668.png",
            "DallE",
        ),
        (
            "Complex",
            "Illustrations",
            "A set of 2x2 emoji icons with happy, angry, surprised and sobbing faces.",
            "507.png",
            "DallE",
        ),
        (
            "Fine-grained Detail",
            "Illustrations",
            "a kids' book cover with an illustration of white dog driving a red pickup truck",
            "2146.png",
            "undiffuser",
        ),
        (
            "Perspective",
            "Illustrations",
            "A robot with a black visor and the number 42 on its chest. comic book illustration.",
            "744.png",
            "DallE",
        ),
        (
            "Fine-grained Detail",
            "Animals",
            "a dolphin in an astronaut suit on saturn",
            "520.png",
            "DallE",
        ),
        (
            "Complex",
            "Artifacts",
            "a propaganda poster depicting a cat dressed as french emperor napoleon holding a piece of cheese",
            "493.png",
            "DallE",
        ),
        (
            "Fine-grained Detail",
            "World Knowledge",
            "a teddy bear on a skateboard in times square",
            "156.png",
            "controlNet",
        ),
    ]

    details_records = []
    manifest_records = []
    for idx, (challenge, category, prompt, fname, model) in enumerate(rows):
        arr = np.full((32, 32, 3), fill_value=(idx * 25 + 20) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(allimg_dir / fname)
        details_records.append(
            {
                "Quality": 60.0 + idx,
                "Authenticity": 45.0 + idx,
                "Correspondence": 65.0 + idx,
                "image_path": f"./Dataset/AIGCIQA2023/Image/allimg/{fname}",
                "model": model,
                "Challenge": challenge,
                "Category": category,
                "Prompt": prompt,
            }
        )
        manifest_records.append(
            {
                "Challenge": challenge,
                "Category": category,
                "Prompt": prompt,
                "Status": "Removed",
                "Exclusion_Reason": f"Reason_{idx}",
            }
        )

    pd.DataFrame(details_records).to_csv(
        dataset_dir / "removed_images_details.csv", index=False
    )
    pd.DataFrame(manifest_records).to_csv(
        dataset_dir / "prompt_exclusion_manifest.csv", index=False
    )
    return dataset_dir


def test_classify_exclusion_rule() -> None:
    """Verify Challenge/Category taxonomy maps accurately to Rules 1, 2, and 3."""
    assert classify_exclusion_rule("Imagination", "Animals") == "rule1"
    assert classify_exclusion_rule("Style & Format", "Illustrations") == "rule1"
    assert classify_exclusion_rule("Writing & Symbols", "People") == "rule1"
    assert classify_exclusion_rule("Fine-grained Detail", "Illustrations") == "rule2"
    assert classify_exclusion_rule("Complex", "Artifacts") == "rule3"


def test_curated_and_random_selection(tmp_path: Path) -> None:
    """Verify curated 9-row defaults and deterministic seeded random selection."""
    dataset_dir = _create_synthetic_dataset(tmp_path)
    details_df, removed_prompts = load_removed_metadata(dataset_dir)

    curated = select_curated_examples(details_df, removed_prompts, dataset_dir)
    assert len(curated) == len(DEFAULT_SELECTION_SPEC) == 9
    assert [ex.rule_id for ex in curated] == [
        "rule1",
        "rule1",
        "rule1",
        "rule2",
        "rule2",
        "rule2",
        "rule3",
        "rule3",
        "rule3",
    ]
    assert [ex.image_filename for ex in curated] == [
        "578.png",
        "1804.png",
        "668.png",
        "507.png",
        "2146.png",
        "744.png",
        "520.png",
        "493.png",
        "156.png",
    ]

    rand_a = select_random_examples(details_df, dataset_dir, seed=123)
    rand_b = select_random_examples(details_df, dataset_dir, seed=123)
    assert rand_a == rand_b
    assert [ex.rule_id for ex in rand_a] == [
        "rule1",
        "rule1",
        "rule1",
        "rule2",
        "rule2",
        "rule2",
        "rule3",
        "rule3",
        "rule3",
    ]


def test_run_pipeline_exports_all_artifacts(tmp_path: Path) -> None:
    """Verify PDF, PNG, standalone .tex, thumbnails, and JSON manifest outputs."""
    dataset_dir = _create_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "outputs"

    pdf_path, png_path, tex_path, manifest_path = run_pipeline(
        dataset_dir=dataset_dir,
        output_dir=out_dir,
        file_stem="excluded_test",
        dpi=150,
    )

    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert tex_path.is_file()
    assert manifest_path.is_file()

    tex_source = tex_path.read_text(encoding="utf-8")
    assert r"\documentclass[border=6pt]{standalone}" in tex_source
    assert r"Rule 1: Challenge-Level" in tex_source
    assert r"Rule 2: Category-Level" in tex_source
    assert r"Rule 3: Entity \& Scene" in tex_source
    assert r"Produce \& Plants" in tex_source
    assert r"2146.png" in tex_source

    thumbnails_dir = out_dir / "thumbnails"
    assert len(list(thumbnails_dir.glob("*.png"))) == 9

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["layout"] == "3x3_condensed_booktabs"
    assert payload["metadata"]["selection_mode"] == "curated"
    assert payload["metadata"]["num_examples"] == 9
    assert payload["metadata"]["dpi"] == 150
    assert len(payload["examples"]) == 9


def test_explicit_image_override_and_missing_error(tmp_path: Path) -> None:
    """Verify explicit image filtering and error on unknown filenames."""
    dataset_dir = _create_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "explicit_out"

    _, _, _, manifest_path = run_pipeline(
        dataset_dir=dataset_dir,
        output_dir=out_dir,
        images=["156.png", "578"],
        dpi=120,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["selection_mode"] == "explicit"
    assert [ex["image_filename"] for ex in payload["examples"]] == [
        "578.png",
        "156.png",
    ]

    with pytest.raises(ExcludedExamplesFigureError, match="not found"):
        run_pipeline(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            images=["nonexistent_image.png"],
        )


def test_cli_parse_args_and_main(tmp_path: Path) -> None:
    """Verify CLI parser defaults and end-to-end main execution."""
    dataset_dir = _create_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "cli_out"

    args = parse_args(
        [
            "--dataset-dir",
            str(dataset_dir),
            "--output-dir",
            str(out_dir),
            "--file-stem",
            "cli_fig",
            "--random-prompts",
            "--seed",
            "7",
            "--dpi",
            "150",
        ]
    )
    assert args.random_prompts is True
    assert args.seed == 7
    assert args.dpi == 150

    exit_code = main(
        [
            "--dataset-dir",
            str(dataset_dir),
            "--output-dir",
            str(out_dir),
            "--file-stem",
            "cli_fig",
            "--dpi",
            "150",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "cli_fig.pdf").is_file()
    assert (out_dir / "cli_fig.png").is_file()
    assert (out_dir / "cli_fig.tex").is_file()
    assert (out_dir / "cli_fig_manifest.json").is_file()
