"""Tests for within-architecture explanation consistency profile figure generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.python.generate_within_arch_profile_figure import (
    ARCH_DISPLAY_NAMES,
    ARCHITECTURES_BY_PERFORMANCE,
    DEFAULT_TEST_IMAGE_COUNT,
    IOU_KEYS,
    METHODS,
    WITHIN_ARCH_DATA,
    _extract_means_and_sems,
    main,
    parse_args,
    render_within_arch_profile_figure,
)


def test_within_arch_data_completeness() -> None:
    """Verify all 7 architectures and 3 methods have complete summary tuples."""
    assert len(ARCHITECTURES_BY_PERFORMANCE) == 7
    for arch in ARCHITECTURES_BY_PERFORMANCE:
        assert arch in WITHIN_ARCH_DATA
        assert arch in ARCH_DISPLAY_NAMES
        for method in METHODS:
            assert method in WITHIN_ARCH_DATA[arch]
            for key in ("corr", *IOU_KEYS):
                mean, sd = WITHIN_ARCH_DATA[arch][method][key]
                assert 0.0 <= mean <= 1.0
                assert sd >= 0.0


def test_extract_means_and_sems() -> None:
    """Verify (mean, sd) extraction and SEM division by sqrt(N)."""
    sem_divisor = float(np.sqrt(DEFAULT_TEST_IMAGE_COUNT))
    means, sems = _extract_means_and_sems(
        [(0.92, 0.07), (0.52, 0.15)],
        sem_divisor=sem_divisor,
    )
    np.testing.assert_allclose(means, [0.92, 0.52])
    np.testing.assert_allclose(sems, [0.07 / sem_divisor, 0.15 / sem_divisor])


def test_render_within_arch_profile_figure(tmp_path: Path) -> None:
    """Test rendering the 2-panel profile figure to PDF and PNG."""
    pdf_path, png_path = render_within_arch_profile_figure(
        output_dir=tmp_path,
        file_stem="test_profiles",
        dpi=150,
    )
    assert pdf_path == tmp_path / "test_profiles.pdf"
    assert png_path == tmp_path / "test_profiles.png"
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert png_path.exists() and png_path.stat().st_size > 0


def test_cli_parse_args_and_main(tmp_path: Path) -> None:
    """Test CLI argument parsing and main entrypoint execution."""
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--file-stem",
            "cli_profiles",
            "--n-samples",
            "273",
            "--dpi",
            "150",
        ]
    )
    assert args.output_dir == tmp_path
    assert args.file_stem == "cli_profiles"
    assert args.n_samples == 273
    assert args.dpi == 150

    main(["--output-dir", str(tmp_path), "--file-stem", "cli_profiles", "--dpi", "150"])
    assert (tmp_path / "cli_profiles.pdf").exists()
    assert (tmp_path / "cli_profiles.png").exists()
