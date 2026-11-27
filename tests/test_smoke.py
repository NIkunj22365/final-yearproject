"""
StockVision AI — Phase A Smoke and Foundation Tests
Validates configuration integrity, directory structure, imports, and syntax.
"""

from __future__ import annotations

import py_compile
from pathlib import Path
import pytest
import config


def test_directory_structure_exists():
    """Verify that all core directories are established and accessible."""
    required_dirs = [
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.NEWS_DATA_DIR,
        config.METADATA_DIR,
        config.ARTIFACTS_DIR,
        config.MODELS_DIR,
        config.SCALERS_DIR,
        config.REPORTS_DIR,
        config.DOCS_DIR,
    ]
    for directory in required_dirs:
        assert directory.exists(), f"Expected directory does not exist: {directory}"
        assert directory.is_dir(), f"Path is not a directory: {directory}"


def test_configured_equities():
    """Verify the initial stock universe is correctly configured."""
    expected_tickers = {
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "TATAMOTORS.NS",
    }
    assert set(config.DEFAULT_EQUITIES.keys()) == expected_tickers
    for sym, info in config.DEFAULT_EQUITIES.items():
        assert info.symbol == sym
        assert len(info.name) > 0
        assert len(info.sector) > 0


def test_configured_benchmarks():
    """Verify configured benchmark symbols."""
    expected_benchmarks = {"^NSEI", "^BSESN", "^INDIAVIX"}
    assert set(config.DEFAULT_BENCHMARKS.keys()) == expected_benchmarks
    for sym, info in config.DEFAULT_BENCHMARKS.items():
        assert info.symbol == sym
        assert len(info.name) > 0


def test_forecast_horizons():
    """Ensure forecast horizons are 1, 5, and 20 trading days."""
    assert config.FORECAST_HORIZONS == [1, 5, 20]
    for h in config.FORECAST_HORIZONS:
        assert isinstance(h, int) and h > 0


def test_split_ratios():
    """Ensure chronological split ratios sum to 1.0."""
    ratios = config.DEFAULT_SPLIT_RATIOS
    assert "train" in ratios and "validation" in ratios and "test" in ratios
    total = ratios["train"] + ratios["validation"] + ratios["test"]
    assert pytest.approx(total, rel=1e-5) == 1.0


def test_project_disclaimer():
    """Ensure academic educational disclaimer is populated."""
    assert len(config.PROJECT_DISCLAIMER) > 20
    assert "academic" in config.PROJECT_DISCLAIMER.lower()


def test_gitignore_protects_secrets():
    """Verify that .gitignore properly excludes .env and artifact files."""
    gitignore_path = config.PROJECT_ROOT / ".gitignore"
    assert gitignore_path.exists(), ".gitignore file must exist"
    content = gitignore_path.read_text(encoding="utf-8")
    assert ".env" in content
    assert "artifacts/models/*" in content


def test_env_example_exists():
    """Verify that .env.example exists and contains template keys."""
    env_example_path = config.PROJECT_ROOT / ".env.example"
    assert env_example_path.exists(), ".env.example file must exist"
    content = env_example_path.read_text(encoding="utf-8")
    assert "APP_ENV=" in content


def test_app_and_pages_syntax():
    """Compile app.py and all pages to verify syntax validity."""
    app_py = config.PROJECT_ROOT / "app.py"
    assert app_py.exists()
    py_compile.compile(str(app_py), doraise=True)

    pages_dir = config.PROJECT_ROOT / "pages"
    assert pages_dir.exists()
    page_files = list(pages_dir.glob("*.py"))
    assert len(page_files) == 10, f"Expected 10 page files, found {len(page_files)}"
    for page in page_files:
        py_compile.compile(str(page), doraise=True)
