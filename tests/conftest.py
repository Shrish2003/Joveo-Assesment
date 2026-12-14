"""Shared pytest fixtures and offline helpers for Talent Market Scout tests."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return path to saved offline API response fixtures."""
    return FIXTURES_DIR
