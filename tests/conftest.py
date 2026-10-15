"""Shared fixtures for the mlgidfly test suite.

Tests here exercise mlgidfly's own orchestration code (config/path
handling, the submission payload, the live peak-tracking data structures)
without needing a real detector image, a running EWOKS worker, or a GPU -
see tests/data/config_mlgid_test.yaml's docstring-comment for why every
heavy pipeline step in the fixture config is switched off.
"""
import json
from pathlib import Path

import pytest
import yaml

DATA_DIR = Path(__file__).parent / "data"


def _load_with_base_dir(path, base_dir):
    text = path.read_text().replace("{BASE_DIR}", str(base_dir))
    return text


@pytest.fixture
def base_dir(tmp_path):
    """A real ENV.base_dir with raw_dir/processed_dir already created, as
    setup_env() requires."""
    (tmp_path / "RAW_DATA").mkdir()
    (tmp_path / "PROCESSED_DATA").mkdir()
    return tmp_path


@pytest.fixture
def test_config(base_dir):
    """The fixture config_mlgid.yaml, with {BASE_DIR} resolved to a real
    temporary directory for this test."""
    text = _load_with_base_dir(DATA_DIR / "config_mlgid_test.yaml", base_dir)
    return yaml.safe_load(text)


@pytest.fixture
def scan_info(base_dir):
    """The fixture scan_info.json, with {BASE_DIR} resolved the same way as
    test_config - so both fixtures agree on where the raw file "lives"."""
    text = _load_with_base_dir(DATA_DIR / "scan_info.json", base_dir)
    return json.loads(text)
