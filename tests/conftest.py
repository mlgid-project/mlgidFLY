"""Shared fixtures for the mlgidfly test suite.

Tests here exercise mlgidfly's own orchestration code (config/path
handling, the submission payload, the live peak-tracking data structures)
without needing a real detector image, a running EWOKS worker, or a GPU -
see tests/data/config_mlgid_test.yaml's docstring-comment for why every
heavy pipeline step in the fixture config is switched off.
"""
import json
import sys
from pathlib import Path

import pytest
import yaml

# Lightweight stand-ins for mlgidbase/mlgiddetect, ahead of site-packages on
# sys.path, so importing mlgidfly's own modules doesn't require installing
# those packages' real dependency chains (PyTorch, CUDA, onnxruntime-gpu,
# pymatgen) - see tests/stubs/mlgidbase/__init__.py.
_STUBS_DIR = str(Path(__file__).parent / "stubs")
if _STUBS_DIR not in sys.path:
    sys.path.insert(0, _STUBS_DIR)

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
