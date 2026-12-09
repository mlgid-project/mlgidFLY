"""Tests for mlgid_prod.read_angle_of_incidence_from_file/read_metadata_from_file.

mlgid_prod.py imports pygid at module level (and transitively, via
pygid_utils/user_extensions.lisa) - tests/stubs/pygid/ stands in for it so
this doesn't need the real package installed; neither function under test
here actually calls into pygid's API.
"""
import pytest

from mlgidfly import mlgid_prod


def test_read_angle_of_incidence_from_file_raises_on_none(monkeypatch):
    """A reader returning None must not silently become angle_of_incidence=0 -
    that would corrupt every q-value this frame computes."""
    monkeypatch.setattr(mlgid_prod, "resolve_data_reader_function", lambda *a, **k: lambda *a, **k: None)

    config_pygid = {"angle_of_incidence_motor": "om"}
    scan_params = {"input_filename": "f.h5", "scan_nb": 1}
    frame_params = {"frame_idx": 0}

    with pytest.raises(ValueError):
        mlgid_prod.read_angle_of_incidence_from_file(config_pygid, scan_params, frame_params)


def test_read_angle_of_incidence_from_file_uses_configured_reader(monkeypatch):
    calls = []

    def fake_reader(filename, scan_nb, motor_path, frame_idx):
        calls.append((filename, scan_nb, motor_path, frame_idx))
        return 0.3

    monkeypatch.setattr(mlgid_prod, "resolve_data_reader_function", lambda *a, **k: fake_reader)

    config_pygid = {"angle_of_incidence_motor": "om"}
    scan_params = {"input_filename": "f.h5", "scan_nb": 7}
    frame_params = {"frame_idx": 3}

    mlgid_prod.read_angle_of_incidence_from_file(config_pygid, scan_params, frame_params)

    assert frame_params["angle_of_incidence"] == 0.3
    assert calls == [("f.h5", 7, "om", 3)]


def test_read_metadata_from_file_sets_filename_even_without_motors_from_file():
    """read_metadata_from_file used to set metadata['filename'] only after
    reading motors_from_file, and returned early when that was unset - so
    filename stayed unset (pygid then rejects filename=None)."""
    exp_metadata_config = {"metadata": {"source_type": "synchrotron"}, "motors_from_file": None}
    scan_params = {"input_filename": "/data/f.h5", "scan_nb": 1}
    frame_params = {"frame_idx": 0}

    mlgid_prod.read_metadata_from_file(exp_metadata_config, scan_params, frame_params)

    assert exp_metadata_config["metadata"]["filename"] == "/data/f.h5"


def test_read_metadata_from_file_noop_when_exp_metadata_config_is_none():
    # Must not raise just because exp_metadata isn't configured at all.
    mlgid_prod.read_metadata_from_file(None, {"input_filename": "f.h5"}, {"frame_idx": 0})


def test_read_metadata_from_file_updates_metadata_from_reader(monkeypatch):
    monkeypatch.setattr(
        mlgid_prod, "resolve_data_reader_function",
        lambda *a, **k: lambda *a, **k: {"start_time": "t0", "end_time": "t1", "mon": 42},
    )

    exp_metadata_config = {
        "metadata": {"source_type": "synchrotron"},
        "motors_from_file": {"start_time": "/start_time", "end_time": "/end_time", "mon": "/measurement/mon"},
    }
    scan_params = {"input_filename": "/data/f.h5", "scan_nb": 1}
    frame_params = {"frame_idx": 0}

    mlgid_prod.read_metadata_from_file(exp_metadata_config, scan_params, frame_params)

    assert exp_metadata_config["metadata"]["filename"] == "/data/f.h5"
    assert exp_metadata_config["metadata"]["mon"] == 42
    assert exp_metadata_config["extend_fields"] == ["mon"]
