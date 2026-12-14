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


def test_resolve_conversion_variants_wraps_a_single_mapping():
    """A plain mapping (today's only form) must keep working unchanged,
    for every conversion type - not just profiles."""
    entry_cfg = {"run": True, "q_xy_range": [0, 3], "entry": "entry_horiz"}

    assert mlgid_prod._resolve_conversion_variants("horiz_profile_gid", entry_cfg) == [entry_cfg]
    assert mlgid_prod._resolve_conversion_variants("det2q_gid", entry_cfg) == [entry_cfg]


def test_resolve_conversion_variants_passes_through_a_list_for_profile_types():
    variants = [
        {"run": True, "entry": "entry_azim_inner", "radial_range": [0, 1]},
        {"run": False, "entry": "entry_azim_outer", "radial_range": [1, 3]},
    ]

    assert mlgid_prod._resolve_conversion_variants("azim_profile_gid", variants) is variants


def test_resolve_conversion_variants_rejects_a_list_for_2d_conversion_types():
    """det2q_gid/det2pol_gid/det2q/det2pol ranges also feed the shared
    coordinate matrix (get_pygidCoordMaps), which only supports one range
    per frame - a list there would silently only ever run the first entry
    if this weren't rejected."""
    variants = [{"run": True, "entry": "a"}, {"run": True, "entry": "b"}]

    with pytest.raises(ValueError, match="det2q_gid"):
        mlgid_prod._resolve_conversion_variants("det2q_gid", variants)


def test_run_processing_dispatches_each_profile_variant_and_skips_disabled_ones(monkeypatch):
    """Integration-level check of run_processing's own dispatch loop (not
    just the _resolve_conversion_variants helper in isolation): a profile
    type configured as a list of ranges must run once per `run: true`
    variant, in order, with that variant's own dict - and a type still
    configured as a single mapping must keep working alongside it."""
    monkeypatch.setattr(mlgid_prod, "read_motor_from_file", lambda *a, **k: None)
    monkeypatch.setattr(mlgid_prod, "set_metadata", lambda *a, **k: None)
    monkeypatch.setattr(mlgid_prod, "get_pygidExpParams", lambda *a, **k: "params")
    monkeypatch.setattr(mlgid_prod, "get_pygidCoordMaps", lambda *a, **k: "matrix")
    monkeypatch.setattr(mlgid_prod, "get_pygidConversion", lambda *a, **k: "conversion")
    monkeypatch.setattr(mlgid_prod, "set_plot_defaults", lambda *a, **k: None)
    monkeypatch.setattr(mlgid_prod, "_save_matrix", lambda *a, **k: None)

    calls = []
    monkeypatch.setattr(
        mlgid_prod, "run_single_conversion",
        lambda conversion, config, scan_params, frame_params, conversion_type, variant:
            calls.append((conversion_type, variant)),
    )

    config = {
        "ENV": {"base_dir": "/base", "config_dir": "cfg"},
        "MLGID": {
            "pygid": {
                "conversions": {
                    "azim_profile_gid": [
                        {"run": True, "entry": "entry_azim_inner", "radial_range": [0, 1]},
                        {"run": False, "entry": "entry_azim_outer", "radial_range": [1, 3]},
                    ],
                    "horiz_profile_gid": {"run": True, "entry": "entry_horiz", "q_xy_range": [0, 3]},
                },
            },
        },
    }
    frame_params = {"pickle_matrix_later": False, "cache_path": "x.pkl"}

    mlgid_prod.run_processing(config, {}, frame_params)

    assert calls == [
        ("azim_profile_gid", {"run": True, "entry": "entry_azim_inner", "radial_range": [0, 1]}),
        ("horiz_profile_gid", {"run": True, "entry": "entry_horiz", "q_xy_range": [0, 3]}),
    ]


def test_run_processing_rejects_a_list_for_det2q_gid(monkeypatch):
    monkeypatch.setattr(mlgid_prod, "read_motor_from_file", lambda *a, **k: None)
    monkeypatch.setattr(mlgid_prod, "set_metadata", lambda *a, **k: None)
    monkeypatch.setattr(mlgid_prod, "get_pygidExpParams", lambda *a, **k: "params")
    monkeypatch.setattr(mlgid_prod, "get_pygidCoordMaps", lambda *a, **k: "matrix")
    monkeypatch.setattr(mlgid_prod, "get_pygidConversion", lambda *a, **k: "conversion")
    monkeypatch.setattr(mlgid_prod, "set_plot_defaults", lambda *a, **k: None)

    config = {
        "ENV": {"base_dir": "/base", "config_dir": "cfg"},
        "MLGID": {
            "pygid": {
                "conversions": {
                    "det2q_gid": [{"run": True, "entry": "a"}, {"run": True, "entry": "b"}],
                },
            },
        },
    }
    frame_params = {"pickle_matrix_later": False, "cache_path": "x.pkl"}

    with pytest.raises(ValueError, match="det2q_gid"):
        mlgid_prod.run_processing(config, {}, frame_params)
