"""Tests for pygid_utils.run_single_conversion.

run_single_conversion now receives its per-call config directly (the caller
in mlgid_prod.py resolves which variant to use, for profile types that may
be configured as a list of ranges) - these tests exercise the forwarding
itself: which kwargs reach the pygid conversion method, and that two
variants of the same profile type (the scenario multi-range support is
for) don't collide on h5 group or PNG filename.
"""
from mlgidfly.pygid_utils import run_single_conversion


class _RecordingConversion:
    """Stands in for pygid.Conversion: records the kwargs each conversion
    method (det2q_gid, azim_profile_gid, ...) was called with."""

    def __init__(self):
        self.calls = {}

    def __getattr__(self, name):
        def record(**kwargs):
            self.calls.setdefault(name, []).append(kwargs)
        return record


def _frame_params():
    return {
        "overwrite_file": True,
        "save_fig": False,
        "path_to_save_fig": "/out/plots/scan_0000.png",
        "smpl_metadata": None,
        "exp_metadata": None,
    }


def test_run_single_conversion_forwards_profile_params_without_clims():
    conversion = _RecordingConversion()
    config = {"MLGID": {"visualization": {"clims": [0, 100]}}}
    scan_params = {"output_filename": "/out/scan_result.h5"}
    variant = {
        "run": True, "entry": "entry_azim_inner",
        "radial_range": [0, 1], "angular_range": [0, 90], "dq": 0.01, "dang": 1,
    }

    run_single_conversion(conversion, config, scan_params, _frame_params(), "azim_profile_gid", variant)

    [kwargs] = conversion.calls["azim_profile_gid"]
    assert kwargs["radial_range"] == [0, 1]
    assert kwargs["angular_range"] == [0, 90]
    assert kwargs["dq"] == 0.01
    assert kwargs["dang"] == 1
    assert kwargs["h5_group"] == "entry_azim_inner"
    assert "clims" not in kwargs  # profile functions don't accept clims
    assert "run" not in kwargs and "entry" not in kwargs


def test_run_single_conversion_sets_clims_for_2d_conversion():
    conversion = _RecordingConversion()
    config = {"MLGID": {"visualization": {"clims": [0, 100]}}}
    scan_params = {"output_filename": "/out/scan_result.h5"}
    variant = {"run": True, "entry": "entry_q", "q_xy_range": [0, 3], "q_z_range": [0, 3], "dq": 0.002}

    run_single_conversion(conversion, config, scan_params, _frame_params(), "det2q_gid", variant)

    [kwargs] = conversion.calls["det2q_gid"]
    assert kwargs["clims"] == [0, 100]


def test_run_single_conversion_skips_none_valued_params():
    conversion = _RecordingConversion()
    config = {"MLGID": {}}
    scan_params = {"output_filename": "/out/scan_result.h5"}
    variant = {
        "run": True, "entry": "entry_azim",
        "radial_range": None, "angular_range": None, "dq": None, "dang": None,
    }

    run_single_conversion(conversion, config, scan_params, _frame_params(), "azim_profile_gid", variant)

    [kwargs] = conversion.calls["azim_profile_gid"]
    for key in ("radial_range", "angular_range", "dq", "dang"):
        assert key not in kwargs


def test_run_single_conversion_two_variants_use_distinct_h5_group_and_png():
    """The scenario multi-range support is for: the same profile type run
    twice with different ranges must not collide on h5 group or PNG name."""
    conversion = _RecordingConversion()
    config = {"MLGID": {}}
    scan_params = {"output_filename": "/out/scan_result.h5"}
    frame_params = _frame_params()

    variant_inner = {"run": True, "entry": "entry_azim_inner", "radial_range": [0, 1]}
    variant_outer = {"run": True, "entry": "entry_azim_outer", "radial_range": [1, 3]}

    run_single_conversion(conversion, config, scan_params, frame_params, "azim_profile_gid", variant_inner)
    run_single_conversion(conversion, config, scan_params, frame_params, "azim_profile_gid", variant_outer)

    inner_kwargs, outer_kwargs = conversion.calls["azim_profile_gid"]
    assert inner_kwargs["h5_group"] == "entry_azim_inner"
    assert outer_kwargs["h5_group"] == "entry_azim_outer"
    assert inner_kwargs["path_to_save_fig"].endswith("_entry_azim_inner.png")
    assert outer_kwargs["path_to_save_fig"].endswith("_entry_azim_outer.png")
