"""Tests for mlgidBASE_untils.resolve_detect_h5_group and its two call
sites (_save_result, finalize_peak_tracking).

When MLGID.mlgidDETECT.run is true, run_processing (mlgid_prod.py) skips
conversions.det2q_gid and lets the detection pipeline save the q-space
image and peak-tracking table instead - resolve_detect_h5_group is what
both of those saves now use to pick the HDF5 group name, so a config that
sets conversions.det2q_gid.entry (the group name you'd otherwise expect
this image to land in) is actually honored instead of silently ignored.
"""
from mlgidfly import mlgidBASE_untils as mbu


def test_resolve_detect_h5_group_prefers_det2q_gid_entry():
    """The normal case: conversions.det2q_gid.entry names this image, and
    must win even when MLGID.pygid.entry is also set to something else."""
    config_mlgid = {
        "pygid": {
            "entry": "entry",
            "conversions": {"det2q_gid": {"run": True, "entry": "transformed_image"}},
        },
    }

    assert mbu.resolve_detect_h5_group(config_mlgid) == "transformed_image"


def test_resolve_detect_h5_group_falls_back_to_pygid_entry():
    """The ESRF ID10 Dec 2026 beamtime workaround: only MLGID.pygid.entry is
    set (no conversions.det2q_gid.entry at all) - must keep working."""
    config_mlgid = {"pygid": {"entry": "transformed_image"}}

    assert mbu.resolve_detect_h5_group(config_mlgid) == "transformed_image"


def test_resolve_detect_h5_group_falls_back_to_pygid_entry_when_det2q_gid_entry_unset():
    """conversions.det2q_gid present but without its own entry (e.g. left as
    the template's `entry: null`) - falls through to MLGID.pygid.entry, not
    straight to the "entry" default."""
    config_mlgid = {
        "pygid": {
            "entry": "transformed_image",
            "conversions": {"det2q_gid": {"run": True, "entry": None}},
        },
    }

    assert mbu.resolve_detect_h5_group(config_mlgid) == "transformed_image"


def test_resolve_detect_h5_group_defaults_to_entry_when_neither_is_set():
    """Neither key set at all - the original unconfigured default."""
    assert mbu.resolve_detect_h5_group({"pygid": {}}) == "entry"
    assert mbu.resolve_detect_h5_group({}) == "entry"


def test_save_result_uses_det2q_gid_entry(monkeypatch):
    calls = []

    class FakeAnalysis:
        def save_result(self, **kwargs):
            calls.append(kwargs)

    config_mlgid = {
        "pygid": {"conversions": {"det2q_gid": {"run": True, "entry": "transformed_image"}}},
        "mlgidDETECT": {"save_polar": False},
    }
    scan_params = {"output_filename": "/fake/scan_result.h5"}
    frame_params = {
        "overwrite_file": True, "smpl_metadata": None, "exp_metadata": None,
    }

    mbu._save_result(FakeAnalysis(), config_mlgid, scan_params, frame_params)

    assert calls[0]["h5_group"] == "transformed_image"


def test_finalize_peak_tracking_uses_det2q_gid_entry_without_pygid_entry_set(monkeypatch):
    """Regression test for the actual bug: a config that only sets
    conversions.det2q_gid.entry (no MLGID.pygid.entry workaround) must save
    the tracked-peaks table under that group, not silently under "entry"."""
    from tests.test_peak_tracking import run_frame

    scan_params = {"output_filename": "/fake/does_not_exist.h5"}
    peak_tracking_config = {"run": True, "threshold": 0.5, "window_size": 5, "length": 1}
    config = {
        "MLGID": {
            "peak_tracking": peak_tracking_config,
            "pygid": {"conversions": {"det2q_gid": {"run": True, "entry": "transformed_image"}}},
        }
    }

    for frame in range(3):
        run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=frame,
                  peak_tracking_config=peak_tracking_config)

    class FakeOpenedFile:
        entry_dict = {"transformed_image": {"shape": [3]}}

    monkeypatch.setattr(mbu, "mlgidBASE", lambda filename: FakeOpenedFile())

    saved = {}

    def fake_save_tracked_peaks(filename, entry, tracked_peaks, metadata=None):
        saved["entry"] = entry

    monkeypatch.setattr(mbu, "save_tracked_peaks", fake_save_tracked_peaks)

    mbu.finalize_peak_tracking(config, scan_params)

    assert saved["entry"] == "transformed_image"
