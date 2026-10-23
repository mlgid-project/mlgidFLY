"""Tests for the live, per-frame peak tracking in mlgidBASE_untils.py.

Uses lightweight stand-ins for mlgidbase's ImageContainer/ContainerMatched
objects instead of a real detector image - _track_peaks only reads a fixed
set of attributes off them (see the assignments below), so it doesn't need
a real pygid/mlgidDETECT/pygidFIT run to exercise its own logic. The one
real file touchpoint finalize_peak_tracking has (reopening the NeXus file
to read its frame count, and the actual HDF5 write in save_tracked_peaks)
is monkeypatched out for the same reason - no NeXus file needed here.

mlgidbase/mlgiddetect only need to be importable (this module is imported
at collection time) - tests/stubs/ provides lightweight stand-ins for both
so the real packages, and their PyTorch/CUDA/onnxruntime-gpu/pymatgen
dependency chains, are never installed to run this suite. The one piece of
real algorithm this suite depends on, `_iou_edges_blocked` and
`build_tracked_peaks_dtype`, is vendored verbatim into the stub from
mlgidbase's own source (see tests/stubs/mlgidbase/peak_operations.py).
"""
import numpy as np
import pytest

from mlgidfly import mlgidBASE_untils as mbu


class FakeImageContainerFit:
    def __init__(self, angle, radius, angle_width=2.0, radius_width=0.02, amplitude=1.0, is_ring=False):
        n = len(angle)
        self.angle = np.asarray(angle, dtype=np.float64)
        self.radius = np.asarray(radius, dtype=np.float64)
        self.angle_width = np.full(n, angle_width)
        self.radius_width = np.full(n, radius_width)
        self.amplitude = np.full(n, amplitude)
        self.is_ring = np.full(n, is_ring, dtype=bool)
        q_z = self.radius * np.sin(np.deg2rad(self.angle))
        q_xy = self.radius * np.cos(np.deg2rad(self.angle))
        self.qzqxyboxes = np.vstack([q_z, q_xy])


class FakeAnalysis:
    """Enough of a mlgidBASE instance for _track_peaks to run: one fit
    result for "this frame", no match results unless set explicitly."""

    def __init__(self, img_container_fit, container_match=None):
        self.img_container_fit_list = [img_container_fit]
        self.container_match_list = [container_match] if container_match is not None else [None]


def run_frame(scan_params, angle, radius, frame_idx, peak_tracking_config, **kwargs):
    analysis = FakeAnalysis(FakeImageContainerFit(angle, radius, **kwargs))
    frame_params = {"frame_idx": frame_idx}
    mbu._track_peaks(analysis, peak_tracking_config, scan_params, frame_params)


def test_track_peaks_links_the_same_feature_across_frames():
    scan_params = {}
    config = {"threshold": 0.5, "window_size": 5}

    for frame in range(5):
        run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=frame, peak_tracking_config=config)

    state = scan_params["peak_tracking"]
    roots = {mbu._dsu_find(state["parent"], i) for i in range(state["n"])}
    assert len(roots) == 1, "all 5 frames' peaks should have merged into one track"


def test_track_peaks_keeps_distinct_features_separate():
    scan_params = {}
    config = {"threshold": 0.5, "window_size": 5}

    for frame in range(5):
        run_frame(scan_params, angle=[10.0, 80.0], radius=[1.0, 3.0], frame_idx=frame, peak_tracking_config=config)

    state = scan_params["peak_tracking"]
    roots = [mbu._dsu_find(state["parent"], i) for i in range(state["n"])]
    track_a = set(roots[0::2])
    track_b = set(roots[1::2])
    assert len(track_a) == 1 and len(track_b) == 1
    assert track_a != track_b


def test_track_peaks_reconnects_within_window_after_a_gap():
    scan_params = {}
    config = {"threshold": 0.5, "window_size": 3}

    run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=0, peak_tracking_config=config)
    # frames 1-2: this feature wasn't detected (e.g. missed by mlgidDETECT)
    run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=3, peak_tracking_config=config)

    state = scan_params["peak_tracking"]
    assert mbu._dsu_find(state["parent"], 0) == mbu._dsu_find(state["parent"], 1)


def test_track_peaks_does_not_reconnect_beyond_window():
    scan_params = {}
    config = {"threshold": 0.5, "window_size": 3}

    run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=0, peak_tracking_config=config)
    run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=5, peak_tracking_config=config)

    state = scan_params["peak_tracking"]
    assert mbu._dsu_find(state["parent"], 0) != mbu._dsu_find(state["parent"], 1)


def test_track_peaks_records_match_info():
    scan_params = {}
    config = {"threshold": 0.5, "window_size": 5}

    match_dtype = np.dtype([
        ("CIF", "S64"), ("h", "i4"), ("k", "i4"), ("l", "i4"),
        ("probability", "f4"), ("peak_list", object),
    ])
    row = np.array([(b"test.cif", 1, 0, 0, 0.9, np.array([0], dtype=np.int32))], dtype=match_dtype)

    class FakeContainerMatched:
        results_arrays = [row]

    analysis = FakeAnalysis(FakeImageContainerFit(angle=[10.0], radius=[1.0]), FakeContainerMatched())
    mbu._track_peaks(analysis, config, scan_params, {"frame_idx": 0})

    state = scan_params["peak_tracking"]
    [(cif, h, k, l, prob)] = state["matches"][0]
    assert (cif, h, k, l) == ("test.cif", 1, 0, 0)
    assert prob == pytest.approx(0.9)


def test_finalize_peak_tracking_builds_and_saves_table(monkeypatch):
    scan_params = {"output_filename": "/fake/does_not_exist.h5"}
    config = {
        "MLGID": {
            "peak_tracking": {"run": True, "threshold": 0.5, "window_size": 5, "length": 1},
            "pygid": {"entry": "entry"},
        }
    }

    for frame in range(3):
        run_frame(scan_params, angle=[10.0], radius=[1.0], frame_idx=frame,
                  peak_tracking_config=config["MLGID"]["peak_tracking"])

    class FakeOpenedFile:
        entry_dict = {"entry": {"shape": [3]}}

    monkeypatch.setattr(mbu, "mlgidBASE", lambda filename: FakeOpenedFile())

    saved = {}

    def fake_save_tracked_peaks(filename, entry, tracked_peaks, metadata=None):
        saved["filename"] = filename
        saved["entry"] = entry
        saved["tracked_peaks"] = tracked_peaks
        saved["metadata"] = metadata

    monkeypatch.setattr(mbu, "save_tracked_peaks", fake_save_tracked_peaks)

    mbu.finalize_peak_tracking(config, scan_params)

    assert saved["filename"] == "/fake/does_not_exist.h5"
    assert saved["entry"] == "entry"
    table = saved["tracked_peaks"]
    assert len(table) == 1  # one surviving track
    assert table["CIF"][0] == b"unmatched"
    assert list(table["frame_list"][0]) == [0, 1, 2]
    assert list(table["peak_list"][0]) == [0, 0, 0]  # local_id 0 every frame


def test_finalize_peak_tracking_is_noop_when_disabled(monkeypatch):
    scan_params = {}
    config = {"MLGID": {"peak_tracking": {"run": False}}}

    called = []
    monkeypatch.setattr(mbu, "mlgidBASE", lambda filename: called.append("opened"))

    mbu.finalize_peak_tracking(config, scan_params)

    assert called == []
    assert "peak_tracking" not in scan_params
