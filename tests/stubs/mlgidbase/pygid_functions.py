"""Placeholder for mlgidbase.pygid_functions.

Only the names mlgidfly.mlgidBASE_untils imports from here need to exist;
save_tracked_peaks is monkeypatched in every test that reaches
finalize_peak_tracking (see tests/test_peak_tracking.py). calc_dq_dang is
vendored verbatim from mlgidbase's own source (pure numpy, no heavy deps)
since mlgidfly's detection-grid fallback in mlgidBASE_untils._det2pol_gid_pygid
calls the real thing - see tests/test_detection_polar_grid.py.
"""
import numpy as np


def det2pol_gid_pygid(conversion):
    raise NotImplementedError("stub mlgidbase.pygid_functions.det2pol_gid_pygid - monkeypatch it in tests")


def calc_dq_dang(conversion):
    radial_range = conversion.matrix[0].radial_range
    q = np.linspace(0, radial_range[-1], 1025)
    ang = np.linspace(0, 90, 513)
    return q[1] - q[0], ang[1] - ang[0]


def det2q_gid_pygid(conversion, dq):
    raise NotImplementedError("stub mlgidbase.pygid_functions.det2q_gid_pygid - monkeypatch it in tests")


def save_tracked_peaks(filename, entry, tracked_peaks, metadata=None):
    raise NotImplementedError("stub mlgidbase.pygid_functions.save_tracked_peaks - monkeypatch it in tests")
