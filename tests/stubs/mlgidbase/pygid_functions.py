"""Placeholder for mlgidbase.pygid_functions.

Only the three names mlgidfly.mlgidBASE_untils imports from here need to
exist; save_tracked_peaks is monkeypatched in every test that reaches
finalize_peak_tracking (see tests/test_peak_tracking.py).
"""


def det2pol_gid_pygid(conversion):
    raise NotImplementedError("stub mlgidbase.pygid_functions.det2pol_gid_pygid - monkeypatch it in tests")


def det2q_gid_pygid(conversion, dq):
    raise NotImplementedError("stub mlgidbase.pygid_functions.det2q_gid_pygid - monkeypatch it in tests")


def save_tracked_peaks(filename, entry, tracked_peaks, metadata=None):
    raise NotImplementedError("stub mlgidbase.pygid_functions.save_tracked_peaks - monkeypatch it in tests")
