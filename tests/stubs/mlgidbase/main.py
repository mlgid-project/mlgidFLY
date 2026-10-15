"""Placeholder for mlgidbase.main.

mlgidfly.mlgidBASE_untils patches two attributes on this module
(det2pol_gid_pygid/det2q_gid_pygid) at import time and constructs
`mlgidBASE` instances at scan end - no test in this suite exercises either
unpatched, they're all monkeypatched before use (see
tests/test_peak_tracking.py).
"""


def det2pol_gid_pygid(conversion):
    raise NotImplementedError("stub mlgidbase.main.det2pol_gid_pygid - monkeypatch it in tests")


def det2q_gid_pygid(conversion, dq):
    raise NotImplementedError("stub mlgidbase.main.det2q_gid_pygid - monkeypatch it in tests")


class mlgidBASE:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub mlgidbase.mlgidBASE - monkeypatch it in tests")
