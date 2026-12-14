"""Tests for pygid_utils.get_pygidCoordMaps stamping _mlgidfly_det2q_dq.

mlgidBASE_untils._det2q_gid_pygid reads this attribute as det2q_gid's own,
never-drifting configured dq (see tests/test_detection_polar_grid.py for
why matrix.dq itself can't be trusted once det2pol_gid/a profile has run).
These tests check the other half of that fix: that get_pygidCoordMaps
actually stamps it, fresh on every call, on both the cache-miss (freshly
built matrix) and cache-hit (unpickled matrix) paths - the cache-hit path
is the one that matters most, since the pickled matrix on disk may already
carry a foreign dq left there before it was saved.
"""
import pickle

from mlgidfly import pygid_utils


class _FakeCoordMaps:
    """Stands in for pygid.CoordMaps: stores whatever get_pygidCoordMaps
    passes it as plain attributes, like the real dataclass would."""

    def __init__(self, params, **kwargs):
        self.params = params
        for key, value in kwargs.items():
            setattr(self, key, value)


def _config_pygid(dq):
    return {
        "conversions": {
            "det2q_gid": {"run": True, "q_xy_range": [0, 3.5], "q_z_range": [0, 3.5], "dq": dq},
        },
    }


def test_fresh_matrix_gets_det2q_dq_stamped(monkeypatch, tmp_path):
    monkeypatch.setattr(pygid_utils.pygid, "CoordMaps", _FakeCoordMaps)
    frame_params = {}

    matrix = pygid_utils.get_pygidCoordMaps(object(), _config_pygid(0.002), frame_params, tmp_path)

    assert matrix._mlgidfly_det2q_dq == 0.002
    assert frame_params["pickle_matrix_later"] is True


def test_cached_matrix_gets_det2q_dq_restamped_even_if_polluted(monkeypatch, tmp_path):
    """The matrix pickled to disk may already carry a foreign dq - left by
    det2pol_gid/a profile running after the matrix was first built, before
    it got pickled - _mlgidfly_det2q_dq must be set fresh from *this*
    call's config every time, not just once when first built."""
    monkeypatch.setattr(pygid_utils.pygid, "CoordMaps", _FakeCoordMaps)
    params = object()
    config_pygid = _config_pygid(0.002)

    frame_params = {}
    matrix = pygid_utils.get_pygidCoordMaps(params, config_pygid, frame_params, tmp_path)
    matrix.dq = 0.0099  # as if a profile had polluted it before this got pickled
    with open(frame_params["cache_path"], "wb") as fh:
        pickle.dump(matrix, fh)

    frame_params_2 = {}
    reloaded = pygid_utils.get_pygidCoordMaps(params, config_pygid, frame_params_2, tmp_path)

    assert frame_params_2["pickle_matrix_later"] is False  # confirms this was the cache-hit path
    assert reloaded.dq == 0.0099  # matrix.dq itself stays whatever was pickled - untouched
    assert reloaded._mlgidfly_det2q_dq == 0.002  # but the stash is restamped from config, fresh


def test_det2q_dq_stamped_even_without_q_xy_z_range_configured(monkeypatch, tmp_path):
    """det2q_gid can be unconfigured entirely (e.g. LISA, which has no
    q_xy_range/q_z_range) - the stash should still just be whatever dq
    resolves to, even if that is None."""
    monkeypatch.setattr(pygid_utils.pygid, "CoordMaps", _FakeCoordMaps)
    config_pygid = {"conversions": {}}
    frame_params = {}

    matrix = pygid_utils.get_pygidCoordMaps(object(), config_pygid, frame_params, tmp_path)

    assert matrix._mlgidfly_det2q_dq is None
