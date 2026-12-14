"""Tests for mlgidBASE_untils._det2pol_gid_pygid - the monkeypatch that
builds the polar image mlgidDETECT runs inference on.

Bug this guards against (found at ESRF ID10, Dec 2026): conversion.matrix[0]
(the shared pygid CoordMaps) is mutable state that conversions.det2pol_gid
and the radial_profile_gid/azim_profile_gid profiles also write their own
dq/dang/q_gid_pol/ang_gid_pol onto (both ultimately call Conversion.det2pol_gid
too - see pygid's Conversion._get_polar_data). The old monkeypatch reused
*any* already-present q_gid_pol/ang_gid_pol unconditionally, so whichever
conversion ran last (in this frame, a previous frame, or a previous scan via
mlgidfly's pickled matrix cache) silently fed detection the wrong-sized
image - onnxruntime then raises on a dimension mismatch, and because that
happens inside _run_detection's frame_idx==0 setup, scan_params['imp_detect']
never gets set, so every later frame in that scan fails with a KeyError
instead.

FakeConversion/FakeMatrix model only the one pygid behavior this bug (and
its fix) hinges on: det2pol_gid shares matrix[0].dq/dang/q_gid_pol/
ang_gid_pol, and only recomputes them when the requested dq/dang differ
from what's already cached there (dq=dang=None means "reuse whatever is
there", matching pygid's own recalc-skip semantics - see
pygid/pygid/conversion.py Conversion.det2pol_gid's `recalc` computation).
"""
import pickle

import pytest

from mlgidfly import mlgidBASE_untils as mbu


class FakeMatrix:
    def __init__(self, radial_range=(0, 3)):
        self.radial_range = radial_range
        self.dq = None
        self.dang = 0.3  # pygid's own CoordMaps dataclass default


class FakeConversion:
    def __init__(self, matrix):
        self.matrix = [matrix]
        self.calls = []

    def det2pol_gid(self, dq=None, dang=None, return_result=False, **kwargs):
        matrix = self.matrix[0]
        self.calls.append({"dq": dq, "dang": dang})
        recalc = (
            not hasattr(matrix, "q_gid_pol")
            or (dq is not None and dq != matrix.dq)
            or (dang is not None and dang != matrix.dang)
        )
        if recalc:
            if dq is not None:
                matrix.dq = dq
            if dang is not None:
                matrix.dang = dang
            matrix.q_gid_pol = ("q_grid", matrix.dq)
            matrix.ang_gid_pol = ("ang_grid", matrix.dang)
            matrix.img_gid_pol = ("img", matrix.dq, matrix.dang)
        if return_result:
            return matrix.q_gid_pol, matrix.ang_gid_pol, matrix.img_gid_pol
        return None


def _detection_target(conversion):
    """What detection's own grid must look like: dq/dang from calc_dq_dang,
    derived from this matrix's (stable, never overwritten by det2pol_gid)
    radial_range."""
    dq, dang = mbu.calc_dq_dang(conversion)
    return dq, dang


def test_detection_builds_its_own_grid_on_a_fresh_matrix():
    conversion = FakeConversion(FakeMatrix())

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    dq, dang = _detection_target(conversion)
    assert img_pol == ("img", dq, dang)


def test_det2pol_gid_after_detection_does_not_corrupt_the_next_detection_call():
    """Order: detection, then a det2pol_gid conversion with its own custom
    dq/dang (e.g. dq=0.002, dang=0.1) - as run_single_conversion calls it
    directly, within the same frame. A later detection call (e.g. frame 1
    reusing the same matrix) must still get its own grid, not the custom one."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)  # frame N: detection runs first
    conversion.det2pol_gid(dq=0.002, dang=0.1, return_result=True)  # then det2pol_gid conversion

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)  # frame N+1: detection again

    dq, dang = _detection_target(conversion)
    assert img_pol == ("img", dq, dang)
    assert (dq, dang) != (0.002, 0.1)


def test_det2pol_gid_before_detection_does_not_corrupt_detection():
    """Reverse order: a det2pol_gid conversion with custom dq/dang runs
    first, detection runs after, in the same frame - detection must still
    get its own grid, not reuse the conversion's."""
    conversion = FakeConversion(FakeMatrix())

    conversion.det2pol_gid(dq=0.002, dang=0.1, return_result=True)
    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    dq, dang = _detection_target(conversion)
    assert img_pol == ("img", dq, dang)


@pytest.mark.parametrize("order", ["profile_first", "detection_first"])
def test_radial_or_azim_profile_does_not_corrupt_detection(order):
    """radial_profile_gid (dq=0.002, dang left at pygid's default) and
    azim_profile_gid (dq=0.01, dang=1, as a list of two ranges at ESRF ID10)
    both call Conversion.det2pol_gid internally (_get_polar_data) - same
    matrix mutation as the det2pol_gid conversion type, just via a
    different caller. Exercise both orders relative to detection."""
    conversion = FakeConversion(FakeMatrix())

    def run_radial_and_azim_profiles():
        conversion.det2pol_gid(dq=0.002, dang=None, return_result=True)  # radial_profile_gid
        conversion.det2pol_gid(dq=0.01, dang=1, return_result=True)  # azim_profile_gid variant 1
        conversion.det2pol_gid(dq=0.01, dang=1, return_result=True)  # azim_profile_gid variant 2

    if order == "profile_first":
        run_radial_and_azim_profiles()
        q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)
    else:
        mbu._det2pol_gid_pygid(conversion)
        run_radial_and_azim_profiles()
        q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    dq, dang = _detection_target(conversion)
    assert img_pol == ("img", dq, dang)


def test_detection_recovers_from_a_matrix_pickled_with_a_foreign_grid():
    """The ESRF ID10 scenario: scan N-1's frame 0 runs detection clean, then
    a profile/det2pol_gid conversion later in that same frame overwrites
    the matrix's grid, and that polluted matrix gets pickled to
    config_dir/matrices/<hash>.pkl (pygid_utils._save_matrix). Scan N loads
    that pickle fresh (get_pygidCoordMaps) - detection on its frame 0 must
    still get its own grid, not the pickled-in foreign one."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)  # scan N-1, frame 0: detection (clean)
    conversion.det2pol_gid(dq=0.002, dang=0.1, return_result=True)  # ...then a profile pollutes it

    reloaded_matrix = pickle.loads(pickle.dumps(conversion.matrix[0]))
    reloaded_conversion = FakeConversion(reloaded_matrix)

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(reloaded_conversion)  # scan N, frame 0

    dq, dang = _detection_target(reloaded_conversion)
    assert img_pol == ("img", dq, dang)
    assert (dq, dang) != (0.002, 0.1)


def test_detection_does_not_recompute_when_already_its_own_grid():
    """No other conversion ran in between - detection's second call must
    reuse the cached grid (dq=dang=None) rather than unnecessarily request
    a recompute, matching pygid's own recalc-skip semantics."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)
    conversion.calls.clear()
    mbu._det2pol_gid_pygid(conversion)

    assert conversion.calls == [{"dq": None, "dang": None}]
