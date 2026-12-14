"""Tests for mlgidBASE_untils._det2pol_gid_pygid - the monkeypatch that
builds the polar image mlgidDETECT runs inference on.

Bug this guards against (found at ESRF ID10, Dec 2026): conversion.matrix[0]
(the shared pygid CoordMaps) is mutable state that conversions.det2pol_gid
and the radial_profile_gid/azim_profile_gid profiles also write their own
dq/dang/radial_range/angular_range/q_gid_pol/ang_gid_pol onto (both
ultimately call Conversion.det2pol_gid too - see pygid's
Conversion._get_polar_data). A first fix only compared dq/dang before
reusing the cached grid, but mlgidbase's calc_dq_dang derives dq from
matrix.radial_range itself - so with a narrow profile range left on the
matrix (e.g. azim_profile_gid's radial_range [0.99, 1.02]), detection's
"own" dq/dang were computed from that narrow range too, landing back on
the same wrong-sized image (~30 bins instead of 1024) and the same
onnxruntime dimension-mismatch error.

Detection's target is now derived from matrix.q_xy_range/q_z_range - the
original det2q_gid geometry extent, which no det2pol_gid-family call ever
touches - never from matrix.radial_range/angular_range, and the cached
grid is reused only when dq, dang, AND both ranges already match that
target exactly.

FakeConversion/FakeMatrix model the one pygid behavior this bug (and its
fix) hinges on: det2pol_gid shares and mutates matrix[0]'s radial_range/
angular_range/dq/dang/q_gid_pol/ang_gid_pol, recomputing them only when
requested values differ from what's already cached (None means "reuse
whatever is there").
"""
import pickle

import pytest

from mlgidfly import mlgidBASE_untils as mbu


class FakeMatrix:
    def __init__(self, q_xy_range=(0, 3), q_z_range=(0, 3)):
        self.q_xy_range = q_xy_range
        self.q_z_range = q_z_range
        # What pygid would set these to at construction, from the same
        # q_xy_range/q_z_range - the starting point only: det2pol_gid-family
        # calls mutate radial_range/angular_range/dq/dang from here on,
        # exactly like the real bug report describes.
        self.radial_range = (0, (q_xy_range[-1] ** 2 + q_z_range[-1] ** 2) ** 0.5)
        self.angular_range = (0, 90)
        self.dq = None
        self.dang = 0.3  # pygid's own CoordMaps dataclass default


class FakeConversion:
    def __init__(self, matrix):
        self.matrix = [matrix]
        self.calls = []

    def det2pol_gid(self, dq=None, dang=None, radial_range=None, angular_range=None,
                     return_result=False, **kwargs):
        matrix = self.matrix[0]
        self.calls.append({"dq": dq, "dang": dang, "radial_range": radial_range, "angular_range": angular_range})

        target_radial_range = matrix.radial_range if radial_range is None else radial_range
        target_angular_range = matrix.angular_range if angular_range is None else angular_range
        target_dq = matrix.dq if dq is None else dq
        target_dang = matrix.dang if dang is None else dang

        recalc = (
            not hasattr(matrix, "q_gid_pol")
            or tuple(target_radial_range) != tuple(matrix.radial_range)
            or tuple(target_angular_range) != tuple(matrix.angular_range)
            or target_dq != matrix.dq
            or target_dang != matrix.dang
        )
        if recalc:
            matrix.radial_range = target_radial_range
            matrix.angular_range = target_angular_range
            matrix.dq = target_dq
            matrix.dang = target_dang
            matrix.q_gid_pol = ("q_grid", matrix.radial_range, matrix.dq)
            matrix.ang_gid_pol = ("ang_grid", matrix.angular_range, matrix.dang)
            matrix.img_gid_pol = ("img", matrix.radial_range, matrix.angular_range, matrix.dq, matrix.dang)
        if return_result:
            return matrix.q_gid_pol, matrix.ang_gid_pol, matrix.img_gid_pol
        return None


def _detection_target(conversion):
    """What detection's own grid must look like - derived from
    q_xy_range/q_z_range, which never drifts, regardless of whatever is
    currently on matrix.radial_range/angular_range/dq/dang."""
    return mbu._detection_polar_grid_target(conversion)


def _expected_img(conversion):
    radial_range, angular_range, dq, dang = _detection_target(conversion)
    return ("img", radial_range, angular_range, dq, dang)


def test_detection_builds_its_own_grid_on_a_fresh_matrix():
    conversion = FakeConversion(FakeMatrix())

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    assert img_pol == _expected_img(conversion)


def test_det2pol_gid_with_a_custom_range_after_detection_does_not_corrupt_the_next_detection_call():
    """Order: detection, then a det2pol_gid conversion with its own custom
    dq/dang/radial_range (e.g. dq=0.002, dang=0.1, radial_range=[0.5, 1.5]) -
    as run_single_conversion calls it directly. A later detection call
    (e.g. frame 1 reusing the same matrix) must still get its own grid."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)  # frame N: detection runs first
    conversion.det2pol_gid(dq=0.002, dang=0.1, radial_range=(0.5, 1.5),
                           angular_range=(0, 90), return_result=True)

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)  # frame N+1: detection again

    assert img_pol == _expected_img(conversion)
    assert img_pol[1] != (0.5, 1.5)


def test_det2pol_gid_with_a_custom_range_before_detection_does_not_corrupt_detection():
    """Reverse order: a det2pol_gid conversion with a custom narrow range
    runs first, detection runs after, in the same frame."""
    conversion = FakeConversion(FakeMatrix())

    conversion.det2pol_gid(dq=0.002, dang=0.1, radial_range=(0.5, 1.5),
                           angular_range=(0, 90), return_result=True)
    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    assert img_pol == _expected_img(conversion)


@pytest.mark.parametrize("order", ["profile_first", "detection_first"])
def test_radial_or_azim_profile_with_a_narrow_range_does_not_corrupt_detection(order):
    """The exact ESRF ID10 scenario: azim_profile_gid "azim_perovskite_cubic_1"
    ran with radial_range [0.99, 1.02], dq 0.01, dang 1 - both
    radial_profile_gid and azim_profile_gid call Conversion.det2pol_gid
    internally (_get_polar_data), same matrix mutation as the det2pol_gid
    conversion type, just via a different caller."""
    conversion = FakeConversion(FakeMatrix())

    def run_radial_and_azim_profiles():
        conversion.det2pol_gid(dq=0.002, dang=None, radial_range=(0, 3),
                               angular_range=(0, 90), return_result=True)  # radial_profile_gid
        conversion.det2pol_gid(dq=0.01, dang=1, radial_range=(0.99, 1.02),
                               angular_range=(0, 90), return_result=True)  # azim_profile_gid

    if order == "profile_first":
        run_radial_and_azim_profiles()
        q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)
    else:
        mbu._det2pol_gid_pygid(conversion)
        run_radial_and_azim_profiles()
        q_abs, chi, img_pol = mbu._det2pol_gid_pygid(conversion)

    assert img_pol == _expected_img(conversion)
    assert img_pol[1] != (0.99, 1.02)  # not azim_profile_gid's narrow range


def test_detection_recovers_from_a_matrix_pickled_with_a_narrow_profile_range():
    """Scan N-1's frame 0 runs detection clean, then azim_profile_gid's
    narrow radial_range later in that same frame overwrites the matrix's
    range, and that polluted matrix gets pickled to
    config_dir/matrices/<hash>.pkl (pygid_utils._save_matrix). Scan N loads
    that pickle fresh (get_pygidCoordMaps) - detection on its frame 0 must
    still get its own grid, not the pickled-in narrow one."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)  # scan N-1, frame 0: detection (clean)
    conversion.det2pol_gid(dq=0.01, dang=1, radial_range=(0.99, 1.02),
                           angular_range=(0, 90), return_result=True)  # azim_profile_gid pollutes it

    reloaded_matrix = pickle.loads(pickle.dumps(conversion.matrix[0]))
    reloaded_conversion = FakeConversion(reloaded_matrix)

    q_abs, chi, img_pol = mbu._det2pol_gid_pygid(reloaded_conversion)  # scan N, frame 0

    assert img_pol == _expected_img(reloaded_conversion)
    assert img_pol[1] != (0.99, 1.02)


def test_detection_does_not_recompute_when_already_its_own_grid():
    """No other conversion ran in between - detection's second call must
    reuse the cached grid (all four params None) rather than unnecessarily
    request a recompute, matching pygid's own recalc-skip semantics."""
    conversion = FakeConversion(FakeMatrix())

    mbu._det2pol_gid_pygid(conversion)
    conversion.calls.clear()
    mbu._det2pol_gid_pygid(conversion)

    assert conversion.calls == [{"dq": None, "dang": None, "radial_range": None, "angular_range": None}]


def test_detection_target_falls_back_to_matrix_radial_range_without_q_xy_z_range():
    """When det2q_gid's q_xy_range/q_z_range weren't configured, there is no
    independent source to derive the target from - fall back to whatever
    matrix.radial_range/angular_range already is (matches the pre-fix
    behavior for this one config shape, which this fix does not change)."""
    matrix = FakeMatrix()
    matrix.q_xy_range = None
    matrix.q_z_range = None
    matrix.radial_range = (0, 2.5)
    conversion = FakeConversion(matrix)

    radial_range, angular_range, dq, dang = mbu._detection_polar_grid_target(conversion)

    assert radial_range == (0, 2.5)
    assert angular_range == (0, 90)
