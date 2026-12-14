"""Tests for mlgidBASE_untils._det2pol_gid_pygid and _det2q_gid_pygid - the
monkeypatches mlgidbase.main._initialize_source calls to build, respectively,
the polar image mlgidDETECT runs inference on and the q-space image saved
as e.g. "transformed_image"/img_gid_q.

Both bugs this guards against (found at ESRF ID10, Dec 2026) are the same
family: conversion.matrix[0] (the shared pygid CoordMaps) has exactly ONE
dq field, read/written by both _calc_pol_giwaxs_ (det2pol_gid, and the
radial_profile_gid/azim_profile_gid profiles via Conversion._get_polar_data)
and _calc_recip_giwaxs_ (det2q_gid) - "dq = self.dq if dq is None else dq;
self.dq = dq" in both. Whichever of them last ran leaves its own dq on the
matrix for the other to find.

- det2pol_gid_pygid: a first fix only compared dq/dang before reusing the
  cached polar grid, but mlgidbase's calc_dq_dang derives dq from
  matrix.radial_range itself - so with a narrow profile range left on the
  matrix (e.g. azim_profile_gid's radial_range [0.99, 1.02]), detection's
  "own" dq/dang were computed from that narrow range too, landing back on
  the same wrong-sized image (~30 bins instead of 1024) and the same
  onnxruntime dimension-mismatch error. Fixed by deriving the target from
  matrix.q_xy_range/q_z_range instead, which no det2pol_gid-family call
  ever touches, and reusing the cached grid only when dq, dang, AND both
  ranges already match that target exactly.

- det2q_gid_pygid: mlgidbase.main captures `dq` from matrix.dq *before*
  calling det2pol_gid_pygid (which then overwrites it with detection's own
  step), so by the time det2q_gid_pygid runs, both the passed-in `dq` and
  matrix.dq itself are unreliable - on a later frame whose matrix already
  carries a profile's step from the previous frame, det2q_gid_pygid's
  dq=None "reuse" request rebuilds the q-space image on that foreign step
  instead of det2q_gid's own, over the same correct q_xy_range/q_z_range -
  same symptom, a wrong-shaped image that can't append to the first
  frame's HDF5 group. Fixed by reading det2q_gid's own dq from
  matrix._mlgidfly_det2q_dq, stashed by pygid_utils.get_pygidCoordMaps as
  a plain attribute pygid itself never touches.

FakeConversion/FakeMatrix model the one pygid behavior both bugs (and both
fixes) hinge on: det2pol_gid and det2q_gid share and mutate matrix[0]'s
dq (and, for det2pol_gid, radial_range/angular_range/q_gid_pol/ang_gid_pol
too), recomputing only when requested values differ from what's already
cached (None means "reuse whatever is there").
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
        self.det2q_calls = []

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

    def det2q_gid(self, dq=None, q_xy_range=None, q_z_range=None,
                  return_result=False, **kwargs):
        """Models pygid's _calc_recip_giwaxs_: reads/writes the SAME
        matrix.dq field det2pol_gid does; q_xy_range/q_z_range are used to
        build the grid but (like radial_range/angular_range for det2pol_gid)
        are never written back onto the matrix."""
        matrix = self.matrix[0]
        self.det2q_calls.append({"dq": dq, "q_xy_range": q_xy_range, "q_z_range": q_z_range})

        target_q_xy_range = matrix.q_xy_range if q_xy_range is None else q_xy_range
        target_q_z_range = matrix.q_z_range if q_z_range is None else q_z_range
        target_dq = matrix.dq if dq is None else dq

        recalc = (
            not hasattr(matrix, "q_xy")
            or tuple(target_q_xy_range) != tuple(matrix.q_xy_range)
            or tuple(target_q_z_range) != tuple(matrix.q_z_range)
            or target_dq != matrix.dq
        )
        if recalc:
            matrix.dq = target_dq
            matrix.q_xy = ("q_xy_grid", target_q_xy_range, matrix.dq)
            matrix.q_z = ("q_z_grid", target_q_z_range, matrix.dq)
        # _remap_general_ re-remaps the current frame's raw image every
        # call, recalc or not - img_gid_q lives on the conversion, not the
        # matrix (see mlgidbase's _clean_previous_results).
        self.img_gid_q = ("img_gid_q", matrix.q_xy_range, matrix.q_z_range, matrix.dq)
        if return_result:
            return matrix.q_xy, matrix.q_z, self.img_gid_q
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


# --- det2q_gid_pygid: the q-space image (e.g. "transformed_image"/img_gid_q) ---

def _det2q_matrix(q_xy_range=(0, 3.5), q_z_range=(0, 3.5), det2q_dq=0.002):
    """A matrix as pygid_utils.get_pygidCoordMaps would build/stamp it for
    det2q_gid.run=true, q_xy_range/q_z_range/dq as given."""
    matrix = FakeMatrix(q_xy_range=q_xy_range, q_z_range=q_z_range)
    matrix._mlgidfly_det2q_dq = det2q_dq
    return matrix


def test_det2q_gid_builds_its_own_grid_on_a_fresh_matrix():
    conversion = FakeConversion(_det2q_matrix())

    # _det2q_gid_pygid always calls with return_result=False, matching
    # mlgidbase.main's own call (its return value is discarded there too) -
    # the image it built is read back from conversion.img_gid_q instead.
    mbu._det2q_gid_pygid(conversion, dq=None)

    assert conversion.img_gid_q == ("img_gid_q", (0, 3.5), (0, 3.5), 0.002)


def test_det2q_gid_rebuilds_from_its_own_dq_when_matrix_dq_was_changed_by_detections_polar_grid():
    """The exact ESRF ID10 scenario: det2q_gid's dq (0.002) gets overwritten
    by detection's polar step (sqrt(3.5**2+3.5**2)/1024) later in the same
    frame (or carried over from a previous frame via the pickle cache).
    mlgidbase.main._initialize_source then calls det2q_gid_pygid with
    whatever matrix.dq was *before* that overwrite - stale either way, and
    _det2q_gid_pygid's old dq=None reuse request would rebuild on the
    polar step instead. Use mbu._det2q_gid_pygid directly here with a
    deliberately stale `dq` argument, to isolate this from
    _det2pol_gid_pygid's own correctness (covered above)."""
    matrix = _det2q_matrix()
    conversion = FakeConversion(matrix)
    conversion.det2q_gid(dq=0.002, q_xy_range=(0, 3.5), q_z_range=(0, 3.5), return_result=True)  # frame 0: correct

    polar_dq = (3.5 ** 2 + 3.5 ** 2) ** 0.5 / 1024
    conversion.det2pol_gid(dq=polar_dq, dang=90 / 512, radial_range=(0, (3.5 ** 2 + 3.5 ** 2) ** 0.5),
                           angular_range=(0, 90), return_result=True)  # detection's polar grid overwrites matrix.dq
    stale_dq_passed_in = matrix.dq  # what mlgidbase would pass in - already wrong
    assert stale_dq_passed_in == polar_dq

    mbu._det2q_gid_pygid(conversion, dq=stale_dq_passed_in)

    assert conversion.img_gid_q == ("img_gid_q", (0, 3.5), (0, 3.5), 0.002)


def test_det2q_gid_falls_back_to_the_passed_dq_without_a_stashed_value():
    """A matrix not built via get_pygidCoordMaps has no _mlgidfly_det2q_dq -
    fall back to whatever mlgidbase passed in (the pre-fix behavior for
    this one case, e.g. LISA configs with no det2q_gid at all)."""
    matrix = FakeMatrix()
    conversion = FakeConversion(matrix)

    mbu._det2q_gid_pygid(conversion, dq=0.05)

    assert conversion.img_gid_q == ("img_gid_q", (0, 3), (0, 3), 0.05)


def _initialize_source_like_mlgidbase(conversion):
    """Mirrors mlgidbase.main._initialize_source's exact order: capture dq
    *before* the polar call runs (it can already be stale on a later
    frame), then run the polar grid (which may overwrite matrix.dq with
    detection's own step), then run det2q_gid with that captured value -
    exactly how mlgidbase.main drives the two patched functions together."""
    dq_init = conversion.matrix[0].dq
    img_pol = mbu._det2pol_gid_pygid(conversion)[2]
    mbu._det2q_gid_pygid(conversion, dq_init)  # return value discarded, same as mlgidbase.main
    return img_pol, conversion.img_gid_q


def test_q_image_keeps_the_same_shape_across_frames_despite_polar_and_profile_pollution():
    """Full sequence test: frame 0 builds the q image correctly; later in
    that same frame, detection's polar grid and a profile's narrow range
    (mlgid_prod.py's conversion_types loop, which runs after
    mlgidBASE(...) construction) both leave their own step on matrix.dq;
    the matrix is then pickled (pygid_utils._save_matrix) and reloaded for
    frame 1 - the q image must come out with the exact same shape/step on
    both frames, not the one left by whichever ran last."""
    matrix = _det2q_matrix()
    conversion = FakeConversion(matrix)

    img_pol_0, img_q_0 = _initialize_source_like_mlgidbase(conversion)  # frame 0

    # later in frame 0: radial_profile_gid then azim_profile_gid, as in
    # mlgid_prod.py's conversion_types loop
    conversion.det2pol_gid(dq=0.002, dang=None, radial_range=(0.25, 4.5),
                           angular_range=(0, 90), return_result=True)
    conversion.det2pol_gid(dq=0.01, dang=1, radial_range=(0.99, 1.02),
                           angular_range=(0, 90), return_result=True)

    reloaded_matrix = pickle.loads(pickle.dumps(matrix))  # pygid_utils._save_matrix + get_pygidCoordMaps reload
    reloaded_conversion = FakeConversion(reloaded_matrix)

    img_pol_1, img_q_1 = _initialize_source_like_mlgidbase(reloaded_conversion)  # frame 1

    assert img_q_1 == img_q_0 == ("img_gid_q", (0, 3.5), (0, 3.5), 0.002)
    assert img_pol_1 == img_pol_0
