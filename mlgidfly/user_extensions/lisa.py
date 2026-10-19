"""LISA diffractometer geometry.
"""
import numpy as np
import pygid

from ..data_iterator import resolve_data_reader_function

BETA_ALIGN = 0.0
LISA_MOTORS = (
    "/scan/data/alpha_pos",
    "/scan/data/beta_pos",
    "/scan/data/stth_pos",
)
LISA_MOTORS_READER = "mlgidfly.user_extensions.get_angle_of_incidence_P08"


def get_lisa_motors(scan_params, frame_params):
    """Read alpha/beta/stth at the current frame - one HDF5 read per motor
    path in LISA_MOTORS, via the same per-frame single-motor reader the
    GID setups use for their incidence angle."""
    reader = resolve_data_reader_function(LISA_MOTORS_READER)
    return tuple(
        reader(scan_params["input_filename"], scan_params["scan_nb"], motor_path, frame_params['frame_idx'])
        for motor_path in LISA_MOTORS
    )


def get_lisa_ExpParams(pygid_config, scan_params, frame_params):
    alpha, beta, stth = get_lisa_motors(scan_params, frame_params)

    params = pygid.ExpParams(
        poni_path=pygid_config["poni_path"],
        mask_path=pygid_config.get("mask_path"),
        fliplr=pygid_config.get("fliplr", False),
        flipud=pygid_config.get("flipud", True),
        transp=pygid_config.get("transp", False),
    )

    # Combine the poni's own detector tilt (rot1/rot2, already loaded onto
    # params by ExpParams.__post_init__) with the sample's live orientation
    # (BETA_ALIGN - a fixed calibration offset - and the current alpha/
    # beta/stth) into one rotation stack, exactly as the reference script.
    rot1, rot2, rot3 = pygid.calc_rots(
        axes="zyyyzy",
        angles=[
            -np.rad2deg(params.rot1), -np.rad2deg(params.rot2),
            BETA_ALIGN, -beta, -stth, -alpha,
        ],
        degrees=True,
        transp=pygid_config.get("transp", False),
        flipud=pygid_config.get("flipud", True),
        fliplr=pygid_config.get("fliplr", True),
    )
    params.rot1 = rot1
    params.rot2 = rot2
    params.rot3 = rot3
    return params


def apply_lisa_matrix_kwargs(pygid_config, matrix_kwargs):
    """Override pygid.CoordMaps kwargs in place for LISA.

    LISA has no q_xy/q_z grazing-incidence box (no det2q_gid) to derive
    radial_range/angular_range/dq/dang from, so this reuses det2pol's own
    conversion config for the matrix instead.
    """
    det2pol_config = pygid_config['conversions'].get('det2pol', {})
    matrix_kwargs['q_xy_range'] = None
    matrix_kwargs['q_z_range'] = None
    matrix_kwargs['radial_range'] = det2pol_config.get('radial_range')
    matrix_kwargs['angular_range'] = det2pol_config.get('angular_range')
    matrix_kwargs['dq'] = det2pol_config.get('dq')
    if det2pol_config.get('dang') is not None:
        # CoordMaps.dang defaults to 0.3 - only override it when det2pol
        # actually sets one, don't pass dang=None and clobber that default.
        matrix_kwargs['dang'] = det2pol_config['dang']
