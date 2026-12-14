import pygid
from .data_iterator import resolve_data_reader_function
from pathlib import Path
import logging
import os

from .pygid_utils import (get_pygidExpParams, get_pygidCoordMaps, get_pygidConversion,
                         set_plot_defaults, _save_matrix, run_single_conversion)
from .mlgidBASE_untils import run_pipeline
logger = logging.getLogger("mlgidfly.execution")


def set_plot_flag(config, frame_idx):
    if config['MLGID'].get('visualization') is None:
        return False
    if frame_idx % config['MLGID']['visualization'].get('png_every_n_frames', 10)==0:
        return True
    return False

def set_path_to_save_fig(scan_params, frame_idx):
    dir = Path(scan_params["output_filename"]).parent
    name = Path(scan_params["output_filename"]).stem
    return str(dir / "plots" / f"{name}_{frame_idx:04d}.png")

def read_motor_from_file(config, scan_params, frame_params):
    # LISA has no single incidence angle - its geometry comes from
    # lisa.get_lisa_ExpParams instead (see get_pygidExpParams).
    if not config['MLGID']['pygid'].get('is_lisa', False):
        read_angle_of_incidence_from_file(config['MLGID']['pygid'], scan_params, frame_params)
    read_metadata_from_file(config['MLGID']['metadata']['exp_metadata'], scan_params, frame_params)

def read_angle_of_incidence_from_file(config_pygid, scan_params, frame_params):
    reader = resolve_data_reader_function(config_pygid.get('angle_of_incidence_reader'),
                                          "mlgidfly.user_extensions.get_angle_of_incidence_P08")
    frame_params['angle_of_incidence'] = reader(
        scan_params["input_filename"],
        scan_params["scan_nb"],
        config_pygid.get('angle_of_incidence_motor', 'om'),
        frame_params['frame_idx'])

    if frame_params['angle_of_incidence'] is None:
        # A wrong (0) incidence angle silently corrupts every q-value this
        # frame computes - fail loudly instead.
        raise ValueError(
            f"angle_of_incidence_reader returned None for frame {frame_params['frame_idx']} "
            f"of scan {scan_params['scan_nb']}"
        )

def read_metadata_from_file(exp_metadata_config, scan_params, frame_params):
    if exp_metadata_config is None:
        return
    exp_metadata_config['metadata']['filename'] = scan_params['input_filename']
    motor_dict = exp_metadata_config.get('motors_from_file')
    if motor_dict is None:
        return
    reader = resolve_data_reader_function(exp_metadata_config.get('metadata_reader'),
                                          "mlgidfly.user_extensions.read_exp_params_P08")
    exp_params = reader(scan_params["input_filename"],
        scan_params["scan_nb"],
        frame_params['frame_idx'],
        motor_dict)
    exp_metadata_config['metadata'].update(exp_params)
    exp_metadata_config['extend_fields'] = list(key for key in exp_params.keys() if key not in ['start_time', 'end_time'])

def set_metadata(config, scan_params, frame_params):
    if scan_params.get("smpl_metadata_file"):
        frame_params['smpl_metadata'] = pygid.SampleMetadata(path_to_load=scan_params["smpl_metadata_file"])
    else:
        frame_params['smpl_metadata'] = None
    exp_metadata = config['MLGID']['metadata']['exp_metadata']
    frame_params['exp_metadata'] = pygid.ExpMetadata(
        frame_idx=frame_params["frame_idx"],
        **exp_metadata['metadata'],
        extend_fields=exp_metadata.get('extend_fields', []),
    )

def _resolve_conversion_variants(conversion_type, entry_cfg):
    """Normalize one conversions-config entry to a list of per-call configs.

    Only line-profile types (radial/azim/horiz/vert profile, plain or _gid)
    may give a list instead of a single mapping, to run the same profile over
    several ranges per frame, each with its own `entry` (h5 group/PNG suffix).
    det2q_gid/det2pol_gid/det2q/det2pol stay single mappings: their ranges
    also feed the shared coordinate matrix (get_pygidCoordMaps), which only
    supports one range per frame.
    """
    if isinstance(entry_cfg, list):
        if 'profile' not in conversion_type:
            raise ValueError(
                f"conversions.{conversion_type}: a list of variants is only "
                f"supported for line-profile types, not {conversion_type!r}"
            )
        return entry_cfg
    return [entry_cfg]


def run_processing(config, scan_params, frame_params):
    read_motor_from_file(config, scan_params, frame_params)
    set_metadata(config, scan_params, frame_params)

    params = get_pygidExpParams(config['MLGID']['pygid'], scan_params, frame_params)
    matrix = get_pygidCoordMaps(params, config['MLGID']['pygid'], frame_params,
                                os.path.join(config['ENV']['base_dir'],config['ENV']['config_dir']))
    conversion = get_pygidConversion(matrix, config, scan_params, frame_params)
    set_plot_defaults(conversion, config['MLGID'].get('visualization'))

    conversion_funcs = config['MLGID']['pygid']['conversions']
    conversion_types = [
        'det2q_gid', 'det2pol_gid', 'radial_profile_gid', 'azim_profile_gid',
        'horiz_profile_gid', 'vert_profile_gid',
        'det2q', 'det2pol', 'radial_profile', 'azim_profile',
        'horiz_profile', 'vert_profile',
    ]

    if config['MLGID'].get('mlgidDETECT', {}).get('run', False):
        run_pipeline(conversion, config['MLGID'], scan_params, frame_params)
        conversion_types.remove('det2q_gid')


    for conversion_type in conversion_types:
        entry_cfg = conversion_funcs.get(conversion_type)
        if not entry_cfg:
            continue
        for variant in _resolve_conversion_variants(conversion_type, entry_cfg):
            if variant.get('run', False):
                run_single_conversion(conversion, config, scan_params, frame_params, conversion_type, variant)

    _save_matrix(matrix, frame_params['pickle_matrix_later'], frame_params['cache_path'])