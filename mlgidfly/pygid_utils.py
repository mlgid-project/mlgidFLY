import hashlib
import numpy as np
import pygid
import pickle
import os
import logging
import threading

from .mlgidBASE_untils import finalize_peak_tracking
from .user_extensions.lisa import get_lisa_ExpParams, apply_lisa_matrix_kwargs

logger = logging.getLogger("mlgidfly.pygid_utils")
_SAVE_LOCK = threading.Lock()
_MATRIX_LOCK = threading.Lock()

def get_pygidExpParams(pygid_config, scan_params, frame_params):
    # check if LISA diffractometer
    if pygid_config.get('is_lisa', False):
        return get_lisa_ExpParams(pygid_config, scan_params, frame_params)

    return pygid.ExpParams(
        poni_path=pygid_config["poni_path"],
        mask_path=pygid_config.get("mask_path"),
        fliplr=pygid_config.get("fliplr", True),
        flipud=pygid_config.get("flipud", True),
        transp=pygid_config.get("transp", False),
        ai=frame_params["angle_of_incidence"],
    )


def get_pygidCoordMaps(params, config_pygid, frame_params, config_dir):
    matrix_args = (
        params,
        config_pygid,
    )

    key_bytes = pickle.dumps(matrix_args)
    key_hash = hashlib.md5(key_bytes).hexdigest()

    cache_path = os.path.join(str(config_dir), "matrices", key_hash + ".pkl")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    q_xy_range = config_pygid['conversions'].get('det2q_gid', {}).get("q_xy_range")
    q_z_range = config_pygid['conversions'].get('det2q_gid', {}).get("q_z_range")
    dq = config_pygid['conversions'].get('det2q_gid', {}).get("dq")

    pickle_matrix_later = False
    with _MATRIX_LOCK:
        if os.path.exists(cache_path):
            # Disk-backed cache: once a given (params, config_pygid) combination
            # has been computed once, ever, later frames/scans just unpickle it.
            with open(cache_path, "rb") as fh:
                matrix = pickle.load(fh)
                logger.info("Reuse the matrix")
        else:
            logger.info("Calculate a new matrix")
            # Pin radial_range/angular_range from q_xy_range/q_z_range instead
            # of leaving pygid to auto-derive them from detector geometry.
            if q_xy_range is not None and q_z_range is not None:
                radial_range = (0, np.sqrt(q_xy_range[1] ** 2 + q_z_range[1] ** 2))
                angular_range = (0, 90)
            else:
                radial_range = None
                angular_range = None

            matrix_kwargs = dict(
                vert_positive=config_pygid.get('vert_positive', False),
                hor_positive=config_pygid.get('hor_positive', False),
                q_xy_range=q_xy_range,
                q_z_range=q_z_range,
                dq=dq,
                radial_range=radial_range,
                angular_range=angular_range,
            )
            if config_pygid.get('is_lisa', False):
                apply_lisa_matrix_kwargs(config_pygid, matrix_kwargs)
            matrix = pygid.CoordMaps(params, **matrix_kwargs)
            pickle_matrix_later = True

    # det2q_gid's own configured dq, stamped fresh on every call (cache hit
    # or miss) as a plain attribute pygid itself never reads or writes.
    # matrix.dq is shared with det2pol_gid/the profiles and gets
    # overwritten by whichever of them last ran - including, now, a pickled
    # matrix carrying that over into a later frame or scan - so it cannot
    # be trusted to still hold det2q_gid's value; see
    # mlgidBASE_untils._det2q_gid_pygid, the only reader of this attribute.
    matrix._mlgidfly_det2q_dq = dq

    frame_params['pickle_matrix_later'] = pickle_matrix_later
    frame_params['cache_path'] = cache_path
    return matrix


def get_pygidConversion(matrix, config, scan_params, frame_params):
    return pygid.Conversion(
        matrix=matrix,
        img_raw=frame_params["img_raw"],
    )

def set_plot_defaults(conversion, visualization_config):
    plot_default_params = [
        'font_size', 'axes_titlesize', 'axes_labelsize',
        'grid', 'grid_color', 'grid_linestyle', 'grid_linewidth',
        'xtick_labelsize', 'ytick_labelsize',
        'legend_fontsize', 'legend_loc', 'legend_frameon', 'legend_borderpad', 'legend_borderaxespad',
        'figure_titlesize', 'figsize', 'axes_linewidth',
        'savefig_dpi', 'savefig_transparent', 'savefig_bbox_inches', 'savefig_pad_inches',
        'line_linewidth', 'line_color', 'line_linestyle', 'line_marker',
        'scatter_marker', 'scatter_edgecolors', 'cmap',
    ]

    visualization_config = visualization_config or {}
    params = {key: visualization_config[key] for key in plot_default_params if key in visualization_config}
    conversion.set_plot_defaults(**params)

def _save_matrix(matrix, save_matrix_later, cache_path):
    with _MATRIX_LOCK:
        if save_matrix_later:
            with open(cache_path, "wb") as fh:
                pickle.dump(matrix, fh)
            logger.info(f"Saved pickled matrix")


def run_single_conversion(conversion, config, scan_params, frame_params, type, conversion_config):
    # conversion_config is the resolved per-call mapping for `type` - for a
    # profile type configured as a list of ranges, the caller picks one
    # variant out of that list; it is not looked up from `config` here.
    h5_group = conversion_config.get('entry', 'entry')

    kwargs = dict(
        return_result=False,
        plot_result=False,
        save_result=True,
        path_to_save=scan_params["output_filename"],
        overwrite_file=frame_params['overwrite_file'],
        h5_group=h5_group,
        save_fig=frame_params['save_fig'],
        path_to_save_fig=frame_params['path_to_save_fig'].replace('.png', f'_{h5_group}.png'),
        smpl_metadata=frame_params['smpl_metadata'],
        exp_metadata=frame_params['exp_metadata'],
    )
    if 'profile' not in type:
        # profile functions don't accept clims
        kwargs['clims'] = config['MLGID'].get('visualization', {}).get('clims')

    # forward whatever range/dq/dang params are defined for this conversion
    # type (they differ per type, e.g. q_xy_range/q_z_range/dq for det2q_gid,
    # radial_range/azim_profile/dq/dang for radial_profile_gid, q_x_range for
    # plain det2q) - skip 'run'/'entry' (not pygid params) and unset (null) ones
    for key, value in conversion_config.items():
        if key not in ('run', 'entry') and value is not None:
            kwargs[key] = value

    conversion_func = getattr(conversion, type)
    conversion_func(**kwargs)
    frame_params['overwrite_file'] = False

def _drop_none(mapping):
    """Drop None-valued keys before handing a dict to pygid's HDF5 writers -
    h5py's create_dataset(data=None) raises (no data/shape/dtype), so an
    unset metadata field (e.g. DOI: null) would otherwise crash postprocessing.
    """
    return {key: value for key, value in mapping.items() if value is not None}

def postprocessing(config, scan_params):
    output_filename = scan_params['output_filename']
    nexus = pygid.NexusFile(output_filename)

    if config['MLGID']['metadata'].get('user_info') is not None:
        for user in config['MLGID']['metadata']['user_info']:
            nexus.set_user_info(
                _drop_none(user)
            )
    if config['MLGID']['metadata'].get('beamtime_info') is not None:
        nexus.set_beamtime_info(
            _drop_none(config['MLGID']['metadata']['beamtime_info'])
        )
    if config['MLGID']['metadata'].get('techniques_information') is not None:
        nexus.set_techniques_info(
            config['MLGID']['metadata']['techniques_information']
        )

    finalize_peak_tracking(config, scan_params)

