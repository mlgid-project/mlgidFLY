from mlgidbase import mlgidBASE
import mlgidbase.main as _mlgidbase_main
from mlgidbase.pygid_functions import det2pol_gid_pygid as _orig_det2pol_gid_pygid
from mlgidbase.pygid_functions import det2q_gid_pygid as _orig_det2q_gid_pygid
import logging
from mlgiddetect.configuration import Config
import yaml
import json
import threading

_SAVE_LOCK = threading.Lock()
logger = logging.getLogger("mlgidfly.mlgidBASE_utils")

# mlgidbase.main imports det2pol_gid_pygid/det2q_gid_pygid by name, so patching
# mlgidbase.main's own attribute (not pygid_functions) is what actually takes
# effect. If the matrix already has a previous result, call with dq=None/
# dang=None instead of recomputing one, so pygid's own recalc check finds
# nothing changed and skips the (expensive) recompute.
def _det2pol_gid_pygid(conversion):
    matrix = conversion.matrix[0]
    if hasattr(matrix, "ang_gid_pol") and hasattr(matrix, "q_gid_pol"):
        return conversion.det2pol_gid(plot_result=False, return_result=True,
                                      save_result=False, dq=None, dang=None)
    return _orig_det2pol_gid_pygid(conversion)

def _det2q_gid_pygid(conversion, dq):
    matrix = conversion.matrix[0]
    if hasattr(matrix, "q_xy") and hasattr(matrix, "q_z"):
        return conversion.det2q_gid(plot_result=False, return_result=False,
                                    save_result=False, dq=None)
    return _orig_det2q_gid_pygid(conversion, dq)

_mlgidbase_main.det2pol_gid_pygid = _det2pol_gid_pygid
_mlgidbase_main.det2q_gid_pygid = _det2q_gid_pygid

_INFERENCE_CACHE = {}
_INFERENCE_CACHE_LOCK = threading.Lock()


def _detect_config_cache_key(config_dict):
    return json.dumps(config_dict, sort_keys=True, default=str)

def _deep_update(base, overrides):
    """Merge `overrides` into `base` in place without wiping sibling keys."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base

def _run_detection_no_cache(analysis, mlgiddetect_config, scan_params, frame_params):
    logger.info("Run detection")
    if frame_params['frame_idx']==0:
        if mlgiddetect_config.get('config_file') is not None:
            with open(mlgiddetect_config.get('config_file') , 'r', encoding='utf-8') as file:
                config_dict = yaml.safe_load(file)
            if mlgiddetect_config.get('config_dict') is not None:
                _deep_update(config_dict, mlgiddetect_config.get('config_dict'))
        else:
            config_dict = mlgiddetect_config.get('config_dict')
        analysis.run_detection(config_detect=config_dict)
        scan_params['config_detect'] = analysis.config_detect
        scan_params['imp_detect'] = analysis.imp_detect
    else:
        analysis.config_detect = scan_params['config_detect']
        analysis.imp_detect = scan_params['imp_detect']
        analysis.run_detection()

def _run_detection(analysis, mlgiddetect_config, scan_params, frame_params):
    logger.info("Run detection")
    if frame_params['frame_idx']==0:
        if mlgiddetect_config.get('config_file') is not None:
            with open(mlgiddetect_config.get('config_file') , 'r', encoding='utf-8') as file:
                config_dict = yaml.safe_load(file)
            if mlgiddetect_config.get('config_dict') is not None:
                _deep_update(config_dict, mlgiddetect_config.get('config_dict'))
        else:
            config_dict = mlgiddetect_config.get('config_dict')

        cache_key = _detect_config_cache_key(config_dict)
        with _INFERENCE_CACHE_LOCK:
            cached = _INFERENCE_CACHE.get(cache_key)

        if cached is not None:
            logger.info("Reusing cached detection model (no GPU reload)")
            analysis.config_detect, analysis.imp_detect = cached
            analysis.run_detection()
        else:
            analysis.run_detection(config_detect=config_dict)
            with _INFERENCE_CACHE_LOCK:
                _INFERENCE_CACHE[cache_key] = (analysis.config_detect, analysis.imp_detect)

        scan_params['config_detect'] = analysis.config_detect
        scan_params['imp_detect'] = analysis.imp_detect
    else:
        analysis.config_detect = scan_params['config_detect']
        analysis.imp_detect = scan_params['imp_detect']
        analysis.run_detection()


def _run_fitting(analysis, pygidfit_config):
    logger.info("Run fitting")
    analysis.run_fitting(
        crit_angle=pygidfit_config.get('crit_angle', 0),
        clustering_distance_peaks=pygidfit_config.get('clustering_distance_peaks', 10),
        clustering_distance_rings=pygidfit_config.get('clustering_distance_rings', 10),
        clustering_extend=pygidfit_config.get('clustering_extend', 2),
    )

def _run_matching(analysis, mlgidmatch_config, scan_params, frame_params):
    logger.info("Run matching")
    if frame_params['frame_idx'] == 0:
        analysis.cif_prepr = mlgidmatch_config.get('prepr_cifs_file')
        analysis.match_class = mlgidmatch_config.get('match_class', None)
    else:
        analysis.cif_prepr = scan_params['cif_prepr']
        analysis.match_class = scan_params['match_class']

    for peaks_type, threshold in zip(mlgidmatch_config.get('peaks_type', ["rings", "segments"]),
                               mlgidmatch_config.get('threshold', [0.8, 0.5])):
        analysis.run_matching(
            threshold=threshold,
            peaks_type=peaks_type,
        )
    scan_params['cif_prepr'] = analysis.cif_prepr
    scan_params['match_class'] = analysis.match_class

def run_pipeline(conversion, config_mlgid, scan_params, frame_params):
    analysis = mlgidBASE(pygid_conversion=conversion)
    analysis.plot_params = conversion.plot_params
    if scan_params.get('config_detect') is None:
        scan_params['config_detect'] = config_mlgid['mlgidDETECT'].get('config')
    # mlgidDETECT
    if config_mlgid.get('mlgidDETECT', {}).get('run', False):
        try:
            _run_detection(analysis, config_mlgid['mlgidDETECT'], scan_params, frame_params)
        except:
            logger.warning("Detection has failed!")
            analysis.img_container_detect_list = []
    else:
        analysis.img_container_detect_list = []
    # pygidFIT
    if config_mlgid.get('pygidFIT', {}).get('run', False):
        try:
            _run_fitting(analysis, config_mlgid['pygidFIT'])
        except:
            logger.info("fitting has failed!")
            analysis.img_container_detect_list = []
            analysis.img_container_fit_list = []
    else:
        analysis.img_container_fit_list = []

    # mlgidMATCH
    if config_mlgid.get('mlgidMATCH', {}).get('run', False):
        _run_matching(analysis, config_mlgid['mlgidMATCH'], scan_params, frame_params)
    else:
        analysis.container_matched_list = []
    if config_mlgid.get('visualization') is not None:
        _plot_result(analysis, config_mlgid['visualization'], scan_params, frame_params)
    _save_result(analysis, config_mlgid, scan_params, frame_params)

def load_inference(analysis):
    """
    Initialize the detection inference model.

    Parameters
    ----------
    analysis : object
        Analysis object containing detection configuration.
    """
    try:
        from mlgiddetect.inference import Inference
        analysis.imp_detect = Inference(analysis.config_detect)
    except:
        raise ValueError("Detection failed. Couldn't load the model.")

def load_config(config, model_type=None):
    """
    Load and validate detection configuration.

    Parameters
    ----------
    config : str, dict, Config, or None
        Configuration file path, configuration dictionary, ``Config`` object,
        or ``None`` for the default configuration.

    Returns
    -------
    Config
        Initialized and validated configuration object.
    """
    if isinstance(config, str):
        config = Config(config)
    elif isinstance(config, dict):
        config_dict = config.copy()
        config = Config()
        for section, settings in config_dict.items():
            for key, value in settings.items():
                setattr(config, f"{section}_{key}", value)
    elif config is None:
        config = Config()
    if model_type is not None:
        config.MODEL_TYPE = model_type
    return config


def _save_result(analysis, config_mlgid, scan_params, frame_params):
    with _SAVE_LOCK:
        analysis.save_result(
            path_to_save=scan_params["output_filename"],
            overwrite_file=frame_params['overwrite_file'],
            h5_group=config_mlgid['pygid'].get('entry', 'entry'),
            smpl_metadata=frame_params['smpl_metadata'],
            exp_metadata=frame_params['exp_metadata'],
            save_polar=config_mlgid['mlgidDETECT'].get("save_polar", True),
            h5_group_polar=config_mlgid['mlgidDETECT'].get("entry_polar", "entry_polar"),
        )
    frame_params['overwrite_file'] = False


def _plot_result(analysis, config_visualization, scan_params, frame_params):
    if frame_params['frame_idx'] % config_visualization['png_every_n_frames'] != 0:
        return

    analysis.plot_analysis_results(
        detected_params=config_visualization.get("detected_params"),
        fitted_params=config_visualization.get("fitted_params"),
        matched_params=config_visualization.get("matched_params"),
        frame_num=None, entry=None,
        plot_result=False,
        clims=config_visualization.get('clims', None),
        xlim=config_visualization.get('xlim', (None, None)),
        ylim=config_visualization.get('ylim', (None, None)),
        save_fig=True, path_to_save_fig=frame_params['path_to_save_fig'])
