from mlgidbase import mlgidBASE
import mlgidbase.main as _mlgidbase_main
from mlgidbase.pygid_functions import save_tracked_peaks
from mlgidbase.peak_operations import _iou_edges_blocked, build_tracked_peaks_dtype
import logging
from mlgiddetect.configuration import Config
from collections import Counter
from datetime import datetime
import yaml
import json
import threading
import numpy as np

_SAVE_LOCK = threading.Lock()
logger = logging.getLogger("mlgidfly.mlgidBASE_utils")

# mlgidbase.main imports det2pol_gid_pygid/det2q_gid_pygid by name, so patching
# mlgidbase.main's own attribute (not pygid_functions) is what actually takes
# effect.
#
# conversion.matrix[0] (the shared pygid CoordMaps) is mutable state that
# conversions.det2pol_gid and the radial_profile_gid/azim_profile_gid
# profiles (via Conversion._get_polar_data, which also calls det2pol_gid)
# write their own dq/dang/radial_range/angular_range/q_gid_pol/ang_gid_pol
# onto - and it can also be a matrix unpickled from mlgidfly's on-disk cache
# (pygid_utils.py), carrying over whatever the last conversion to run
# before it was pickled left behind. mlgidbase's own calc_dq_dang derives
# dq from matrix.radial_range, so it is not safe to use here either - it
# would inherit the very same drift (e.g. a narrow azim_profile_gid range
# left on the matrix) instead of detection's own fixed grid.
#
# Detection's target is instead derived from matrix.q_xy_range/q_z_range -
# the original det2q_gid geometry extent (see pygid_utils.get_pygidCoordMaps),
# which no det2pol_gid-family call ever touches - and reused only when
# dq/dang AND both ranges already match it exactly; otherwise all four are
# passed explicitly, which makes pygid recompute and overwrite the matrix
# with detection's own grid regardless of what last ran before it.
def _detection_polar_grid_target(conversion):
    matrix = conversion.matrix[0]
    q_xy_range = matrix.q_xy_range
    q_z_range = matrix.q_z_range
    if q_xy_range is not None and q_z_range is not None:
        radial_range = (0, float(np.sqrt(q_xy_range[-1] ** 2 + q_z_range[-1] ** 2)))
    else:
        radial_range = matrix.radial_range
    angular_range = (0, 90)
    q = np.linspace(0, radial_range[-1], 1025)
    ang = np.linspace(angular_range[0], angular_range[-1], 513)
    return radial_range, angular_range, q[1] - q[0], ang[1] - ang[0]


def _det2pol_gid_pygid(conversion):
    matrix = conversion.matrix[0]
    radial_range, angular_range, dq, dang = _detection_polar_grid_target(conversion)
    already_cached = (
        hasattr(matrix, "ang_gid_pol") and hasattr(matrix, "q_gid_pol")
        and matrix.dq == dq and matrix.dang == dang
        and tuple(matrix.radial_range) == tuple(radial_range)
        and tuple(matrix.angular_range) == tuple(angular_range)
    )
    if already_cached:
        return conversion.det2pol_gid(plot_result=False, return_result=True,
                                      save_result=False, dq=None, dang=None)
    return conversion.det2pol_gid(plot_result=False, return_result=True,
                                  save_result=False, radial_range=radial_range,
                                  angular_range=angular_range, dq=dq, dang=dang)

# matrix.dq is the SAME shared field det2pol_gid/the profiles write their
# own step to (pygid's _calc_recip_giwaxs_ and _calc_pol_giwaxs_ both read/
# write plain self.dq) - so by the time this runs (after det2pol_gid_pygid,
# in mlgidbase.main._initialize_source), matrix.dq can already be
# detection's polar step, not det2q_gid's own. mlgidbase passes `dq` as
# whatever matrix.dq happened to be *before* that polar call ran, which is
# no more reliable (e.g. a previous frame can leave a profile's dq there).
# pygid_utils.get_pygidCoordMaps stashes det2q_gid's true configured dq as
# _mlgidfly_det2q_dq - a plain attribute pygid itself never reads or
# writes, so (unlike matrix.dq) it survives every conversion in between
# and every pickle round-trip unchanged. q_xy_range/q_z_range are likewise
# read straight from the matrix: no det2pol_gid-family call ever touches
# them (see _detection_polar_grid_target above), so there is nothing to
# compare them against - only dq needs the explicit check.
def _det2q_gid_pygid(conversion, dq):
    matrix = conversion.matrix[0]
    q_xy_range = matrix.q_xy_range
    q_z_range = matrix.q_z_range
    target_dq = getattr(matrix, "_mlgidfly_det2q_dq", None)
    if target_dq is None:
        # No stashed value (matrix not built via get_pygidCoordMaps) - fall
        # back to whatever mlgidbase passed in.
        target_dq = dq
    if hasattr(matrix, "q_xy") and hasattr(matrix, "q_z") and matrix.dq == target_dq:
        return conversion.det2q_gid(plot_result=False, return_result=False,
                                    save_result=False, dq=None)
    return conversion.det2q_gid(plot_result=False, return_result=False,
                                save_result=False, q_xy_range=q_xy_range,
                                q_z_range=q_z_range, dq=target_dq)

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
    # 'imp_detect' not in scan_params on a later frame means frame 0 raised
    # before setting it (its caller in run_pipeline already caught the
    # exception and logged it) - retry frame 0's own setup here instead of
    # falling into the `else` branch below, which would KeyError on
    # scan_params['config_detect']/['imp_detect'] and mask the real error
    # behind a confusing new one, every frame for the rest of the scan.
    if frame_params['frame_idx'] == 0 or 'imp_detect' not in scan_params:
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
        except MemoryError:
            # Out of memory must stop the job, not be logged and carried on with
            # frame after frame on a worker that is already exhausted.
            raise
        except Exception:
            logger.exception("Detection has failed for frame %s", frame_params.get('frame_idx'))
            analysis.img_container_detect_list = []
    else:
        analysis.img_container_detect_list = []
    # pygidFIT
    if config_mlgid.get('pygidFIT', {}).get('run', False):
        try:
            _run_fitting(analysis, config_mlgid['pygidFIT'])
        except MemoryError:
            raise
        except Exception:
            logger.exception("Fitting has failed for frame %s", frame_params.get('frame_idx'))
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

    #peak tracking
    if config_mlgid.get('peak_tracking', {}).get('run', False):
        _track_peaks(analysis, config_mlgid['peak_tracking'], scan_params, frame_params)

_PEAK_TRACKING_FIELDS = ('q_xy', 'q_z', 'radius', 'angle', 'amplitude', 'is_ring')


def _new_peak_tracking_state(capacity=256):
    """Growable, flat-array store for live peak tracking across a scan's
    frames. One row per fitted peak, appended frame by frame -- same fields
    mlgidbase's batch _compute_peak_tracks concatenates at scan end, just
    built incrementally. `parent`/`rank` is the union-find over peak index:
    a track is whichever peaks share a root, merged in as edges arrive."""
    state = {
        'n': 0,
        'window_start': 0,
        'boxes': np.empty((capacity, 4), dtype=np.float64),
        'frame_num': np.empty(capacity, dtype=np.int64),
        'local_id': np.empty(capacity, dtype=np.int64),
        'parent': np.empty(capacity, dtype=np.int64),
        'rank': np.zeros(capacity, dtype=np.int64),
        'matches': {},  # global peak index -> [(CIF, h, k, l, probability), ...]
    }
    for field in _PEAK_TRACKING_FIELDS:
        dtype = bool if field == 'is_ring' else np.float64
        state[field] = np.empty(capacity, dtype=dtype)
    return state


def _peak_tracking_ensure_capacity(state, extra):
    capacity = len(state['frame_num'])
    needed = state['n'] + extra
    if needed <= capacity:
        return
    new_capacity = max(capacity * 2, needed)
    for key, arr in state.items():
        if not isinstance(arr, np.ndarray):
            continue
        new_shape = (new_capacity, arr.shape[1]) if arr.ndim == 2 else (new_capacity,)
        new_arr = np.empty(new_shape, dtype=arr.dtype)
        new_arr[:capacity] = arr
        if key == 'rank':
            new_arr[capacity:] = 0
        state[key] = new_arr


def _dsu_find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def _dsu_union(parent, rank, a, b):
    ra, rb = _dsu_find(parent, a), _dsu_find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]:
        rank[ra] += 1


def _track_peaks(analysis, peak_tracking_config, scan_params, frame_params):
    logger.info("Run peak tracking")
    frame_idx = frame_params['frame_idx']

    img_container_fit = analysis.img_container_fit_list[0] if analysis.img_container_fit_list else None
    n_new = len(img_container_fit.radius) if img_container_fit is not None else 0
    if n_new == 0:
        return

    state = scan_params.get('peak_tracking')
    if state is None:
        state = _new_peak_tracking_state()
        scan_params['peak_tracking'] = state

    threshold = peak_tracking_config.get('threshold', 0.5)
    window_size = peak_tracking_config.get('window_size', 5)

    angle = img_container_fit.angle
    angle_width = np.where(np.isinf(img_container_fit.angle_width), 45, img_container_fit.angle_width)
    radius = img_container_fit.radius
    radius_width = img_container_fit.radius_width

    start = state['n']
    _peak_tracking_ensure_capacity(state, n_new)
    end = start + n_new

    state['boxes'][start:end] = np.column_stack((
        angle - angle_width / 2,
        radius - radius_width / 2,
        angle + angle_width / 2,
        radius + radius_width / 2,
    ))
    state['frame_num'][start:end] = frame_idx
    state['local_id'][start:end] = np.arange(n_new)
    state['q_z'][start:end] = img_container_fit.qzqxyboxes[0]
    state['q_xy'][start:end] = img_container_fit.qzqxyboxes[1]
    state['radius'][start:end] = radius
    state['angle'][start:end] = angle
    state['amplitude'][start:end] = img_container_fit.amplitude
    state['is_ring'][start:end] = img_container_fit.is_ring
    state['parent'][start:end] = np.arange(start, end)  # each new peak starts as its own track
    state['rank'][start:end] = 0
    state['n'] = end

    # Peaks older than window_size frames stop being compared against, but
    # stay in the arrays above -- they're still part of their track's trace.
    # window_size=None means no limit (compare against everything so far).
    frame_num = state['frame_num']
    window_start = state['window_start']
    if window_size is not None:
        while window_start < start and frame_num[window_start] < frame_idx - window_size:
            window_start += 1
        state['window_start'] = window_start

    candidate_boxes = state['boxes'][window_start:end]
    candidate_frames = state['frame_num'][window_start:end]
    edges_i, edges_j = _iou_edges_blocked(candidate_boxes, threshold, candidate_frames, window_size)
    for i, j in zip(edges_i, edges_j):
        _dsu_union(state['parent'], state['rank'], window_start + int(i), window_start + int(j))

    container_match = analysis.container_match_list[0] if analysis.container_match_list else None
    if container_match is not None:
        for results_array in container_match.results_arrays:
            for row in results_array:
                cif = row['CIF'].decode() if isinstance(row['CIF'], bytes) else row['CIF']
                info = (cif, int(row['h']), int(row['k']), int(row['l']), float(row['probability']))
                for local_id in row['peak_list']:
                    state['matches'].setdefault(start + int(local_id), []).append(info)


def finalize_peak_tracking(config, scan_params):
    """End-of-scan step: turn the live union-find state built up by
    _track_peaks into the same tracked-peaks table/format mlgidbase's
    from-file track_peaks() produces, and save it into the already-written
    output file via mlgidbase's own save_tracked_peaks."""
    peak_tracking_config = config['MLGID'].get('peak_tracking', {})
    if not peak_tracking_config.get('run', False):
        return

    state = scan_params.get('peak_tracking')
    if state is None or state['n'] == 0:
        logger.info("No peaks were tracked this scan.")
        return

    n = state['n']
    parent = state['parent'][:n]
    roots = np.array([_dsu_find(parent, i) for i in range(n)])

    order = np.argsort(roots, kind='stable')
    boundaries = np.flatnonzero(np.diff(roots[order])) + 1
    length = peak_tracking_config.get('length', 10)
    components = [g.tolist() for g in np.split(order, boundaries) if g.size > length]

    if not components:
        logger.info("No peak tracks survived length=%d", length)
        return

    entry = resolve_detect_h5_group(config['MLGID'])
    output_filename = scan_params['output_filename']

    frame_num = state['frame_num']
    local_id = state['local_id']
    matches = state['matches']

    # frame_list/peak_list are variable-length per track (not one column
    # per frame): a fixed column per frame hits HDF5's 64KB object-header
    # limit past ~1000 frames, which a live/fly scan can easily reach.
    tracked_peaks_dtype = build_tracked_peaks_dtype()
    tracked_peaks = np.empty(len(components), dtype=tracked_peaks_dtype)
    for track_id in range(len(components)):
        tracked_peaks['frame_list'][track_id] = np.empty(0, dtype=np.int32)
        tracked_peaks['peak_list'][track_id] = np.empty(0, dtype=np.int32)
    tracked_peaks['h'] = np.nan
    tracked_peaks['k'] = np.nan
    tracked_peaks['l'] = np.nan

    for track_id, members in enumerate(components):
        tracked_peaks['id'][track_id] = track_id
        tracked_peaks['CIF'][track_id] = b"unmatched"

        frames_list, peak_list_list = [], []
        votes, max_prob = Counter(), {}
        for member in members:
            frame = int(frame_num[member])
            lid = int(local_id[member])
            frames_list.append(frame)
            peak_list_list.append(lid)
            for cif, h, k, l, prob in matches.get(member, []):
                key = (cif, h, k, l)
                votes[key] += 1
                max_prob[key] = max(prob, max_prob.get(key, -1.0))

        tracked_peaks['frame_list'][track_id] = np.asarray(frames_list, dtype=np.int32)
        tracked_peaks['peak_list'][track_id] = np.asarray(peak_list_list, dtype=np.int32)

        if votes:
            cif, h, k, l = max(votes, key=lambda key: (votes[key], max_prob[key]))
            tracked_peaks['CIF'][track_id] = cif
            tracked_peaks['h'][track_id] = h
            tracked_peaks['k'][track_id] = k
            tracked_peaks['l'][track_id] = l

    metadata = {
        'program': 'mlgidfly',
        'date': datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f'),
        'threshold': peak_tracking_config.get('threshold', 0.5),
        'length': length,
        'window_size': peak_tracking_config.get('window_size', 5),
    }
    save_tracked_peaks(output_filename, entry, tracked_peaks, metadata=metadata)
    logger.info("Saved %d peak tracks", len(components))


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
    except Exception as e:
        raise ValueError("Detection failed. Couldn't load the model.") from e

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


def resolve_detect_h5_group(config_mlgid):
    """HDF5 group name for the q-space image written by the detection
    pipeline (run_pipeline/_save_result) and for peak tracking
    (finalize_peak_tracking) - the same image conversions.det2q_gid would
    write under its own `entry` if mlgidDETECT were off.

    Fallback order: MLGID.pygid.conversions.det2q_gid.entry (the name this
    image is already configured under) -> MLGID.pygid.entry (the ESRF ID10
    Dec 2026 beamtime workaround, kept for configs that already set it) ->
    "entry". One helper for both call sites so they can't drift apart on
    which group a detect-pipeline run actually writes to.
    """
    det2q_gid_cfg = config_mlgid.get('pygid', {}).get('conversions', {}).get('det2q_gid')
    if isinstance(det2q_gid_cfg, dict) and det2q_gid_cfg.get('entry'):
        return det2q_gid_cfg['entry']
    return config_mlgid.get('pygid', {}).get('entry', 'entry')


def _save_result(analysis, config_mlgid, scan_params, frame_params):
    with _SAVE_LOCK:
        analysis.save_result(
            path_to_save=scan_params["output_filename"],
            overwrite_file=frame_params['overwrite_file'],
            h5_group=resolve_detect_h5_group(config_mlgid),
            smpl_metadata=frame_params['smpl_metadata'],
            exp_metadata=frame_params['exp_metadata'],
            save_polar=config_mlgid['mlgidDETECT'].get("save_polar", True),
            h5_group_polar=config_mlgid['mlgidDETECT'].get("entry_polar", "entry_polar"),
        )
    frame_params['overwrite_file'] = False


def _plot_result(analysis, config_visualization, scan_params, frame_params):
    if frame_params['frame_idx'] % config_visualization['png_every_n_frames'] != 0:
        return

    # mlgidbase saves the figure but never closes it, and pyplot keeps every
    # open figure alive. A long-lived Celery worker plotting a detector image
    # every few frames then grows until the machine runs out of memory -
    # close whatever this call opened, even if plotting fails halfway.
    import matplotlib.pyplot as plt

    open_before = set(plt.get_fignums())
    try:
        _plot_analysis_results(analysis, config_visualization, frame_params)
    finally:
        for num in set(plt.get_fignums()) - open_before:
            plt.close(num)


def _plot_analysis_results(analysis, config_visualization, frame_params):
    analysis.plot_analysis_results(
        # mlgidbase.check_valid_data does e.g. detected_params.get('plot', True) -
        # {} rather than None, so an unconfigured plot type doesn't crash it.
        detected_params=config_visualization.get("detected_params") or {},
        fitted_params=config_visualization.get("fitted_params") or {},
        matched_params=config_visualization.get("matched_params") or {},
        frame_num=None, entry=None,
        plot_result=False,
        clims=config_visualization.get('clims', None),
        xlim=config_visualization.get('xlim', (None, None)),
        ylim=config_visualization.get('ylim', (None, None)),
        save_fig=True, path_to_save_fig=frame_params['path_to_save_fig'])
