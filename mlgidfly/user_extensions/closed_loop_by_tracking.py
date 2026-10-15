import logging

logger = logging.getLogger("mlgidfly.user_extensions.closed_loop_by_tracking")

MIN_MATCHED_PEAKS = 2
MIN_FRAMES = 10

# ANSI colors -- best-effort: only renders if whatever's reading the log
# (terminal, `celery worker` console, etc.) honors escape codes. Falls back
# to plain readable text (with the raw codes) otherwise.
_GREEN = "\033[92m"
_RED = "\033[91m"
_RESET = "\033[0m"


def check_return(config, scan_params, frame_idx):
    """Live, per-frame check on the tracking state _track_peaks is building
    up.

    Found: a CIF structure matched by at least MIN_MATCHED_PEAKS distinct
    peak instances, across more than MIN_FRAMES distinct frames (total over
    the scan so far, not consecutive). Announced once; a no-op afterward
    until it disappears (see below).

    Disappeared: a previously-found CIF that hasn't matched any new peak in
    the last MIN_FRAMES frames *in a row* (consecutive, unlike the found
    check). Its evidence (matched-peak count/frame set) resets on
    disappearance, so a later reappearance has to re-earn the found bar
    rather than instantly re-triggering on the next stray match.

    Only scans the peaks added since the last call (via a watermark kept in
    scan_params['peak_tracking']), not the whole scan's matches every frame.
    """
    peak_tracking_config = config['MLGID'].get('peak_tracking', {})
    if not peak_tracking_config.get('run', False):
        return

    state = scan_params.get('peak_tracking')
    if state is None:
        return

    closed_loop = state.setdefault('_closed_loop', {
        'watermark': 0,
        'counts': {},      # CIF -> matched peak instance count so far
        'frames': {},      # CIF -> set of distinct frame numbers seen in
        'last_frame': {},  # CIF -> most recent frame it was matched in
        'announced': set(),
    })

    frame_num = state['frame_num']
    matches = state['matches']
    n = state['n']

    for idx in range(closed_loop['watermark'], n):
        for cif, h, k, l, prob in matches.get(idx, ()):
            f = int(frame_num[idx])
            closed_loop['counts'][cif] = closed_loop['counts'].get(cif, 0) + 1
            closed_loop['frames'].setdefault(cif, set()).add(f)
            closed_loop['last_frame'][cif] = max(closed_loop['last_frame'].get(cif, f), f)
    closed_loop['watermark'] = n

    for cif, count in closed_loop['counts'].items():
        if cif in closed_loop['announced']:
            continue
        n_frames = len(closed_loop['frames'][cif])
        if count >= MIN_MATCHED_PEAKS and n_frames > MIN_FRAMES:
            closed_loop['announced'].add(cif)
            _announce_found(cif, count, n_frames)

    for cif in list(closed_loop['announced']):
        gap = frame_idx - closed_loop['last_frame'].get(cif, frame_idx)
        if gap >= MIN_FRAMES:
            closed_loop['announced'].discard(cif)
            _announce_disappeared(cif, closed_loop['counts'][cif], gap)
            closed_loop['counts'][cif] = 0
            closed_loop['frames'][cif] = set()


def _announce_found(cif, n_peaks, n_frames):
    banner = (
        _GREEN + "\n" + "#" * 70 +
        f"\n#  NEW STRUCTURE FOUND: CIF = {cif}\n"
        f"#  matched peaks: {n_peaks}, frames seen: {n_frames}\n"
        + "#" * 70 + _RESET + "\n"
    )
    logger.warning(banner)


def _announce_disappeared(cif, n_peaks, gap_frames):
    banner = (
        _RED + "\n" + "#" * 70 +
        f"\n#  STRUCTURE DISAPPEARED: CIF = {cif}\n"
        f"#  matched peaks before loss: {n_peaks}, absent for {gap_frames} frames in a row\n"
        + "#" * 70 + _RESET + "\n"
    )
    logger.warning(banner)
