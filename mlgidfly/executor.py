import os

import logging
import warnings

from .data_iterator import _iter_data
from .mlgid_prod import run_processing, set_plot_flag, set_path_to_save_fig
from .pygid_utils import postprocessing
from .user_extensions.closed_loop_by_tracking import check_return as _check_return

logger = logging.getLogger("mlgidfly.executor")


def setup_environment():
    warnings.filterwarnings("ignore")
    for lib in ["matplotlib", "numba", "h5py", "fabio"]:
        logging.getLogger(lib).setLevel(logging.WARNING)


def _single_image_main(
    config,
    scan_params,
    frame_params,
):
    logger.info(f" {'=' * (56+len(str(frame_params['frame_idx'])))}")
    logger.info(f" {'=' * 20} Process image {frame_params['frame_idx']} {'=' * 20}")
    logger.info(f" {'=' * (56+len(str(frame_params['frame_idx'])))}")
    run_processing(config, scan_params, frame_params)


def main(
        config,
        scan_params,
):
    logger.info("Job started")
    # Unset beacon_url falls back to the worker's own environment instead of crashing.
    beacon_url = config["ENV"].get("beacon_url")
    if beacon_url:
        os.environ["BEACON_HOST"] = beacon_url
    setup_environment()

    for frame_idx, scan_point_data in enumerate(
            _iter_data(scan_params["input_filename"],
                       scan_params["scan_nb"],
                       scan_params["lima_name"],
                       scan_key=scan_params["scan_key"],
                       retry_timeout_memory=config["EWOKS"].get("retry_timeout_memory", 30),
                       retry_timeout_file=config["EWOKS"].get("retry_timeout_file", 300),
                       retry_period=config["EWOKS"].get("retry_period", 1),
                       data_reader_function=config["EWOKS"].get("data_reader_function"),
                       memory_reader_function=config["EWOKS"].get("memory_reader_function"),
                       )
    ):
        frame_params = {
            'frame_idx': frame_idx,
            'img_raw': scan_point_data[scan_params["lima_name"]],
            'overwrite_file': True if frame_idx==0 else False,
            'save_fig': set_plot_flag(config, frame_idx),
            'path_to_save_fig': set_path_to_save_fig(scan_params, frame_idx)
        }

        _single_image_main(
            config,
            scan_params,
            frame_params,
        )

        result = _check_return(config, scan_params, frame_idx)
        if result is not None:
            return result

    postprocessing(config, scan_params)
