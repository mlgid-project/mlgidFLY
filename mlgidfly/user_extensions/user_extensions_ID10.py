import logging
import time
import os
import h5py
from typing import Iterator
from silx.utils.retry import RetryError
from .user_extensions_P08 import check_if_file_exists

logger = logging.getLogger("mlgidfly.user_extensions")

def iter_bliss_scan_data_ID10(*args, **kwargs) -> Iterator[dict]:
    """Iterate over the data from one Bliss scan. The counters are assumed to have
    many data values as scan points.

    Called as reader(filename, scan_nb, lima_names=..., counter_names=...,
    retry_timeout=..., retry_period=...) - see data_iterator._iter_data.

    :param str filename: the Bliss dataset filename
    :param Integral scan_nb: the scan number in the dataset
    :param list lima_names: names of lima detectors (only the first is read)
    :param list counter_names: names of non-lima detectors (you need to provide at least one)
    :param Number retry_timeout: timeout when it cannot access the data for `retry_timeout` seconds
    :param Number retry_period: interval in seconds between data access retries
    :yields dict: data
    """
    filename, scan_nb = args
    lima_names = kwargs["lima_names"]
    counter_names = kwargs.get("counter_names", [])
    retry_timeout = kwargs["retry_timeout"]
    retry_period = kwargs["retry_period"]

    check_if_file_exists(filename, interval=retry_period, total_wait_time=retry_timeout)
    lima_name = lima_names[0]

    with h5py.File(filename, locking=False) as root:
        scan = root[f'{scan_nb}.1']['instrument'][lima_name]['data']
        # logger.info("Found images: %s", len(scan))
        for image in scan:
            yield {lima_name: image}


def get_angle_of_incidence_ID10(input_filename, scan_nb, motor_path, frame_idx):
    motor_path = motor_path.lstrip('/')
    try:
        with h5py.File(input_filename, mode="r", locking=False) as hf:
            dset = hf[f'{scan_nb}.1'][motor_path]
            try:
                if dset.ndim == 0:
                    return dset[()]
                else:
                    return dset[frame_idx]
            except Exception as ex:
                raise RetryError from ex
    except Exception:
        return 0


def _get_motor_value_ID10(input_filename, scan_nb, frame_idx, motor_name):
    motor_name = motor_name.lstrip('/')
    with h5py.File(input_filename, mode="r", locking=False) as hf:
        scan_group = hf[f'{scan_nb}.1']
        if motor_name in scan_group:
            dset = scan_group[motor_name]
            if dset.ndim == 0:
                return dset[()]
            return dset[frame_idx]
        raise KeyError(f"{motor_name!r} not found in scan {scan_nb} of {input_filename!r}")


def read_exp_params_ID10(input_filename, scan_nb, frame_idx, motor_dict):
    def _safe_get_motor(input_filename, key, default):
        try:
            data =  _get_motor_value_ID10(input_filename, scan_nb, frame_idx, key)
            if isinstance(data, bytes):
                data = data.decode()
            return data
        except Exception:
            return default
    exp_params = {}
    for key, value in motor_dict.items():
        exp_params[key] = _safe_get_motor(input_filename, value, default=0)
    return exp_params
