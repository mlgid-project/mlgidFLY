import logging
import time
import os
import h5py
from typing import Iterator
from silx.utils.retry import RetryError


logger = logging.getLogger("mlgidfly.user_extensions")


def check_if_file_exists(filename, interval=1, total_wait_time=10):
    start_time = time.time()

    while time.time() - start_time < total_wait_time:
        if os.path.exists(filename):
            # logger.info("Nexus file found: %s", filename)
            break
        else:
            logger.debug("File not found, retrying: %s", filename)
            time.sleep(interval)
    else:
        logger.warning("File not found within the total wait time: %s", filename)
        raise FileNotFoundError(f"{filename} not found after {total_wait_time} seconds.")

def iter_bliss_scan_data_P08(*args, **kwargs) -> Iterator[dict]:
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
        scan = root['scan']['instrument'][lima_name]['data']
        # logger.info("Found images: %s", len(scan))
        for image in scan:
            yield {lima_name: image}

def get_fio_value_P08(filename, name, frame_num=0):
    with open(filename) as f:
        lines = f.readlines()

    # Parameter
    for line in lines:
        if line.startswith(f"{name} ="):
            return float(line.split("=", 1)[1])

    # Data column
    i = lines.index("%d\n") + 1
    cols = {}
    while lines[i].lstrip().startswith("Col"):
        _, n, col, *_ = lines[i].split()
        cols[col] = int(n) - 1
        i += 1
    if name not in cols:
        return None
    j = cols[name]
    while frame_num >= 0:
        s = lines[i].strip()
        if not s or s.startswith(("!", "%")):
            break
        if frame_num == 0:
            return float(s.split()[j])
        frame_num -= 1
        i += 1
    return None

def get_angle_of_incidence_P08(input_filename, scan_nb, motor_path, frame_idx):
    try:
        with h5py.File(input_filename, mode="r", locking=False) as hf:
            dset = hf[motor_path]
            try:
                if dset.ndim == 0:
                    return dset[()]
                else:
                    return dset[frame_idx]
            except Exception as ex:
                raise RetryError from ex
    except Exception:
        print('from fio')
        return get_fio_value_P08(input_filename.replace('.nxs', '.fio'), 'om', frame_idx)

# @h5py_utils.retry(retry_timeout=RETRY_TIMEOUT, retry_period=RETRY_PERIOD)
def _get_motor_value_P08(input_filename, scan_nb, frame_idx, motor_name):
    with h5py.File(input_filename, mode="r", locking=False) as hf:
        # Special case for "epoch"
        try:
            if motor_name in hf:
                dset = hf[motor_name]
                if dset.ndim == 0:
                    return dset[()]
                return dset[frame_idx]
        except Exception as ex:
            raise RetryError from ex


def read_exp_params_P08(input_filename, scan_nb, frame_idx, motor_dict):

    def _safe_get_motor(input_filename, key, default):
        try:
            data =  _get_motor_value_P08(input_filename, scan_nb, frame_idx, key)
            if isinstance(data, bytes):
                data = data.decode()
            return data
        except Exception:
            return default
    exp_params = {}
    for key, value in motor_dict.items():
        exp_params[key] = _safe_get_motor(input_filename, value, default=0)
    return exp_params

if __name__ == "__main__":
    motor_dict = {"timestamp": "/scan/data/timestamp",
                    "end_time": "/scan/end_time",
                    "start_time": "/scan/start_time"}
    data = read_exp_params_P08(r"C:\Users\Asus\mlgid\mlgidONLINE\test_dataset\RAW_DATA\jr_fa_1_a_2_00745.nxs",
                                      "scan/instrument/collection/om", 0, motor_dict)

    print(data)

