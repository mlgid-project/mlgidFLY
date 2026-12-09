"""Readers for the Xeuss 2.0 (Uni Tuebingen) BLISS data files.

Layout (BLISS NeXus writer, one file per dataset, scans "<scan_nb>.1"):
    instrument/positioners_start/<motor>   scalar, motor position at the scan start (always there)
    measurement/<motor>                    one value per point, only for motors moved by the scan
The detector image (pilatus_saxs, camserver, no Lima) is the counter "saxs_image" - ewoksdata only
matches EWOKS.lima_name against Lima image streams, so a plain counter image needs the memory-mode
reader swapped out: set EWOKS.lima_name: "saxs_image" and
EWOKS.memory_reader_function: "mlgidfly.user_extensions.iter_bliss_scan_data_from_memory_Xeuss".

The incidence angle is the bare motor position (om); the user sets om = 0 at the alignment
(surface parallel to the beam), so om is the incidence angle directly.
"""
import logging
import time

import h5py

from ewoksdata.data.blissdata import iter_bliss_scan_data_from_memory

logger = logging.getLogger("mlgidfly.user_extensions")

AOI_TIMEOUT = 60  # s to wait for the file / scan / point to be written
AOI_PERIOD = 0.5  # s between tries


def iter_bliss_scan_data_from_memory_Xeuss(scan_key, lima_names=None, counter_names=None, **kwargs):
    """Like ewoksdata.data.blissdata.iter_bliss_scan_data_from_memory, but for a detector image
    that is a plain 2D counter stream (e.g. a Pilatus read through camserver without Lima), not a
    Lima image. ewoksdata's memory reader only matches lima_names against Lima streams, so such an
    image has to be asked for as a counter instead - this moves whatever name(s) mlgidfly passed as
    lima_names into counter_names before delegating to the real reader.

    Called as reader(scan_key, lima_names=[...], counter_names=[...], retry_timeout=...,
    retry_period=...) (EWOKS.memory_reader_function).
    """
    lima_names = lima_names or []
    counter_names = counter_names or []
    yield from iter_bliss_scan_data_from_memory(
        scan_key, lima_names=[], counter_names=counter_names + lima_names, **kwargs
    )


def _motor_name(motor_path):
    """'om', '/instrument/positioners/om' or 'measurement/om' -> 'om'."""
    return str(motor_path).rstrip("/").split("/")[-1]


def _read_motor(input_filename, scan_nb, name, frame_idx):
    """Position of motor `name` at point frame_idx, or None if not (yet) in the file."""
    try:
        with h5py.File(input_filename, mode="r", locking=False) as hf:
            scan = hf.get(f"{scan_nb}.1")
            if scan is None:
                return None
            moved = scan.get(f"measurement/{name}")
            if moved is not None:  # scanned motor: one value per point
                if moved.ndim == 0:
                    return float(moved[()])
                if frame_idx < moved.shape[0]:
                    return float(moved[frame_idx])
                return None  # this point is not written yet
            start = scan.get(f"instrument/positioners_start/{name}")
            if start is not None:  # motor not moved by the scan
                return float(start[()] if start.ndim == 0 else start[0])
            return None
    except OSError:  # file not there yet / being created
        return None


def get_angle_of_incidence_Xeuss(input_filename, scan_nb, motor_path, frame_idx):
    """Incidence angle = bare motor position (default om) for frame frame_idx.

    Called as reader(input_filename, scan_nb, motor_path, frame_idx) (MLGID.pygid.
    angle_of_incidence_reader). motor_path may be the motor name ("om") or an HDF5 path ending
    in it. Waits up to AOI_TIMEOUT s for the value to appear in the file (live processing), then
    raises: a wrong (0) incidence angle must not be used silently.
    """
    name = _motor_name(motor_path)
    t0 = time.time()
    while True:
        value = _read_motor(input_filename, scan_nb, name, frame_idx)
        if value is not None:
            return value
        if time.time() - t0 > AOI_TIMEOUT:
            raise RuntimeError(
                f"incidence angle: motor {name!r} for point {frame_idx} of scan {scan_nb} "
                f"not found in {input_filename} after {AOI_TIMEOUT} s"
            )
        time.sleep(AOI_PERIOD)
