import importlib
import logging

from blissdata.exceptions import ScanNotFoundError
from ewoksdata.data.bliss import iter_bliss_scan_data
from ewoksdata.data.blissdata import iter_bliss_scan_data_from_memory

logger = logging.getLogger("mlgidfly.data_iterator")


def resolve_data_reader_function(dotted_path, default=iter_bliss_scan_data):
    """Resolve EWOKS.data_reader_function ("pkg.module.function") to a callable.

    Returns `default` if `dotted_path` is falsy (not set in config). Raises
    ImportError if the module can't be imported, or AttributeError if the
    function isn't found in it, when `dotted_path` is set.
    """
    if not dotted_path:
        return default

    module_path, _, func_name = dotted_path.rpartition(".")
    if not module_path:
        raise ValueError(
            f"EWOKS.data_reader_function must be 'module.path.function', got: {dotted_path!r}"
        )

    module = importlib.import_module(module_path)
    if not hasattr(module, func_name):
        raise AttributeError(
            f"EWOKS.data_reader_function: {func_name!r} not found in module {module_path!r}"
        )
    return getattr(module, func_name)


def _iter_data_from_file(filename, scan_nb, lima_name, retry_timeout_file, retry_period, data_reader_function):
    logger.info("Iterating from file")
    kwargs = dict(
        lima_names=[lima_name],
        counter_names=[],
        retry_timeout=retry_timeout_file,  # time between two Lima files + some margid
        retry_period=retry_period,
    )
    reader = resolve_data_reader_function(data_reader_function)
    yield from reader(filename, scan_nb, **kwargs)


def _iter_data(filename: str, scan_nb: int, lima_name, scan_key=None,
              retry_timeout_memory=3600,  retry_timeout_file=300, retry_period=1,
              data_reader_function=None, memory_reader_function=None):
    if scan_key:
        logger.info("Iterating from memory")
        kwargs = dict(
            lima_names=[lima_name],
            counter_names=[],  #"om"
            retry_timeout=retry_timeout_memory,  # time between two Lima images + some margid
            retry_period=retry_period,
        )
        reader = resolve_data_reader_function(
            memory_reader_function, default=iter_bliss_scan_data_from_memory
        )
        memory_iterator = reader(scan_key, **kwargs)
        try:
            first_point = next(memory_iterator)
        except StopIteration:
            return
        except ScanNotFoundError:
            # Raised synchronously, before any retry wait - the scan has
            # already expired from BLISS memory (e.g. reprocessing a
            # finished scan long after the beamtime). Fall through to the
            # file below instead of waiting out retry_timeout_memory for
            # data that will never arrive.
            logger.warning(
                "Scan %s is no longer in BLISS memory - reading scan %s of %s from file instead",
                scan_key, scan_nb, filename,
            )
        else:
            yield first_point
            yield from memory_iterator
            return

    yield from _iter_data_from_file(
        filename, scan_nb, lima_name, retry_timeout_file, retry_period, data_reader_function
    )
