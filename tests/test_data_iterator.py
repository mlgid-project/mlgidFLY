import pytest
from blissdata.exceptions import ScanNotFoundError
from ewoksdata.data.bliss import iter_bliss_scan_data

from mlgidfly.data_iterator import resolve_data_reader_function


def test_resolve_data_reader_function_default_when_unset():
    assert resolve_data_reader_function(None) is iter_bliss_scan_data
    assert resolve_data_reader_function("") is iter_bliss_scan_data


def test_resolve_data_reader_function_resolves_real_dotted_path():
    reader = resolve_data_reader_function("mlgidfly.user_extensions.iter_bliss_scan_data_P08")
    from mlgidfly.user_extensions.user_extensions_P08 import iter_bliss_scan_data_P08
    assert reader is iter_bliss_scan_data_P08


def test_resolve_data_reader_function_raises_on_missing_module():
    with pytest.raises(ImportError):
        resolve_data_reader_function("mlgidfly.nonexistent_module.some_function")


def test_resolve_data_reader_function_raises_on_missing_function():
    with pytest.raises(AttributeError):
        resolve_data_reader_function("mlgidfly.user_extensions.this_function_does_not_exist")


def test_resolve_data_reader_function_rejects_bare_name():
    with pytest.raises(ValueError):
        resolve_data_reader_function("not_a_dotted_path")


def test_iter_data_memory_default_reader_unchanged(monkeypatch):
    """No memory_reader_function set: behaves exactly as before (Lima image)."""
    import mlgidfly.data_iterator as di
    calls = []

    def fake_reader(scan_key, **kwargs):
        calls.append(kwargs)
        yield {"eiger4m": 1}

    monkeypatch.setattr(di, "iter_bliss_scan_data_from_memory", fake_reader)
    assert list(di._iter_data("", 0, "eiger4m", scan_key="k")) == [{"eiger4m": 1}]
    assert calls[-1]["lima_names"] == ["eiger4m"] and calls[-1]["counter_names"] == []


def test_iter_data_memory_uses_memory_reader_function(monkeypatch):
    """memory_reader_function (EWOKS.memory_reader_function) replaces the
    default memory-mode reader entirely, e.g. for a detector image that
    isn't a Lima stream (see user_extensions_Xeuss.iter_bliss_scan_data_from_memory_Xeuss)."""
    import mlgidfly.data_iterator as di
    calls = []

    def custom_reader(scan_key, **kwargs):
        calls.append((scan_key, kwargs))
        yield {"saxs_image": 1}

    monkeypatch.setattr(di, "iter_bliss_scan_data_from_memory",
                         lambda *a, **k: (_ for _ in ()).throw(AssertionError("default reader should not be used")))
    # resolve_data_reader_function resolves "mlgidfly.user_extensions.<name>" via
    # getattr on the mlgidfly.user_extensions package - that's the `import *`
    # re-export in its __init__.py, not user_extensions_Xeuss's own namespace.
    import mlgidfly.user_extensions as uex_pkg
    monkeypatch.setattr(uex_pkg, "iter_bliss_scan_data_from_memory_Xeuss", custom_reader)
    result = list(di._iter_data(
        "", 0, "saxs_image", scan_key="k",
        memory_reader_function="mlgidfly.user_extensions.iter_bliss_scan_data_from_memory_Xeuss",
    ))
    assert result == [{"saxs_image": 1}]
    assert calls[-1][0] == "k"


def test_iter_data_falls_back_to_file_when_scan_not_found_in_memory(monkeypatch):
    """Reprocessing a finished scan long after the beamtime: the scan_key
    is still set (from the saved workflow JSON), but the scan has since
    expired from BLISS/Redis memory - ScanNotFoundError is raised
    synchronously, before any retry wait, by the real memory reader's
    first next() call. Must read from file instead of producing nothing."""
    import mlgidfly.data_iterator as di

    def fake_memory_reader(scan_key, **kwargs):
        raise ScanNotFoundError("Scan has been deleted from Redis")
        yield  # pragma: no cover - makes this a generator function

    file_calls = []

    # resolve_data_reader_function(None)'s default is bound to the real
    # iter_bliss_scan_data at data_iterator.py's own import time, so
    # monkeypatching the module-level name wouldn't reach it - patch the
    # helper that calls it instead.
    def fake_iter_data_from_file(filename, scan_nb, lima_name, retry_timeout_file, retry_period, data_reader_function):
        file_calls.append((filename, scan_nb, retry_timeout_file))
        yield {"eiger4m": "from_file"}

    monkeypatch.setattr(di, "iter_bliss_scan_data_from_memory", fake_memory_reader)
    monkeypatch.setattr(di, "_iter_data_from_file", fake_iter_data_from_file)

    result = list(di._iter_data("f.h5", 7, "eiger4m", scan_key="esrf:scan:expired",
                                retry_timeout_memory=3600, retry_timeout_file=300))

    assert result == [{"eiger4m": "from_file"}]
    assert file_calls == [("f.h5", 7, 300)]


def test_iter_data_memory_empty_scan_stays_empty_without_falling_back(monkeypatch):
    """A scan that *is* found but has no matching data at all (today's
    behaviour, unrelated to the ScanNotFoundError fallback) must still
    just produce nothing - not silently switch to reading the file."""
    import mlgidfly.data_iterator as di

    def fake_memory_reader(scan_key, **kwargs):
        return
        yield  # pragma: no cover

    file_calls = []

    def fake_iter_data_from_file(*args, **kwargs):
        file_calls.append((args, kwargs))
        yield {"eiger4m": "from_file"}

    monkeypatch.setattr(di, "iter_bliss_scan_data_from_memory", fake_memory_reader)
    monkeypatch.setattr(di, "_iter_data_from_file", fake_iter_data_from_file)

    result = list(di._iter_data("f.h5", 7, "eiger4m", scan_key="esrf:scan:live"))

    assert result == []
    assert file_calls == []


def test_iter_data_memory_normal_path_unaffected_by_the_fallback_check(monkeypatch):
    """The peek-the-first-point mechanism used to detect ScanNotFoundError
    quickly must not drop or reorder any data on the normal (scan still in
    memory) path."""
    import mlgidfly.data_iterator as di

    def fake_memory_reader(scan_key, **kwargs):
        yield {"eiger4m": 1}
        yield {"eiger4m": 2}
        yield {"eiger4m": 3}

    monkeypatch.setattr(di, "iter_bliss_scan_data_from_memory", fake_memory_reader)

    result = list(di._iter_data("f.h5", 7, "eiger4m", scan_key="esrf:scan:live"))

    assert result == [{"eiger4m": 1}, {"eiger4m": 2}, {"eiger4m": 3}]


def test_iter_bliss_scan_data_from_memory_xeuss_moves_lima_to_counter(monkeypatch):
    """The Xeuss memory reader asks for the image as a counter, not Lima,
    since ewoksdata only matches lima_names against Lima streams and the
    Xeuss Pilatus (camserver, no Lima) is a plain counter stream."""
    from mlgidfly.user_extensions.user_extensions_Xeuss import iter_bliss_scan_data_from_memory_Xeuss
    import mlgidfly.user_extensions.user_extensions_Xeuss as uex
    calls = []

    def fake_reader(scan_key, **kwargs):
        calls.append(kwargs)
        yield {"saxs_image": 1}

    monkeypatch.setattr(uex, "iter_bliss_scan_data_from_memory", fake_reader)
    result = list(iter_bliss_scan_data_from_memory_Xeuss("k", lima_names=["saxs_image"], counter_names=[]))
    assert result == [{"saxs_image": 1}]
    assert calls[-1]["lima_names"] == [] and calls[-1]["counter_names"] == ["saxs_image"]
