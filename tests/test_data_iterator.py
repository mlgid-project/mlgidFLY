import pytest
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
