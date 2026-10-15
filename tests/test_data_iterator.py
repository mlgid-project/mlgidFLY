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
