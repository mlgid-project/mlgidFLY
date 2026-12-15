"""Tests for executor.main's scan_key override.

scan_key lives inside the saved scan_params dict, so a plain ewoks task
input named "scan_key" cannot reach it there directly - ewoks resolves a
task input to a keyword argument on main() itself (see
MethodExecutorTask.get_named_input_values, which excludes inputs that were
never provided at all). main() now accepts that as an optional override and
applies it onto scan_params, so:

    ewoks execute <file>.json -p scan_key=null
    ewoks submit  <file>.json -c queue=mlgid -p scan_key=null

both reach main(scan_key=None, ...) - ewoks' own `-p NAME=VALUE` parsing
runs the value through json.loads(), so the literal "null" arrives as
Python None, not the string "null".
"""
import mlgidfly.executor as executor


def _run_main_capturing_scan_key(monkeypatch, scan_params, **main_kwargs):
    captured = {}

    def fake_iter_data(filename, scan_nb, lima_name, scan_key=None, **kwargs):
        captured["scan_key"] = scan_key
        return iter(())  # no frames - only checking what _iter_data got called with

    monkeypatch.setattr(executor, "_iter_data", fake_iter_data)
    monkeypatch.setattr(executor, "postprocessing", lambda *a, **k: None)

    config = {"ENV": {}, "EWOKS": {}}
    executor.main(config, scan_params, **main_kwargs)
    return captured["scan_key"]


def _scan_params(scan_key="esrf:scan:old"):
    return {"scan_key": scan_key, "input_filename": "f.h5", "scan_nb": 1, "lima_name": "eiger4m"}


def test_scan_key_override_to_null_forces_file_reading(monkeypatch):
    scan_key = _run_main_capturing_scan_key(monkeypatch, _scan_params(), scan_key=None)

    assert scan_key is None


def test_scan_key_override_to_a_real_value(monkeypatch):
    scan_key = _run_main_capturing_scan_key(monkeypatch, _scan_params(), scan_key="esrf:scan:new")

    assert scan_key == "esrf:scan:new"


def test_missing_scan_key_input_keeps_todays_behaviour(monkeypatch):
    """No scan_key argument at all - the common case (today's workflow
    JSONs declare no "scan_key" task input) - scan_params is used as saved."""
    scan_key = _run_main_capturing_scan_key(monkeypatch, _scan_params())

    assert scan_key == "esrf:scan:old"


def test_scan_key_override_does_not_mutate_the_callers_scan_params(monkeypatch):
    scan_params = _scan_params()

    _run_main_capturing_scan_key(monkeypatch, scan_params, scan_key=None)

    assert scan_params["scan_key"] == "esrf:scan:old"
