from pathlib import Path

from mlgidfly.submitter import set_scan_params, submit_mlgid_pipeline
from mlgidfly.fs_utils import make_full_paths


def test_set_scan_params_keeps_existing_sample_subfolder(test_config, scan_info):
    config = make_full_paths(test_config)
    params = set_scan_params(scan_info, "scan_key_1", config)

    base_dir = Path(test_config["ENV"]["base_dir"])
    expected = base_dir / "PROCESSED_DATA" / "test_sample_0001" / "test_sample_0001_scan0001_result.h5"
    assert Path(params["output_filename"]) == expected
    assert Path(params["output_filename"]).parent.is_dir()  # make_subfolders already ran
    assert (Path(params["output_filename"]).parent / "plots").is_dir()
    assert (Path(params["output_filename"]).parent / "workflows").is_dir()


def test_set_scan_params_inserts_sample_subfolder_when_raw_file_is_flat(test_config):
    config = make_full_paths(test_config)
    base_dir = Path(test_config["ENV"]["base_dir"])

    # Raw file sits directly in RAW_DATA/, with no per-sample subfolder -
    # set_scan_params should still give the output its own subfolder instead
    # of dumping it straight into PROCESSED_DATA/.
    scan_info = {
        "filename": str(base_dir / "RAW_DATA" / "flat_sample.h5"),
        "scan_nb": 2,
        "name": "flat_sample",
    }

    params = set_scan_params(scan_info, "scan_key_2", config)

    expected = base_dir / "PROCESSED_DATA" / "flat_sample" / "flat_sample_scan0002_result.h5"
    assert Path(params["output_filename"]) == expected


def test_submit_mlgid_pipeline_local_execution_builds_correct_payload(test_config, scan_info, monkeypatch):
    captured = {}

    def fake_execute_graph(workflow, **kwargs):
        captured["workflow"] = workflow
        captured["kwargs"] = kwargs
        return {"main": "ok"}

    monkeypatch.setattr("ewoks.execute_graph", fake_execute_graph)

    # No EWOKS_CONFIG_URI in the fixture config -> local (synchronous)
    # execution via execute_graph, not submit()/Celery.
    submit_mlgid_pipeline(scan_info, "scan_key_1", test_config)

    assert captured["workflow"]["nodes"][0]["task_identifier"] == "mlgidfly.executor.main"
    assert captured["kwargs"]["engine"] == "core"
    assert "inputs" in captured["kwargs"]
    assert "convert_destination" in captured["kwargs"]


def test_submit_mlgid_pipeline_engine_override_and_options(test_config, scan_info, monkeypatch):
    captured = {}

    def fake_execute_graph(workflow, **kwargs):
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr("ewoks.execute_graph", fake_execute_graph)

    submit_mlgid_pipeline(scan_info, "scan_key_1", test_config, engine="ppf", pool_type="thread")

    assert captured["kwargs"]["engine"] == "ppf"
    assert captured["kwargs"]["pool_type"] == "thread"


def _with_queued_ewoks(test_config):
    """A copy of test_config with EWOKS_CONFIG_URI set, so submit_mlgid_pipeline
    takes the queued (Celery) branch instead of local execute_graph."""
    config = dict(test_config)
    config["EWOKS"] = dict(config["EWOKS"])
    config["EWOKS"]["EWOKS_CONFIG_URI"] = "/some/celeryconfig.py"
    return config


class _FakeFuture:
    def __init__(self, result=None):
        self.uuid = "fake-job-id"
        self._result = result

    def result(self, timeout=None):
        if self._result is None:
            raise AssertionError("wait=False must not call future.result()")
        return self._result


def test_submit_mlgid_pipeline_wait_false_returns_future_without_blocking(test_config, scan_info, monkeypatch):
    monkeypatch.setattr("mlgidfly.submitter.submit", lambda args, kwargs, **_: _FakeFuture())

    result = submit_mlgid_pipeline(scan_info, "scan_key_1", _with_queued_ewoks(test_config), wait=False)

    assert isinstance(result, _FakeFuture)
    assert result.uuid == "fake-job-id"
    monkeypatch.delenv("EWOKS_CONFIG_URI", raising=False)


def test_submit_mlgid_pipeline_wait_true_still_blocks_for_result(test_config, scan_info, monkeypatch):
    monkeypatch.setattr("mlgidfly.submitter.submit", lambda args, kwargs, **_: _FakeFuture(result={"main": "ok"}))

    result = submit_mlgid_pipeline(scan_info, "scan_key_1", _with_queued_ewoks(test_config))  # wait=True default

    assert result == {"main": "ok"}
    monkeypatch.delenv("EWOKS_CONFIG_URI", raising=False)


def test_submit_mlgid_pipeline_saves_scan_info_when_configured(test_config, scan_info, monkeypatch):
    from mlgidfly.fs_utils import resolve_env_dirs

    # Avoid actually running a graph for this test - only save_scan_info's
    # side effect is under test here. execute_graph is imported lazily
    # inside submit_mlgid_pipeline (see submitter.py), so patch its source
    # (ewoks.execute_graph), not a module-level name on mlgidfly.submitter.
    def fake_execute_graph(workflow, **kwargs):
        return {}

    monkeypatch.setattr("ewoks.execute_graph", fake_execute_graph)
    submit_mlgid_pipeline(scan_info, "scan_key_1", test_config)

    dirs = resolve_env_dirs(make_full_paths(test_config))
    saved = dirs["config_dir"] / "info" / "scan_key_1.json"
    assert saved.is_file()
