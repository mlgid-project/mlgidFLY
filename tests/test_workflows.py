"""Tests for mlgidfly.workflows (the mlgidfly-workflows CLI).

A workflow JSON is the ewoks graph representation submit_mlgid_pipeline
would write via convert_destination - reverse-engineered by actually
running execute_graph(..., convert_destination=...) and inspecting the
result: one "main" node whose default_inputs is a list of
{"name": ..., "value": ...} items, "config" and "scan_params" among them;
graph.requirements (a pip freeze of the submitting environment, added by
ewoks itself) is not something mlgidfly ever wants to carry into a
reprocessed JSON.
"""
import json

import h5py
import pytest
import yaml

from mlgidfly import workflows as wf


@pytest.fixture
def config_path(base_dir, test_config):
    path = base_dir / "config_mlgid.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(test_config, f)
    return path


@pytest.fixture
def raw_h5(base_dir):
    path = base_dir / "RAW_DATA" / "sample1" / "sample1.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_group("6.1")["title"] = "loopscan 10 1"
        f.create_group("7.1")["title"] = "ascan motor 0 1 20 1"
    return path


def _workflow_json(config_dict=None, scan_params=None, requirements=True):
    """A minimal but real-shaped workflow JSON, as convert_destination
    would have written it."""
    node = {
        "id": "main",
        "task_type": "method",
        "task_identifier": "mlgidfly.executor.main",
        "default_inputs": [
            {"name": "config", "value": config_dict if config_dict is not None else {"old": True}},
            {"name": "scan_params", "value": scan_params if scan_params is not None else {
                "scan_key": "esrf:scan:old", "scan_nb": 6, "output_filename": "/tmp/does_not_exist_result.h5",
            }},
        ],
    }
    graph = {"id": "mlgid_workflow", "schema_version": "1.2"}
    if requirements:
        graph["requirements"] = ["numpy==1.0.0", "-e git+https://TOKEN@github.com/x/y.git#egg=y"]
    return {"graph": graph, "nodes": [node], "links": []}


# --------------------------------------------------------------------------
# parse_scan_tokens

def test_parse_scan_tokens_single_numbers():
    assert wf.parse_scan_tokens(["6", "7", "8"]) == [6, 7, 8]


def test_parse_scan_tokens_range():
    assert wf.parse_scan_tokens(["6-9"]) == [6, 7, 8, 9]


def test_parse_scan_tokens_mixed_and_deduplicated():
    assert wf.parse_scan_tokens(["6", "8-10", "9"]) == [6, 8, 9, 10]


def test_parse_scan_tokens_rejects_backwards_range():
    with pytest.raises(ValueError):
        wf.parse_scan_tokens(["10-6"])


# --------------------------------------------------------------------------
# find_workflow_jsons

def test_find_workflow_jsons_single_file(tmp_path):
    path = tmp_path / "6_loopscan.json"
    path.write_text("{}")

    assert wf.find_workflow_jsons([str(path)]) == [path]


def test_find_workflow_jsons_directory_is_searched_recursively(tmp_path):
    workflows_dir = tmp_path / "sample1" / "dataset1" / "workflows"
    workflows_dir.mkdir(parents=True)
    json_path = workflows_dir / "6_loopscan.json"
    json_path.write_text("{}")
    (tmp_path / "sample1" / "dataset1" / "not_a_workflow.json").write_text("{}")

    assert wf.find_workflow_jsons([str(tmp_path)]) == [json_path]


def test_find_workflow_jsons_glob_pattern(tmp_path):
    workflows_dir = tmp_path / "workflows"
    workflows_dir.mkdir()
    (workflows_dir / "6_loopscan.json").write_text("{}")
    (workflows_dir / "7_ascan.json").write_text("{}")

    result = wf.find_workflow_jsons([str(workflows_dir / "*.json")])

    assert result == sorted(workflows_dir.glob("*.json"))


# --------------------------------------------------------------------------
# update_workflow_data

def test_update_workflow_data_replaces_config_and_nulls_scan_key():
    data = _workflow_json(scan_params={
        "scan_key": "esrf:scan:old", "scan_nb": 6, "lima_name": "eiger4m",
        "output_filename": "/tmp/x_result.h5",
    })

    wf.update_workflow_data(data, {"new": True})

    node = data["nodes"][0]
    config_value = wf._get_default_input(node, "config")["value"]
    scan_params_value = wf._get_default_input(node, "scan_params")["value"]
    assert config_value == {"new": True}
    assert scan_params_value["scan_key"] is None
    # everything else in scan_params is kept untouched
    assert scan_params_value["scan_nb"] == 6
    assert scan_params_value["lima_name"] == "eiger4m"
    assert scan_params_value["output_filename"] == "/tmp/x_result.h5"


def test_update_workflow_data_drops_graph_requirements():
    data = _workflow_json(requirements=True)
    assert "requirements" in data["graph"]

    wf.update_workflow_data(data, {})

    assert "requirements" not in data["graph"]


def test_update_workflow_data_raises_on_malformed_node():
    data = {"graph": {}, "nodes": [{"id": "main", "default_inputs": []}], "links": []}

    with pytest.raises(ValueError):
        wf.update_workflow_data(data, {})


# --------------------------------------------------------------------------
# update_workflows (end to end: write + dry-run)

def test_update_workflows_dry_run_does_not_touch_the_file(tmp_path, config_path):
    path = tmp_path / "6_loopscan.json"
    original = _workflow_json()
    path.write_text(json.dumps(original))

    results = wf.update_workflows([str(path)], str(config_path), write=False)

    assert results[0]["status"] == "would update"
    assert json.loads(path.read_text()) == original


def test_update_workflows_write_rewrites_the_file(tmp_path, config_path, test_config):
    path = tmp_path / "6_loopscan.json"
    path.write_text(json.dumps(_workflow_json(requirements=True)))

    results = wf.update_workflows([str(path)], str(config_path), write=True)

    assert results[0]["status"] == "updated"
    data = json.loads(path.read_text())
    assert "requirements" not in data["graph"]
    scan_params_value = wf._get_default_input(data["nodes"][0], "scan_params")["value"]
    assert scan_params_value["scan_key"] is None
    config_value = wf._get_default_input(data["nodes"][0], "config")["value"]
    assert config_value["MLGID"]["pygid"]["poni_path"].endswith("calibration.poni")


def test_update_workflows_reports_failure_for_malformed_json(tmp_path, config_path):
    path = tmp_path / "broken.json"
    path.write_text("{not valid json")

    results = wf.update_workflows([str(path)], str(config_path), write=True)

    assert results[0]["status"] == "failed"


# --------------------------------------------------------------------------
# create_workflows: naming

def test_create_workflows_derives_name_from_raw_file_title(raw_h5, config_path):
    results = wf.create_workflows(str(raw_h5), [6], str(config_path), write=False)

    assert results[0]["status"] == "would create"
    assert results[0]["path"].endswith("6_loopscan.json")


def test_create_workflows_reuses_existing_json_name_over_the_raw_title(raw_h5, config_path, base_dir):
    workflows_dir = base_dir / "PROCESSED_DATA" / "sample1" / "workflows"
    workflows_dir.mkdir(parents=True)
    (workflows_dir / "6_dscan.json").write_text(json.dumps(_workflow_json()))

    # The raw file's title says "loopscan", but an existing JSON for scan 6
    # is already named "6_dscan" - that name must win (the title can't be
    # trusted anyway: BLISS records dscan as ascan there).
    results = wf.create_workflows(str(raw_h5), [6], str(config_path), write=False)

    assert results[0]["path"].endswith("6_dscan.json")


def test_create_workflows_raises_clean_error_for_missing_scan(raw_h5, config_path):
    results = wf.create_workflows(str(raw_h5), [999], str(config_path), write=False)

    assert results[0]["status"] == "failed"
    assert "999" in results[0]["detail"]


def test_create_workflows_write_produces_a_loadable_workflow(raw_h5, config_path):
    results = wf.create_workflows(str(raw_h5), [6, 7], str(config_path), write=True)

    assert [r["status"] for r in results] == ["created", "created"]
    for r in results:
        data = json.loads(open(r["path"]).read())
        node = data["nodes"][0]
        assert node["task_identifier"] == "mlgidfly.executor.main"
        assert wf._get_default_input(node, "scan_params")["value"]["scan_key"] is None
        assert "requirements" not in data["graph"]  # create never embeds it to begin with


# --------------------------------------------------------------------------
# --submit: skipping up-to-date scans, and actually submitting

class _FakeFuture:
    def __init__(self, uuid="job-1"):
        self.uuid = uuid

    def result(self, timeout=None):
        return {"main": "ok"}


def test_submit_skips_when_result_is_newer_than_the_json(tmp_path, config_path, monkeypatch):
    result_path = tmp_path / "x_result.h5"
    result_path.write_text("x")
    json_path = tmp_path / "6_loopscan.json"
    json_path.write_text(json.dumps(_workflow_json(
        scan_params={"scan_key": None, "scan_nb": 6, "output_filename": str(result_path)}
    )))
    # make the result clearly newer than the (already-written) JSON
    import os
    import time
    future_time = time.time() + 10
    os.utime(result_path, (future_time, future_time))

    calls = []
    monkeypatch.setattr(wf, "submit", lambda *a, **k: calls.append((a, k)) or _FakeFuture())

    results = wf.update_workflows([str(json_path)], str(config_path), write=True, submit=True)

    assert results[0]["status"] == "skipped"
    assert calls == []


def test_submit_force_resubmits_even_when_up_to_date(tmp_path, config_path, monkeypatch):
    result_path = tmp_path / "x_result.h5"
    result_path.write_text("x")
    json_path = tmp_path / "6_loopscan.json"
    json_path.write_text(json.dumps(_workflow_json(
        scan_params={"scan_key": None, "scan_nb": 6, "output_filename": str(result_path)}
    )))
    import os
    import time
    future_time = time.time() + 10
    os.utime(result_path, (future_time, future_time))

    calls = []
    monkeypatch.setattr(wf, "submit", lambda *a, **k: calls.append((a, k)) or _FakeFuture())

    results = wf.update_workflows([str(json_path)], str(config_path), write=True, submit=True, force=True)

    assert results[0]["status"] == "submitted"
    assert len(calls) == 1


def test_submit_calls_ewoksjob_with_the_configured_queue(tmp_path, config_path, test_config, monkeypatch):
    json_path = tmp_path / "6_loopscan.json"
    json_path.write_text(json.dumps(_workflow_json(
        scan_params={"scan_key": None, "scan_nb": 6, "output_filename": str(tmp_path / "missing_result.h5")}
    )))

    calls = []
    monkeypatch.setattr(wf, "submit", lambda *a, **k: calls.append((a, k)) or _FakeFuture())

    results = wf.update_workflows([str(json_path)], str(config_path), write=True, submit=True, timeout=42)

    assert results[0]["status"] == "submitted"
    [(args, kwargs)] = calls
    assert kwargs["queue"] == test_config["EWOKS"]["queue"]


def test_submit_without_write_is_a_dry_run(tmp_path, config_path, monkeypatch):
    """--submit without --write must never actually call ewoksjob.client.submit."""
    json_path = tmp_path / "6_loopscan.json"
    json_path.write_text(json.dumps(_workflow_json(
        scan_params={"scan_key": None, "scan_nb": 6, "output_filename": str(tmp_path / "missing_result.h5")}
    )))

    calls = []
    monkeypatch.setattr(wf, "submit", lambda *a, **k: calls.append(1) or _FakeFuture())

    results = wf.update_workflows([str(json_path)], str(config_path), write=False, submit=True)

    assert results[0]["status"] == "would submit"
    assert calls == []


def test_submit_failure_is_reported_not_raised(tmp_path, config_path, monkeypatch):
    json_path = tmp_path / "6_loopscan.json"
    json_path.write_text(json.dumps(_workflow_json(
        scan_params={"scan_key": None, "scan_nb": 6, "output_filename": str(tmp_path / "missing_result.h5")}
    )))

    def failing_submit(*a, **k):
        raise RuntimeError("broker unreachable")

    monkeypatch.setattr(wf, "submit", failing_submit)

    results = wf.update_workflows([str(json_path)], str(config_path), write=True, submit=True)

    assert results[0]["status"] == "failed"
    assert "broker unreachable" in results[0]["detail"]
