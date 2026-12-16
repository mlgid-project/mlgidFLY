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


LIMA_NAME = "eiger4m"  # matches config_mlgid_test.yaml's EWOKS.lima_name


def _write_raw_h5(path, scans):
    """scans: {scan_nb: (title, n_frames)} - n_frames=None models a scan
    with no detector image at all (e.g. an alignment/counting scan)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for nb, (title, n_frames) in scans.items():
            entry = f.create_group(f"{nb}.1")
            entry["title"] = title
            if n_frames is not None:
                entry.create_group("measurement")[LIMA_NAME] = list(range(n_frames))


@pytest.fixture
def beamtime(base_dir):
    """A small multi-sample, multi-dataset raw layout:

    RAW_DATA/sampleA/sampleA_0001/sampleA_0001.h5  - scan 1 "ascan chi 0.02 ..." (5 frames)
                                                      scan 2 "loopscan 10 1" (10 frames)
    RAW_DATA/sampleA/sampleA_0002/sampleA_0002.h5  - scan 1 "ascan chi 0.05 ..." (5 frames)
    RAW_DATA/sampleB/sampleB_0001/sampleB_0001.h5  - scan 1 "mesh x 0 1 5 y 0 1 5 0.1" (25 frames)
                                                      scan 2 "ct 1" (no detector image)
    """
    raw_dir = base_dir / "RAW_DATA"
    _write_raw_h5(raw_dir / "sampleA" / "sampleA_0001" / "sampleA_0001.h5", {
        1: ("ascan chi 0.02 0 1 10 1", 5),
        2: ("loopscan 10 1", 10),
    })
    _write_raw_h5(raw_dir / "sampleA" / "sampleA_0002" / "sampleA_0002.h5", {
        1: ("ascan chi 0.05 0 1 10 1", 5),
    })
    _write_raw_h5(raw_dir / "sampleB" / "sampleB_0001" / "sampleB_0001.h5", {
        1: ("mesh x 0 1 5 y 0 1 5 0.1", 25),
        2: ("ct 1", None),
    })
    return raw_dir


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


# --------------------------------------------------------------------------
# _title_matches

def test_title_matches_substring():
    assert wf._title_matches("ascan chi 0.02 0 1 10 1", "ascan chi") is True
    assert wf._title_matches("loopscan 10 1", "ascan chi") is False


def test_title_matches_glob():
    assert wf._title_matches("ascan chi 0.02 0 1 10 1", "ascan chi 0.02*") is True
    assert wf._title_matches("ascan chi 0.05 0 1 10 1", "ascan chi 0.02*") is False


def test_title_matches_none_pattern_matches_everything():
    assert wf._title_matches("anything at all", None) is True


# --------------------------------------------------------------------------
# iter_raw_scans / _frame_count

def test_iter_raw_scans_reads_titles_sorted_by_scan_number(beamtime):
    scans = wf.iter_raw_scans(beamtime / "sampleA" / "sampleA_0001" / "sampleA_0001.h5")

    assert scans == [(1, "ascan chi 0.02 0 1 10 1"), (2, "loopscan 10 1")]


def test_frame_count_reads_the_measurement_group(beamtime):
    raw_path = beamtime / "sampleA" / "sampleA_0001" / "sampleA_0001.h5"

    assert wf._frame_count(raw_path, 1, "eiger4m") == 5
    assert wf._frame_count(raw_path, 2, "eiger4m") == 10


def test_frame_count_is_none_without_the_detector(beamtime):
    raw_path = beamtime / "sampleB" / "sampleB_0001" / "sampleB_0001.h5"

    assert wf._frame_count(raw_path, 2, "eiger4m") is None


def test_frame_count_is_none_for_an_unknown_scan(beamtime):
    raw_path = beamtime / "sampleA" / "sampleA_0001" / "sampleA_0001.h5"

    assert wf._frame_count(raw_path, 999, "eiger4m") is None


# --------------------------------------------------------------------------
# _select_scans

def test_select_scans_defaults_to_every_scan_in_the_file():
    selected, errors = wf._select_scans({1: "a", 2: "b"}, None, None)

    assert selected == [1, 2]
    assert errors == []


def test_select_scans_reports_an_explicitly_requested_missing_number():
    selected, errors = wf._select_scans({1: "a", 2: "b"}, ["1", "99"], None)

    assert selected == [1]
    assert errors == ["scan 99 not found"]


def test_select_scans_title_filters_without_erroring_on_no_match():
    selected, errors = wf._select_scans({1: "ascan chi 0.02", 2: "loopscan 10 1"}, None, "ascan*")

    assert selected == [1]
    assert errors == []


def test_select_scans_skip_tokens_removes_scans():
    selected, errors = wf._select_scans({1: "a", 2: "b", 3: "c"}, None, None, skip_tokens=["2"])

    assert selected == [1, 3]


# --------------------------------------------------------------------------
# discover_raw_datasets

def test_discover_raw_datasets_defaults_to_every_sample_and_dataset(beamtime, config_path):
    config = wf.make_full_paths(wf.load_config(str(config_path)))

    found = [(s, d, err) for s, d, _, err in wf.discover_raw_datasets(config)]

    assert found == [
        ("sampleA", "sampleA_0001", None),
        ("sampleA", "sampleA_0002", None),
        ("sampleB", "sampleB_0001", None),
    ]


def test_discover_raw_datasets_specific_sample_and_dataset(beamtime, config_path):
    config = wf.make_full_paths(wf.load_config(str(config_path)))

    found = list(wf.discover_raw_datasets(config, samples=["sampleA"], datasets=["sampleA_0002"]))

    assert len(found) == 1
    sample, dataset, raw_path, error = found[0]
    assert (sample, dataset, error) == ("sampleA", "sampleA_0002", None)
    assert raw_path.name == "sampleA_0002.h5"


def test_discover_raw_datasets_reports_a_missing_sample_without_crashing(beamtime, config_path):
    config = wf.make_full_paths(wf.load_config(str(config_path)))

    found = list(wf.discover_raw_datasets(config, samples=["doesnotexist"]))

    assert len(found) == 1
    sample, dataset, raw_path, error = found[0]
    assert dataset is None and raw_path is None
    assert "doesnotexist" in error


def test_discover_raw_datasets_reports_a_missing_dataset_without_crashing(beamtime, config_path):
    config = wf.make_full_paths(wf.load_config(str(config_path)))

    found = list(wf.discover_raw_datasets(config, samples=["sampleA"], datasets=["nope"]))

    assert len(found) == 1
    sample, dataset, raw_path, error = found[0]
    assert sample == "sampleA" and raw_path is None
    assert "nope" in error


# --------------------------------------------------------------------------
# list_scans

def test_list_scans_all_samples(beamtime, config_path):
    rows, errors = wf.list_scans(str(config_path))

    assert errors == []
    keys = [(r["sample"], r["dataset"], r["scan_nb"]) for r in rows]
    assert keys == [
        ("sampleA", "sampleA_0001", 1), ("sampleA", "sampleA_0001", 2),
        ("sampleA", "sampleA_0002", 1),
        ("sampleB", "sampleB_0001", 1), ("sampleB", "sampleB_0001", 2),
    ]
    row = rows[0]
    assert row["title"] == "ascan chi 0.02 0 1 10 1"
    assert row["frames"] == 5
    assert row["has_workflow"] is False
    assert row["has_result"] is False


def test_list_scans_reports_dash_for_missing_detector_data(beamtime, config_path):
    rows, errors = wf.list_scans(str(config_path), samples=["sampleB"], scan_tokens=["2"])

    assert rows[0]["frames"] is None


def test_list_scans_title_filter_selects_across_datasets(beamtime, config_path):
    rows, errors = wf.list_scans(str(config_path), title_pattern="ascan chi*")

    keys = [(r["sample"], r["dataset"], r["scan_nb"]) for r in rows]
    assert keys == [("sampleA", "sampleA_0001", 1), ("sampleA", "sampleA_0002", 1)]


def test_list_scans_shows_an_existing_workflow(beamtime, config_path):
    wf.create_workflows_by_name(str(config_path), ["sampleA"], datasets=["sampleA_0001"],
                                scan_tokens=["1"], write=True)

    rows, errors = wf.list_scans(str(config_path), samples=["sampleA"], datasets=["sampleA_0001"],
                                 scan_tokens=["1"])

    assert rows[0]["has_workflow"] is True
    assert rows[0]["has_result"] is False


def test_list_scans_reports_a_missing_sample_without_crashing(beamtime, config_path):
    rows, errors = wf.list_scans(str(config_path), samples=["doesnotexist"])

    assert rows == []
    assert len(errors) == 1


# --------------------------------------------------------------------------
# create_workflows_by_name

def test_create_workflows_by_name_requires_scans_or_title(beamtime, config_path):
    with pytest.raises(ValueError):
        wf.create_workflows_by_name(str(config_path), ["sampleA"])


def test_create_workflows_by_name_title_selects_across_samples(beamtime, config_path):
    results = wf.create_workflows_by_name(str(config_path), ["sampleA", "sampleB"], title_pattern="ascan chi*")

    assert [r["status"] for r in results] == ["would create", "would create"]


def test_create_workflows_by_name_dataset_defaults_to_every_dataset_of_the_sample(beamtime, config_path):
    results = wf.create_workflows_by_name(str(config_path), ["sampleA"], scan_tokens=["1"])

    # scan 1 exists in both sampleA_0001 and sampleA_0002
    assert len(results) == 2
    assert all(r["status"] == "would create" for r in results)


def test_create_workflows_by_name_skip(beamtime, config_path):
    results = wf.create_workflows_by_name(str(config_path), ["sampleA"], datasets=["sampleA_0001"],
                                          title_pattern="*", skip_tokens=["1"])

    assert [r["scan_nb"] for r in results] == [2]


def test_create_workflows_by_name_reports_unknown_scan_without_crashing_the_run(beamtime, config_path):
    results = wf.create_workflows_by_name(str(config_path), ["sampleA"], datasets=["sampleA_0001"],
                                          scan_tokens=["1", "999"])

    statuses = {r["scan_nb"]: r["status"] for r in results}
    assert statuses[1] == "would create"
    assert any(r["status"] == "skipped" and "999" in r["detail"] for r in results)


def test_create_workflows_by_name_reports_missing_sample_alongside_other_results(beamtime, config_path):
    results = wf.create_workflows_by_name(str(config_path), ["sampleA", "doesnotexist"], scan_tokens=["1"])

    assert any(r["status"] == "would create" for r in results)
    assert any(r["status"] == "skipped" and "doesnotexist" in r["detail"] for r in results)


# --------------------------------------------------------------------------
# find_workflow_jsons_by_name (update --sample)

def test_find_workflow_jsons_by_name_resolves_existing(beamtime, config_path):
    wf.create_workflows_by_name(str(config_path), ["sampleA"], scan_tokens=["1"], write=True)

    paths, errors = wf.find_workflow_jsons_by_name(str(config_path), ["sampleA"])

    assert errors == []
    assert len(paths) == 2  # scan 1 in both sampleA_0001 and sampleA_0002


def test_find_workflow_jsons_by_name_title_filters_using_the_raw_file(beamtime, config_path):
    wf.create_workflows_by_name(str(config_path), ["sampleA"], scan_tokens=["1"], write=True)

    matching, errors = wf.find_workflow_jsons_by_name(str(config_path), ["sampleA"],
                                                       datasets=["sampleA_0001"],
                                                       title_pattern="ascan chi 0.02*")
    assert len(matching) == 1
    assert errors == []

    not_matching, errors2 = wf.find_workflow_jsons_by_name(str(config_path), ["sampleA"],
                                                            datasets=["sampleA_0001"], title_pattern="mesh*")
    assert not_matching == []


def test_find_workflow_jsons_by_name_reports_missing_scan_without_crashing(beamtime, config_path):
    wf.create_workflows_by_name(str(config_path), ["sampleA"], scan_tokens=["1"], write=True)

    paths, errors = wf.find_workflow_jsons_by_name(str(config_path), ["sampleA"], datasets=["sampleA_0001"],
                                                    scan_tokens=["1", "999"])

    assert len(paths) == 1
    assert any("999" in e for e in errors)


def test_find_workflow_jsons_by_name_reports_dataset_with_no_workflows_yet(beamtime, config_path):
    paths, errors = wf.find_workflow_jsons_by_name(str(config_path), ["sampleA"], datasets=["sampleA_0001"])

    assert paths == []
    assert any("no workflow JSONs found" in e for e in errors)


# --------------------------------------------------------------------------
# CLI validation and a basic end-to-end check

def test_cli_update_rejects_both_paths_and_sample(config_path):
    with pytest.raises(SystemExit):
        wf.run_cli(["update", "some.json", "--sample", "sampleA", "--config", str(config_path)])


def test_cli_update_rejects_neither_paths_nor_sample(config_path):
    with pytest.raises(SystemExit):
        wf.run_cli(["update", "--config", str(config_path)])


def test_cli_create_requires_scans_with_raw(config_path, raw_h5):
    with pytest.raises(SystemExit):
        wf.run_cli(["create", "--raw", str(raw_h5), "--config", str(config_path)])


def test_cli_create_requires_scans_or_title_with_sample(beamtime, config_path):
    with pytest.raises(SystemExit):
        wf.run_cli(["create", "--sample", "sampleA", "--config", str(config_path)])


def test_cli_list_prints_rows_and_titles(beamtime, config_path, capsys):
    code = wf.run_cli(["list", "--config", str(config_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "sampleA" in out
    assert "ascan chi 0.02 0 1 10 1" in out
