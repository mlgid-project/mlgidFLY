import json

import pytest

from mlgidfly.config import (
    load_config,
    setup_env,
    read_beamtime_information_from_json,
    update_config,
)
from mlgidfly.fs_utils import resolve_env_dirs


def test_load_config_round_trips_yaml(tmp_path):
    config = {"ENV": {"base_dir": str(tmp_path)}}
    path = tmp_path / "config_mlgid.yaml"
    update_config(config, path)

    loaded = load_config(path)
    assert loaded["ENV"]["base_dir"] == str(tmp_path)


def test_setup_env_creates_config_dir_and_subfolders(test_config):
    config = setup_env(test_config)

    dirs = resolve_env_dirs(config)
    config_dir = dirs["config_dir"]
    assert config_dir.is_dir()
    for sub in ("matrices", "smpl_metadata", "info"):
        assert (config_dir / sub).is_dir()


def test_setup_env_raises_on_missing_base_dir(test_config):
    test_config["ENV"]["base_dir"] = str(test_config["ENV"]["base_dir"]) + "_does_not_exist"
    with pytest.raises(FileNotFoundError):
        setup_env(test_config)


def test_setup_env_warns_about_missing_mlgid_files(test_config, caplog):
    # mask_path/poni_path are set in the fixture config but the files
    # themselves were never created - setup_env should warn, not raise.
    with caplog.at_level("WARNING"):
        setup_env(test_config)
    messages = "\n".join(caplog.messages)
    assert "mask_path" in messages
    assert "poni_path" in messages


def test_setup_env_does_not_mutate_input(test_config):
    import copy
    original = copy.deepcopy(test_config)
    setup_env(test_config)
    assert test_config == original


def test_read_beamtime_information_from_json(test_config):
    config = setup_env(test_config)
    dirs = resolve_env_dirs(config)

    beamtime_json = dirs["base_dir"] / "beamtime-metadata-12345.json"
    beamtime_json.write_text(json.dumps({
        "title": "Test beamtime",
        "proposalId": "SC-0001",
        "beamtimeId": "SC-0001",
        "pi": {"lastname": "Doe"},
    }))

    filled = read_beamtime_information_from_json(config)
    beamtime_info = filled["MLGID"]["metadata"]["beamtime_info"]
    assert beamtime_info["title"] == "Test beamtime"
    assert beamtime_info["proposal_id"] == "SC-0001"
    assert beamtime_info["beamtime_id"] == "SC-0001"
    assert beamtime_info["principal_investigator"] == "Doe"


def test_read_beamtime_information_from_json_missing_file_warns(test_config, caplog):
    config = setup_env(test_config)
    with caplog.at_level("WARNING"):
        unchanged = read_beamtime_information_from_json(config)
    assert "No beamtime-metadata" in "\n".join(caplog.messages)
    assert unchanged["MLGID"]["metadata"]["beamtime_info"] == {}


def test_update_config_preserves_key_order_and_quotes_strings(tmp_path):
    config = {"ENV": {"base_dir": "somewhere", "run": True, "count": 3}}
    path = update_config(config, tmp_path / "out.yaml")

    text = path.read_text()
    assert text.index("base_dir") < text.index("run") < text.index("count")
    assert '"somewhere"' in text
    assert "run: true" in text  # booleans stay unquoted
