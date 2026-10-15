from pathlib import Path

from mlgidfly.fs_utils import (
    make_subfolders,
    resolve_env_dirs,
    make_full_paths,
    to_json_safe,
    find_smpl_metadata,
)


def test_make_subfolders_creates_base_and_children(tmp_path):
    base = tmp_path / "config_dir"
    result = make_subfolders(base, ("matrices", "info"))

    assert result == base
    assert (base / "matrices").is_dir()
    assert (base / "info").is_dir()


def test_make_subfolders_is_idempotent(tmp_path):
    base = tmp_path / "config_dir"
    make_subfolders(base, ("matrices",))
    (base / "matrices" / "keep.txt").write_text("still here")

    make_subfolders(base, ("matrices", "info"))

    assert (base / "matrices" / "keep.txt").read_text() == "still here"
    assert (base / "info").is_dir()


def test_resolve_env_dirs(test_config):
    dirs = resolve_env_dirs(test_config)
    base_dir = Path(test_config["ENV"]["base_dir"])

    assert dirs["base_dir"] == base_dir
    assert dirs["raw_dir"] == base_dir / "RAW_DATA"
    assert dirs["processed_dir"] == base_dir / "PROCESSED_DATA"
    assert dirs["config_dir"] == base_dir / "SCRIPTS" / "mlgid_prod"


def test_make_full_paths_resolves_mlgid_files_without_mutating_input(test_config):
    import copy
    original = copy.deepcopy(test_config)

    resolved = make_full_paths(test_config)

    config_dir = resolve_env_dirs(test_config)["config_dir"]
    assert resolved["MLGID"]["pygid"]["mask_path"] == config_dir / "mask.npy"
    assert resolved["MLGID"]["pygid"]["poni_path"] == config_dir / "calibration.poni"
    assert test_config == original


def test_to_json_safe_converts_paths_recursively():
    value = {
        "a": Path("/some/path"),
        "b": [Path("/x"), 1, "y"],
        "c": {"nested": Path("/z")},
    }
    safe = to_json_safe(value)

    assert safe == {
        "a": "/some/path",
        "b": ["/x", 1, "y"],
        "c": {"nested": "/z"},
    }
    import json
    json.dumps(safe)  # must not raise


def test_find_smpl_metadata_matches_by_sample_name_prefix(tmp_path):
    folder = tmp_path / "smpl_metadata"
    folder.mkdir()
    (folder / "test_sample.yaml").write_text("data: {}")

    found = find_smpl_metadata(folder, "test_sample_0001")
    assert found == str(folder / "test_sample.yaml")


def test_find_smpl_metadata_returns_none_when_no_match(tmp_path):
    folder = tmp_path / "smpl_metadata"
    assert find_smpl_metadata(folder, "unmatched_sample") is None
    assert folder.is_dir()  # created even when nothing matches
