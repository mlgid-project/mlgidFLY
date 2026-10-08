"""Filesystem/path helpers shared across mlgidfly (config, submitter, ...)."""

import copy
import logging
from pathlib import Path
import yaml

logger = logging.getLogger("mlgidfly.fs_utils")


def make_subfolders(base_dir, subfolders) -> Path:
    """Create base_dir (if missing) and each of `subfolders` inside it.

    Returns base_dir as a Path. Existing folders are left untouched.
    """
    base_dir = Path(base_dir)
    if not base_dir.is_dir():
        logger.info("Creating folder: %s", base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    for sub_dir in subfolders:
        sub_path = base_dir / sub_dir
        if not sub_path.is_dir():
            logger.info("Creating missing subfolder: %s", sub_path)
            sub_path.mkdir(parents=True, exist_ok=True)

    return base_dir


def resolve_env_dirs(config: dict) -> dict:
    """Resolve ENV's base_dir/raw_dir/processed_dir/config_dir to absolute
    pathlib.Path objects, without modifying `config`.

    raw_dir/processed_dir/config_dir are taken relative to base_dir, matching
    how they're written in config_mlgid.yaml (e.g. raw_dir: "RAW_DATA").
    """
    env = config["ENV"]
    base_dir = Path(env["base_dir"])
    return {
        "base_dir": base_dir,
        "raw_dir": base_dir / env["raw_dir"],
        "processed_dir": base_dir / env["processed_dir"],
        "config_dir": base_dir / env["config_dir"],
    }


def make_full_paths(config: dict) -> dict:
    """Return a deep copy of `config` with every path it discusses resolved
    to absolute pathlib.Path objects: ENV's base_dir/raw_dir/processed_dir/
    config_dir (via resolve_env_dirs), and MLGID's mask_path, poni_path,
    mlgidDETECT.config (when given as a file name) and
    mlgidMATCH.prepr_cifs_file, resolved relative to config_dir.

    Doesn't validate anything exists or create folders, and doesn't warn
    about missing files - call setup_env (in config.py) first for that. The
    input `config` is left untouched.
    """
    config = copy.deepcopy(config)
    dirs = resolve_env_dirs(config)

    config["ENV"]["base_dir"] = dirs["base_dir"]

    mlgid = config.get("MLGID") or {}

    pygid = mlgid.get("pygid") or {}
    for key in ("mask_path", "poni_path"):
        value = pygid.get(key)
        if value:
            pygid[key] = dirs["config_dir"] / value

    mlgid_detect = mlgid.get("mlgidDETECT") or {}
    detect_config = mlgid_detect.get("config_file")
    if isinstance(detect_config, str):
        mlgid_detect["config_file"] = dirs["config_dir"] / detect_config

    mlgid_match = mlgid.get("mlgidMATCH") or {}
    prepr_cifs_file = mlgid_match.get("prepr_cifs_file")
    if prepr_cifs_file:
        mlgid_match["prepr_cifs_file"] = dirs["config_dir"] / prepr_cifs_file

    return config


def to_json_safe(value):
    """Recursively convert pathlib.Path values to plain posix strings.

    ewoks JSON-serializes task inputs (e.g. when dumping a workflow graph to
    convert_destination), and the stock json module can't handle Path/
    WindowsPath objects - run anything built with make_full_paths through
    this before passing it in as an ewoks input.
    """
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_json_safe(v) for v in value]
    return value


def find_smpl_metadata(folder, sample_name):
    folder.mkdir(parents=True, exist_ok=True)

    sample_name_lower = sample_name.lower()

    for yaml_file in folder.iterdir():
        if yaml_file.is_file() and yaml_file.suffix.lower() in {".yaml", ".yml"}:
            if sample_name_lower.startswith(yaml_file.stem.lower()):
                return str(yaml_file)
    return

    # # No matching file found: create one
    # new_file = folder / f"{sample_name}.yaml"
    # with open(new_file, "w") as f:
    #     yaml.safe_dump({"data": {"name": sample_name}}, f, sort_keys=False)
    #
    # return str(new_file)