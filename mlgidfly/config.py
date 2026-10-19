"""Load config_mlgid.yaml and set up the experiment folder layout it describes.

Path-building/folder-creation helpers (resolve_env_dirs, make_full_paths,
make_subfolders) live in fs_utils.py and are re-exported here for
convenience.

Usage (from a terminal):

    python -m mlgidfly.config [path/to/config_mlgid.yaml]

or, imported:

    from mlgidfly.config import load_config, setup_env, resolve_env_dirs
    config = load_config("config_mlgid.yaml")
    config = setup_env(config)          # validates + creates folders, paths stay relative
    dirs = resolve_env_dirs(config)     # absolute Paths, when actually needed
"""

import argparse
import copy
import json
import logging
from pathlib import Path

import yaml

from .fs_utils import make_full_paths, make_subfolders, resolve_env_dirs

logger = logging.getLogger("mlgidfly.config")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mlgid.yaml"


def load_config(config_path=DEFAULT_CONFIG_PATH) -> dict:
    config_path = Path(config_path)
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _configure_default_logging() -> None:
    """Give INFO/WARNING messages a visible default format.

    A no-op if the host application (or an earlier call in this process,
    e.g. main()) already configured the root logger, so this never
    overrides logging setup done elsewhere.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


def setup_env(config: dict) -> dict:
    """Validate the ENV section of config_mlgid.yaml and prepare config_dir.

    base_dir, raw_dir and processed_dir must already exist, since they hold the
    beamtime's raw/processed data - FileNotFoundError is raised otherwise.
    config_dir is created (with 'matrices', 'smpl_metadata' and 'info'
    subfolders) if it doesn't exist yet, since it is meant to be populated by
    the user.
    Warns about MLGID-referenced files inside config_dir that are missing.

    Returns a deep copy of `config`, unchanged apart from the deep copy - the
    paths it discusses are checked (and config_dir created) but not written
    back, so the config keeps the same relative-path shape it was loaded
    with. Use resolve_env_dirs(config) whenever the actual absolute paths
    are needed (e.g. to pass to save_scan, or to build pygid_params).
    """
    _configure_default_logging()

    config = copy.deepcopy(config)
    dirs = resolve_env_dirs(config)

    if not dirs["base_dir"].is_dir():
        raise FileNotFoundError(f"ENV.base_dir does not exist: {dirs['base_dir']}")
    if not dirs["raw_dir"].is_dir():
        raise FileNotFoundError(f"ENV.raw_dir does not exist: {dirs['raw_dir']}")
    if not dirs["processed_dir"].is_dir():
        raise FileNotFoundError(f"ENV.processed_dir does not exist: {dirs['processed_dir']}")

    config_dir = make_subfolders(dirs["config_dir"], ("matrices", "smpl_metadata", "info"))

    _check_mlgid_files(config, config_dir)

    return config


def _check_mlgid_files(config: dict, config_dir: Path) -> None:
    """Warn about MLGID-referenced files that aren't in config_dir. Only
    checks existence - doesn't write the resolved paths back into `config`.
    """
    mlgid = config.get("MLGID") or {}

    pygid = mlgid.get("pygid") or {}
    for key in ("mask_path", "poni_path"):
        value = pygid.get(key)
        if value and not (config_dir / value).exists():
            logger.warning("MLGID.pygid.%s not found in config_dir: %s", key, config_dir / value)

    mlgid_detect = mlgid.get("mlgidDETECT") or {}
    detect_config = mlgid_detect.get("config")
    if mlgid_detect.get("run") and isinstance(detect_config, str):
        if not (config_dir / detect_config).exists():
            logger.warning(
                "MLGID.mlgidDETECT.config not found in config_dir: %s", config_dir / detect_config
            )

    mlgid_match = mlgid.get("mlgidMATCH") or {}
    prepr_cifs_file = mlgid_match.get("prepr_cifs_file")
    if mlgid_match.get("run") and prepr_cifs_file:
        if not (config_dir / prepr_cifs_file).exists():
            logger.warning(
                "MLGID.mlgidMATCH.prepr_cifs_file not found in config_dir: %s",
                config_dir / prepr_cifs_file,
            )


def save_scan(scan_info: dict, scan_key: str, config_dir, scan_number="unknown"):
    """Save a Bliss scan's metadata dict as JSON under config_dir/info.

    `config_dir` must be an absolute path, e.g.
    resolve_env_dirs(config)["config_dir"].
    """
    folder = Path(config_dir) / "info"
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"{scan_key}.json"
    path = folder / filename

    with open(path, "w") as f:
        json.dump(scan_info, f, indent=4)

    logger.info("Saved scan %s info to %s", scan_number, path)


def read_beamtime_information_from_json(config: dict, path=None) -> dict:
    """Fill MLGID.metadata.beamtime_info from a DESY beamtime metadata JSON file.

    If `path` is None, looks for a file matching "beamtime-metadata*.json"
    directly inside ENV.base_dir (top level only, not recursive). If no
    matching file is found there, or the given `path` doesn't exist, logs a
    warning and returns `config` unchanged.

    Maps: title -> description & title, proposalId -> proposal_id,
    beamtimeId -> beamtime_id, pi.lastname -> principal_investigator.
    DOI is not present in the beamtime metadata file and is left untouched.
    """
    config = copy.deepcopy(config)

    if path is None:
        base_dir = Path(config["ENV"]["base_dir"])
        matches = sorted(base_dir.glob("beamtime-metadata*.json"))
        if not matches:
            logger.warning("No beamtime-metadata*.json file found in base_dir: %s", base_dir)
            return config
        path = matches[0]
    else:
        path = Path(path)
        if not path.is_file():
            logger.warning("beamtime metadata file not found: %s", path)
            return config

    with open(path, "r") as f:
        beamtime_metadata = json.load(f)

    beamtime_info = config.setdefault("MLGID", {}).setdefault("metadata", {}).setdefault("beamtime_info", {})
    beamtime_info["description"] = beamtime_metadata.get("title", beamtime_info.get("description"))
    beamtime_info["title"] = beamtime_metadata.get("title", beamtime_info.get("title"))
    beamtime_info["proposal_id"] = beamtime_metadata.get("proposalId", beamtime_info.get("proposal_id"))
    beamtime_info["beamtime_id"] = beamtime_metadata.get("beamtimeId", beamtime_info.get("beamtime_id"))
    beamtime_info["principal_investigator"] = beamtime_metadata.get("pi", {}).get(
        "lastname", beamtime_info.get("principal_investigator")
    )

    logger.info("Filled MLGID.metadata.beamtime_info from %s", path)

    return config


class _QuotedStr(str):
    """Marker subclass: dump this scalar in double-quoted style."""


def _yaml_safe(value):
    """Convert Path -> str, and mark every string *value* (not dict keys) as
    _QuotedStr, so dumping quotes values like the original file
    (`mask_path: "mask.npy"`) without quoting keys (`"mask_path":`)."""
    if isinstance(value, Path):
        return _QuotedStr(value.as_posix())
    if isinstance(value, str):
        return _QuotedStr(value)
    if isinstance(value, dict):
        return {k: _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_yaml_safe(v) for v in value]
    return value


class _QuotedStringDumper(yaml.SafeDumper):
    """A SafeDumper that double-quotes _QuotedStr scalars (string values),
    while dict keys (plain str) and non-string scalars keep their normal,
    unquoted style.

    A local subclass (rather than registering on yaml.SafeDumper directly)
    so this doesn't change how any other code in the process dumps YAML.
    Booleans/numbers/null are left unquoted - quoting them would change
    their resolved type on the next load (e.g. `run: true` -> `run: "true"`,
    which reads back as the string "true", not a boolean).
    """


_QuotedStringDumper.add_representer(
    _QuotedStr, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style='"')
)


def update_config(config: dict, path=None) -> Path:
    """Save `config` back to a YAML file.

    Same parameter order as load_config/read_beamtime_information_from_json:
    `config` first, then an optional `path` (defaults to DEFAULT_CONFIG_PATH,
    same default load_config uses).

    setup_env/read_beamtime_information_from_json never rewrite ENV or
    MLGID's file fields to absolute paths (see resolve_env_dirs), so this
    just dumps `config` as-is: keys in their original order (no alphabetical
    sorting) and string values double-quoted, matching config_mlgid.yaml's
    style.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH

    with open(path, "w") as f:
        yaml.dump(
            _yaml_safe(config), f, Dumper=_QuotedStringDumper, sort_keys=False, default_flow_style=False
        )

    logger.info("Saved config to %s", path)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Validate the ENV layout described by config_mlgid.yaml and prepare config_dir."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config_mlgid.yaml (default: %(default)s)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    config = load_config(args.config)
    config = setup_env(config)
    config = read_beamtime_information_from_json(config)
    update_config(config, args.config)

if __name__ == "__main__":
    main()
