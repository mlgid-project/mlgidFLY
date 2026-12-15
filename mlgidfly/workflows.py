"""Manage reprocessing workflow JSONs (PROCESSED_DATA/<sample>/<dataset>/
workflows/<scan>_<type>.json) without a hand-rolled script per beamtime.

    mlgidfly-workflows update <json|dir|glob>... --config config_mlgid.yaml
    mlgidfly-workflows create --raw dataset.h5 --scans 6 7 8-30 --config config_mlgid.yaml

Both accept --write (dry run otherwise) and --submit (dry run - prints
what would be submitted - unless combined with --write).

A workflow JSON is the ewoks graph representation submit_mlgid_pipeline
(submitter.py) would write via convert_destination: one "main" node whose
default_inputs carry "config" and "scan_params" (which embeds scan_key).
"""
import argparse
import glob
import json
import logging
import os
import sys
from pathlib import Path

from ewoksjob.client import submit

from .config import load_config, make_full_paths
from .fs_utils import to_json_safe
from .submitter import set_scan_params

logger = logging.getLogger("mlgidfly.workflows")

NODE_ID = "main"


# --------------------------------------------------------------------------
# scan number / range parsing

def parse_scan_tokens(tokens):
    """"6 7 8" or "6-30" (or a mix) -> a sorted list of scan numbers."""
    scans = set()
    for token in tokens:
        token = str(token).strip()
        if "-" in token[1:]:  # [1:]: don't treat a leading "-" (negative) as a range
            start_str, _, end_str = token.partition("-")
            start, end = int(start_str), int(end_str)
            if end < start:
                raise ValueError(f"invalid scan range {token!r}: end before start")
            scans.update(range(start, end + 1))
        else:
            scans.add(int(token))
    return sorted(scans)


# --------------------------------------------------------------------------
# locating/loading workflow JSONs (update)

def find_workflow_jsons(paths):
    """Expand `paths` (JSON files, directories, or glob patterns) to a
    de-duplicated, sorted list of workflow JSON file paths. A directory
    means every workflows/*.json found anywhere below it."""
    resolved = set()
    for item in paths:
        path = Path(item)
        if path.is_dir():
            resolved.update(path.glob("**/workflows/*.json"))
        elif path.is_file():
            resolved.add(path)
        else:
            resolved.update(
                Path(match) for match in glob.glob(item, recursive=True) if Path(match).is_file()
            )
    return sorted(resolved, key=lambda p: str(p))


def _get_default_input(node, name):
    """The {"name": ..., "value": ...} dict for a node's default_inputs
    entry called `name` - a live reference, mutating it mutates the graph."""
    for item in node.get("default_inputs", []):
        if item.get("name") == name:
            return item
    return None


def load_workflow_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_workflow_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------
# update

def update_workflow_data(data, new_config):
    """Mutate a loaded workflow JSON in place: replace the embedded config,
    keep scan_params but force scan_key to null, drop graph.requirements
    (a pip-freeze of the submitting environment - it has leaked a git
    token in the past, and is irrelevant to reprocessing)."""
    node = data["nodes"][0]
    config_input = _get_default_input(node, "config")
    scan_params_input = _get_default_input(node, "scan_params")
    if config_input is None or scan_params_input is None:
        raise ValueError(
            f"node {node.get('id')!r} is missing a 'config' or 'scan_params' default_inputs entry"
        )
    config_input["value"] = new_config
    scan_params_input["value"]["scan_key"] = None
    data.get("graph", {}).pop("requirements", None)
    return data


def _embedded_config(config_path):
    return to_json_safe(make_full_paths(load_config(config_path)))


def update_workflows(paths, config_path, write=False, submit=False, force=False, timeout=3600):
    """update <paths> --config: rewrite each resolved workflow JSON's
    embedded config/scan_key, then (depending on `write`/`submit`) write
    and/or submit it. Returns one result record per file - see run_cli."""
    new_config = _embedded_config(config_path)
    config = make_full_paths(load_config(config_path))

    results = []
    for path in find_workflow_jsons(paths):
        try:
            data = load_workflow_json(path)
            update_workflow_data(data, new_config)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            results.append(_result(path, None, "failed", str(exc)))
            continue
        results.append(_handle_one(path, data, config, write=write, submit=submit,
                                   force=force, timeout=timeout, write_if_dry=False))
    return results


# --------------------------------------------------------------------------
# create

def _result_h5_path(scan_params):
    return Path(scan_params["output_filename"])


def _workflows_dir_for_raw(raw_path, config):
    """Where set_scan_params would put this raw file's workflow JSONs -
    without needing scan_info["name"] first (see _resolve_scan_name).
    Returns None for the one layout where that's not knowable up front
    (the raw file sitting directly in ENV.raw_dir, with no per-dataset
    subfolder) - _resolve_scan_name falls back to reading the raw file
    in that case instead of reusing an existing JSON's name."""
    processed_path = Path(str(raw_path).replace(config["ENV"]["raw_dir"], config["ENV"]["processed_dir"]))
    flat_root = Path(config["ENV"]["base_dir"]) / config["ENV"]["processed_dir"]
    if str(processed_path.parent) == str(flat_root):
        return None
    return processed_path.parent / "workflows"


def _scan_type_from_raw_file(raw_path, scan_nb):
    """BLISS records a scan's macro invocation in its NXentry title (e.g.
    "loopscan 10 1") - the first word is the scan type. BLISS records a
    dscan as "ascan" there too, so this is best-effort, used only when no
    existing workflow JSON already names this scan correctly."""
    import h5py

    entry = f"{scan_nb}.1"
    with h5py.File(raw_path, "r", locking=False) as hf:
        if entry not in hf:
            raise ValueError(f"scan {scan_nb} not found in {raw_path} (no entry {entry!r})")
        title = hf[entry]["title"][()]
    if isinstance(title, bytes):
        title = title.decode()
    words = title.split()
    return words[0] if words else "scan"


def _resolve_scan_name(raw_path, scan_nb, config):
    """<scan_nb>_<type>, reusing an already-existing workflow JSON's name
    for this scan number if there is one (the type can't always be read
    back reliably from the raw file - see _scan_type_from_raw_file)."""
    workflows_dir = _workflows_dir_for_raw(raw_path, config)
    if workflows_dir is not None and workflows_dir.is_dir():
        existing = sorted(workflows_dir.glob(f"{scan_nb}_*.json"))
        if existing:
            if len(existing) > 1:
                logger.warning("scan %s: %d existing workflow JSONs match, using %s",
                               scan_nb, len(existing), existing[0].name)
            return existing[0].stem
    scan_type = _scan_type_from_raw_file(raw_path, scan_nb)
    return f"{scan_nb}_{scan_type}"


def build_workflow_data(scan_params, config, task_identifier):
    return {
        "graph": {"id": "mlgid_workflow", "schema_version": "1.2"},
        "nodes": [
            {
                "id": NODE_ID,
                "task_type": "method",
                "task_identifier": task_identifier,
                "default_inputs": [
                    {"name": "config", "value": to_json_safe(config)},
                    {"name": "scan_params", "value": scan_params},
                ],
            }
        ],
        "links": [],
    }


def create_workflows(raw_path, scan_numbers, config_path, write=False, submit=False,
                      force=False, timeout=3600):
    """create --raw --scans --config: build a fresh workflow JSON per scan
    number, like submit_mlgid_pipeline would, without ever submitting
    (unless --submit is also given). Returns one result record per scan."""
    raw_path = str(Path(raw_path).resolve())
    config = make_full_paths(load_config(config_path))

    results = []
    for scan_nb in scan_numbers:
        try:
            name = _resolve_scan_name(raw_path, scan_nb, config)
            scan_info = {"filename": raw_path, "scan_nb": scan_nb, "name": name}
            scan_params = set_scan_params(scan_info, None, config)
        except (OSError, ValueError, KeyError) as exc:
            results.append(_result(None, scan_nb, "failed", str(exc)))
            continue

        data = build_workflow_data(scan_params, config, config["EWOKS"]["task_identifier"])
        path = Path(scan_params["convert_destination"])
        results.append(_handle_one(path, data, config, write=write, submit=submit,
                                   force=force, timeout=timeout, scan_nb=scan_nb,
                                   write_if_dry=True))
    return results


# --------------------------------------------------------------------------
# shared write/submit/skip handling

def _result(path, scan_nb, status, detail):
    return {"path": str(path) if path else None, "scan_nb": scan_nb, "status": status, "detail": detail}


def _is_up_to_date(path, data, force):
    """True if _result.h5 is newer than the (not-yet-rewritten) JSON
    currently on disk at `path` - i.e. this scan was already reprocessed
    since the last time this JSON's content changed. Always False (never
    skip) for --force, or when the JSON doesn't exist yet, or the result
    file doesn't exist yet."""
    if force or not path.exists():
        return False
    scan_params_input = _get_default_input(data["nodes"][0], "scan_params")
    result_path = _result_h5_path(scan_params_input["value"])
    if not result_path.exists():
        return False
    return result_path.stat().st_mtime > path.stat().st_mtime


def _handle_one(path, data, config, write, submit, force, timeout, scan_nb=None, write_if_dry=False):
    """One update/create target: optionally skip (fresh result + --submit,
    see _is_up_to_date), then write and/or submit depending on `write`."""
    scan_params_input = _get_default_input(data["nodes"][0], "scan_params")
    if scan_nb is None:
        scan_nb = scan_params_input["value"].get("scan_nb")

    if submit and _is_up_to_date(path, data, force):
        return _result(path, scan_nb, "skipped", "_result.h5 is newer than the workflow JSON")

    if not write:
        status = "would submit" if submit else ("would create" if write_if_dry else "would update")
        return _result(path, scan_nb, status, str(path))

    path.parent.mkdir(parents=True, exist_ok=True)
    write_workflow_json(path, data)

    if not submit:
        return _result(path, scan_nb, "created" if write_if_dry else "updated", "")

    return _submit_one(path, data, config, scan_nb, timeout)


def _submit_one(path, data, config, scan_nb, timeout):
    ewoks_config_uri = config["EWOKS"].get("EWOKS_CONFIG_URI")
    if ewoks_config_uri:
        os.environ["EWOKS_CONFIG_URI"] = ewoks_config_uri

    queue = config["EWOKS"].get("queue")
    try:
        future = submit(args=(data,), kwargs={}, queue=queue)
        future.result(timeout=timeout)
    except Exception as exc:
        logger.exception("scan %s: submission failed", scan_nb)
        return _result(path, scan_nb, "failed", str(exc))
    return _result(path, scan_nb, "submitted", f"job {getattr(future, 'uuid', '?')}")


# --------------------------------------------------------------------------
# CLI

def _print_summary(results, log_path=None):
    lines = [f"{r['status']:>12}  scan {r['scan_nb']!s:<8} {r['path'] or ''}  {r['detail']}".rstrip()
             for r in results]
    for line in lines:
        print(line)

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = ", ".join(f"{status}: {count}" for status, count in sorted(counts.items()))
    print(f"\n{len(results)} scan(s) - {summary}")

    if log_path:
        with open(log_path, "a") as f:
            f.write("\n".join(lines))
            f.write(f"\n{len(results)} scan(s) - {summary}\n")

    return counts


def _add_common_arguments(parser):
    parser.add_argument("--config", required=True, help="Path to the corrected config_mlgid.yaml")
    parser.add_argument("--write", action="store_true",
                        help="Actually write the workflow JSON(s) - dry run (print only) otherwise")
    parser.add_argument("--submit", action="store_true",
                        help="Also submit each job to EWOKS.queue (only if --write is also given - "
                             "otherwise prints what would be submitted)")
    parser.add_argument("--force", action="store_true",
                        help="With --submit: resubmit even if _result.h5 is newer than the workflow JSON")
    parser.add_argument("--timeout", type=float, default=3600,
                        help="With --submit: seconds to wait for each job's result (default: %(default)s)")
    parser.add_argument("--log", help="Append a run log to this file, in addition to stdout")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mlgidfly-workflows",
        description="Create/update mlgidFLY reprocessing workflow JSONs, optionally submitting them.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    update_parser = subparsers.add_parser(
        "update", help="Rewrite existing workflow JSONs with a corrected config"
    )
    update_parser.add_argument(
        "paths", nargs="+", help="Workflow JSON file(s), directory/directories (searched recursively "
                                 "for workflows/*.json), and/or glob pattern(s)"
    )
    _add_common_arguments(update_parser)

    create_parser = subparsers.add_parser(
        "create", help="Write fresh workflow JSONs for finished scans, from their raw data file"
    )
    create_parser.add_argument("--raw", required=True, help="Path to the raw BLISS dataset .h5 file")
    create_parser.add_argument("--scans", nargs="+", required=True, metavar="N|N-M",
                               help="Scan numbers to create, e.g. 6 7 8 or 6-30 (or a mix)")
    create_parser.add_argument("--skip", nargs="+", metavar="N|N-M", default=[],
                               help="Scan numbers to exclude from --scans, e.g. for alignment blocks "
                                    "in an in-situ series")
    _add_common_arguments(create_parser)

    return parser


def run_cli(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == "update":
        results = update_workflows(args.paths, args.config, write=args.write, submit=args.submit,
                                   force=args.force, timeout=args.timeout)
    else:
        scans = sorted(set(parse_scan_tokens(args.scans)) - set(parse_scan_tokens(args.skip)))
        results = create_workflows(args.raw, scans, args.config, write=args.write, submit=args.submit,
                                   force=args.force, timeout=args.timeout)

    counts = _print_summary(results, log_path=args.log)
    return 1 if counts.get("failed") else 0


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
