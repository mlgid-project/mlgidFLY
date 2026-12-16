"""Manage reprocessing workflow JSONs (PROCESSED_DATA/<sample>/<dataset>/
workflows/<scan>_<type>.json) without a hand-rolled script per beamtime.

    mlgidfly-workflows list   --config config_mlgid.yaml [--sample S ...] [--title PATTERN]
    mlgidfly-workflows update <json|dir|glob>... --config config_mlgid.yaml
    mlgidfly-workflows update --sample S --config config_mlgid.yaml
    mlgidfly-workflows create --raw dataset.h5 --scans 6 7 8-30 --config config_mlgid.yaml
    mlgidfly-workflows create --sample S --title "ascan chi*" --config config_mlgid.yaml

update/create accept --write (dry run otherwise) and --submit (dry run -
prints what would be submitted - unless combined with --write).

A workflow JSON is the ewoks graph representation submit_mlgid_pipeline
(submitter.py) would write via convert_destination: one "main" node whose
default_inputs carry "config" and "scan_params" (which embeds scan_key).

Which scans are the data scans of interest (as opposed to alignment,
calibration, etc.) differs per experiment - nothing about scan titles is
hard-coded here; --title is always an explicit, user-given pattern.
"""
import argparse
import fnmatch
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


def _title_matches(title, pattern):
    """Substring match, unless `pattern` contains glob wildcards (*, ?, [),
    in which case it's an fnmatch glob (e.g. "ascan chi 0.02*")."""
    if pattern is None:
        return True
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatch(title, pattern)
    return pattern in title


# --------------------------------------------------------------------------
# reading raw BLISS files (list, create --sample/--title, update --title)

def iter_raw_scans(raw_path):
    """[(scan_nb, title), ...] sorted by scan number, for every scan entry
    in a raw BLISS dataset file - sub-scans (6.1, 6.2, ...) collapse to one
    entry per scan number, using its lowest-numbered sub-entry's title."""
    import h5py

    scans = {}
    with h5py.File(raw_path, "r", locking=False) as hf:
        for key in hf.keys():
            nb_str, sep, sub_str = key.partition(".")
            if not sep or not nb_str.isdigit() or not sub_str.isdigit():
                continue
            nb, sub = int(nb_str), int(sub_str)
            if nb in scans and sub >= scans[nb][0]:
                continue
            title_dataset = hf[key].get("title")
            title = title_dataset[()] if title_dataset is not None else ""
            if isinstance(title, bytes):
                title = title.decode()
            scans[nb] = (sub, title)
    return sorted((nb, title) for nb, (sub, title) in scans.items())


def _frame_count(raw_path, scan_nb, lima_name):
    """Number of frames of `lima_name` recorded for this scan, read from
    its NXentry's flat "measurement" group - None (printed as "-") if the
    scan or that detector isn't in the file."""
    import h5py

    with h5py.File(raw_path, "r", locking=False) as hf:
        dataset = hf.get(f"{scan_nb}.1/measurement/{lima_name}")
        return len(dataset) if dataset is not None else None


def _select_scans(scans_by_nb, scan_tokens, title_pattern, skip_tokens=None):
    """scans_by_nb: {scan_nb: title}. -> (selected_nbs, errors). A scan
    number explicitly requested via `scan_tokens` but absent from the file
    is reported as an error, not silently dropped; defaulting to every
    scan in the file (scan_tokens falsy) never errors. --title then
    filters whichever set that leaves - no match is just "not selected",
    not an error."""
    errors = []
    if scan_tokens:
        candidates = []
        for nb in parse_scan_tokens(scan_tokens):
            if nb in scans_by_nb:
                candidates.append(nb)
            else:
                errors.append(f"scan {nb} not found")
    else:
        candidates = sorted(scans_by_nb)

    if skip_tokens:
        skip = set(parse_scan_tokens(skip_tokens))
        candidates = [nb for nb in candidates if nb not in skip]

    selected = [nb for nb in candidates if _title_matches(scans_by_nb[nb], title_pattern)]
    return selected, errors


# --------------------------------------------------------------------------
# sample/dataset discovery

def _resolve_named_dirs(root, names, is_valid, kind):
    """Resolve `names` (or, if falsy, every subdirectory of `root`) under
    `root` to existing, is_valid() directories. Yields (name, path, error) -
    error is None on success; a requested name that doesn't resolve to a
    valid directory is reported, not raised."""
    if names:
        candidates = [(name, root / name) for name in names]
    else:
        candidates = sorted((p.name, p) for p in root.iterdir()) if root.is_dir() else []
    for name, path in candidates:
        if path.is_dir() and is_valid(path):
            yield name, path, None
        else:
            yield name, None, f"{kind} not found: {path}"


def discover_raw_datasets(config, samples=None, datasets=None):
    """Yield (sample, dataset, raw_path, error) for every dataset under
    ENV.base_dir/ENV.raw_dir/<sample>/<dataset>/<dataset>.h5. samples=None
    means every sample dir found under raw_dir; likewise datasets=None
    means every dataset dir (one containing a matching .h5) per sample."""
    raw_root = Path(config["ENV"]["base_dir"]) / config["ENV"]["raw_dir"]
    for sample, sample_dir, error in _resolve_named_dirs(raw_root, samples, lambda p: True, "sample"):
        if error:
            yield sample, None, None, error
            continue
        is_dataset = lambda p: (p / f"{p.name}.h5").is_file()
        for dataset, dataset_dir, error in _resolve_named_dirs(sample_dir, datasets, is_dataset, "dataset"):
            if error:
                yield sample, dataset, None, f"{sample}: {error}"
            else:
                yield sample, dataset, dataset_dir / f"{dataset}.h5", None


# --------------------------------------------------------------------------
# list

def list_scans(config_path, samples=None, datasets=None, scan_tokens=None, title_pattern=None):
    """list --config [--sample ...] [--dataset ...] [--scans ...] [--title]:
    one row per matching scan (sample, dataset, scan_nb, title, frame
    count, whether a workflow JSON/_result.h5 already exist), plus a list
    of skip reasons for anything that couldn't be resolved."""
    config = make_full_paths(load_config(config_path))
    lima_name = config["EWOKS"]["lima_name"]

    rows = []
    errors = []
    for sample, dataset, raw_path, error in discover_raw_datasets(config, samples, datasets):
        if error:
            errors.append(error)
            continue
        try:
            scans_by_nb = dict(iter_raw_scans(raw_path))
        except OSError as exc:
            errors.append(f"{sample}/{dataset}: {exc}")
            continue

        selected, scan_errors = _select_scans(scans_by_nb, scan_tokens, title_pattern)
        errors.extend(f"{sample}/{dataset}: {e}" for e in scan_errors)

        for nb in selected:
            try:
                frames = _frame_count(raw_path, nb, lima_name)
            except OSError:
                frames = None
            workflows_dir, result_path = _processed_paths(raw_path, nb, config)
            has_workflow = workflows_dir is not None and workflows_dir.is_dir() and any(
                workflows_dir.glob(f"{nb}_*.json")
            )
            has_result = result_path is not None and result_path.exists()
            rows.append({
                "sample": sample, "dataset": dataset, "scan_nb": nb, "title": scans_by_nb[nb],
                "frames": frames, "has_workflow": has_workflow, "has_result": has_result,
            })
    return rows, errors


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


def _title_for_workflow_json(path):
    """The raw file's title for the scan a workflow JSON was built from -
    None (never guessed to match --title) if the JSON or its raw file
    can't be read."""
    try:
        data = load_workflow_json(path)
        scan_params = _get_default_input(data["nodes"][0], "scan_params")["value"]
        scans_by_nb = dict(iter_raw_scans(scan_params["input_filename"]))
        return scans_by_nb.get(scan_params["scan_nb"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def find_workflow_jsons_by_name(config_path, samples, datasets=None, scan_tokens=None, title_pattern=None):
    """update --sample [--dataset] [--scans] [--title]: resolve to existing
    workflow JSON paths under ENV.base_dir/ENV.processed_dir, reporting
    (not raising) missing samples/datasets/scan numbers. --title is
    checked against the *raw* file's title (not saved in the workflow
    JSON itself), via _title_for_workflow_json.

    Unlike discover_raw_datasets (raw files should always exist if named
    correctly), a sample/dataset simply not existing yet under
    ENV.processed_dir just means "nothing processed yet" here, not a
    typo - so this walks directories directly instead of
    _resolve_named_dirs, and folds a missing directory into the same "no
    workflow JSONs found" message a dataset with an empty workflows/
    would also get."""
    config = make_full_paths(load_config(config_path))
    processed_root = Path(config["ENV"]["base_dir"]) / config["ENV"]["processed_dir"]

    paths = []
    errors = []

    if samples:
        sample_pairs = [(s, processed_root / s) for s in samples]
    elif processed_root.is_dir():
        sample_pairs = sorted((p.name, p) for p in processed_root.iterdir() if p.is_dir())
    else:
        sample_pairs = []

    for sample, sample_dir in sample_pairs:
        if datasets:
            dataset_pairs = [(d, sample_dir / d) for d in datasets]
        elif sample_dir.is_dir():
            dataset_pairs = sorted((p.name, p) for p in sample_dir.iterdir() if p.is_dir())
        else:
            errors.append(f"{sample}: no workflow JSONs found (nothing processed for this sample yet?)")
            continue

        for dataset, dataset_dir in dataset_pairs:
            by_nb = {}
            workflows_dir = dataset_dir / "workflows"
            if workflows_dir.is_dir():
                for p in sorted(workflows_dir.glob("*.json")):
                    nb_str = p.stem.split("_", 1)[0]
                    if nb_str.isdigit():
                        by_nb.setdefault(int(nb_str), []).append(p)

            if scan_tokens:
                candidate_nbs = []
                for nb in parse_scan_tokens(scan_tokens):
                    if nb in by_nb:
                        candidate_nbs.append(nb)
                    else:
                        errors.append(f"{sample}/{dataset}: no workflow JSON for scan {nb}")
            else:
                candidate_nbs = sorted(by_nb)
                if not candidate_nbs:
                    errors.append(f"{sample}/{dataset}: no workflow JSONs found")

            for nb in candidate_nbs:
                for path in by_nb[nb]:
                    if title_pattern is not None:
                        title = _title_for_workflow_json(path)
                        if title is None:
                            errors.append(f"{path}: could not read title from its raw file")
                            continue
                        if not _title_matches(title, title_pattern):
                            continue
                    paths.append(path)
    return paths, errors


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


def _processed_paths(raw_path, scan_nb, config, name=None):
    """(workflows_dir, result_h5_path) for a scan - the same path
    arithmetic submitter.set_scan_params uses, without creating any
    folders (list is read-only; create/update use set_scan_params itself
    for the real thing, which also creates plots/workflows as a side
    effect). Returns (None, None) for the one layout this can't resolve
    without a scan name (the raw file directly in ENV.raw_dir, with no
    per-dataset subfolder) when `name` isn't given - not a layout the
    --sample/--dataset selectors (or list) ever produce."""
    processed_path = Path(str(raw_path).replace(config["ENV"]["raw_dir"], config["ENV"]["processed_dir"]))
    result_path = processed_path.with_name(f"{processed_path.stem}_scan{scan_nb:04d}_result.h5")
    flat_root = Path(config["ENV"]["base_dir"]) / config["ENV"]["processed_dir"]
    if str(result_path.parent) == str(flat_root):
        if name is None:
            return None, None
        result_path = result_path.parent / name / result_path.name
    return result_path.parent / "workflows", result_path


def _scan_type_from_raw_file(raw_path, scan_nb):
    """BLISS records a scan's macro invocation in its NXentry title (e.g.
    "loopscan 10 1") - the first word is the scan type. BLISS records a
    dscan as "ascan" there too, so this is best-effort, used only when no
    existing workflow JSON already names this scan correctly."""
    scans_by_nb = dict(iter_raw_scans(raw_path))
    if scan_nb not in scans_by_nb:
        raise ValueError(f"scan {scan_nb} not found in {raw_path} (no entry {scan_nb}.1)")
    words = scans_by_nb[scan_nb].split()
    return words[0] if words else "scan"


def _resolve_scan_name(raw_path, scan_nb, config):
    """<scan_nb>_<type>, reusing an already-existing workflow JSON's name
    for this scan number if there is one (the type can't always be read
    back reliably from the raw file - see _scan_type_from_raw_file)."""
    workflows_dir, _ = _processed_paths(raw_path, scan_nb, config)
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


def _create_one(raw_path, scan_nb, config, write, submit, force, timeout):
    try:
        name = _resolve_scan_name(raw_path, scan_nb, config)
        scan_info = {"filename": str(raw_path), "scan_nb": scan_nb, "name": name}
        scan_params = set_scan_params(scan_info, None, config)
    except (OSError, ValueError, KeyError) as exc:
        return _result(None, scan_nb, "failed", str(exc))

    data = build_workflow_data(scan_params, config, config["EWOKS"]["task_identifier"])
    path = Path(scan_params["convert_destination"])
    return _handle_one(path, data, config, write=write, submit=submit, force=force,
                       timeout=timeout, scan_nb=scan_nb, write_if_dry=True)


def create_workflows(raw_path, scan_numbers, config_path, write=False, submit=False,
                      force=False, timeout=3600):
    """create --raw --scans --config: build a fresh workflow JSON per scan
    number, like submit_mlgid_pipeline would, without ever submitting
    (unless --submit is also given). Returns one result record per scan."""
    raw_path = str(Path(raw_path).resolve())
    config = make_full_paths(load_config(config_path))
    return [_create_one(raw_path, nb, config, write, submit, force, timeout) for nb in scan_numbers]


def create_workflows_by_name(config_path, samples, datasets=None, scan_tokens=None, title_pattern=None,
                              skip_tokens=None, write=False, submit=False, force=False, timeout=3600):
    """create --sample [--dataset] [--scans] [--title] [--skip]: like
    create_workflows, but over every scan of every matching dataset that
    passes --scans/--title, across one or more samples. At least one of
    scan_tokens/title_pattern is required, so nothing is created by
    accident - raises ValueError otherwise."""
    if not scan_tokens and not title_pattern:
        raise ValueError("create --sample needs --scans and/or --title, so nothing is created by accident")

    config = make_full_paths(load_config(config_path))
    results = []
    for sample, dataset, raw_path, error in discover_raw_datasets(config, samples, datasets):
        if error:
            results.append(_result(None, None, "skipped", error))
            continue
        try:
            scans_by_nb = dict(iter_raw_scans(raw_path))
        except OSError as exc:
            results.append(_result(str(raw_path), None, "skipped", f"{sample}/{dataset}: {exc}"))
            continue

        selected, scan_errors = _select_scans(scans_by_nb, scan_tokens, title_pattern, skip_tokens)
        for e in scan_errors:
            results.append(_result(str(raw_path), None, "skipped", f"{sample}/{dataset}: {e}"))
        for nb in selected:
            results.append(_create_one(raw_path, nb, config, write, submit, force, timeout))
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

def _print_list(rows, errors):
    for r in rows:
        frames = r["frames"] if r["frames"] is not None else "-"
        workflow = "workflow" if r["has_workflow"] else "-"
        result = "result" if r["has_result"] else "-"
        print(f"{r['sample']:<16} {r['dataset']:<20} {r['scan_nb']:<6} "
              f"{workflow:<9} {result:<7} frames={frames!s:<6} {r['title']}")
    for e in errors:
        print(f"    skipped  {e}")
    tail = f", {len(errors)} skipped" if errors else ""
    print(f"\n{len(rows)} scan(s){tail}")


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


def _add_selector_arguments(parser, scans_help):
    parser.add_argument("--sample", nargs="+", help="Sample name(s), e.g. for ENV.raw_dir/<sample>/")
    parser.add_argument("--dataset", nargs="+",
                        help="Dataset name(s) within --sample (default: every dataset of the sample)")
    parser.add_argument("--scans", nargs="+", metavar="N|N-M", help=scans_help)
    parser.add_argument("--title", metavar="PATTERN",
                        help="Only scans whose title matches this substring or glob "
                             "(e.g. 'ascan chi 0.02*')")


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

    list_parser = subparsers.add_parser(
        "list", help="List scans and whether they already have a workflow JSON/_result.h5"
    )
    list_parser.add_argument("--config", required=True, help="Path to config_mlgid.yaml")
    _add_selector_arguments(list_parser, scans_help="Only these scan numbers, e.g. 6 7 8 or 6-30")

    update_parser = subparsers.add_parser(
        "update", help="Rewrite existing workflow JSONs with a corrected config"
    )
    update_parser.add_argument(
        "paths", nargs="*", default=[],
        help="Workflow JSON file(s), directory/directories (searched recursively for "
             "workflows/*.json), and/or glob pattern(s) - alternative to --sample"
    )
    _add_selector_arguments(update_parser, scans_help="Only these scan numbers, e.g. 6 7 8 or 6-30")
    _add_common_arguments(update_parser)

    create_parser = subparsers.add_parser(
        "create", help="Write fresh workflow JSONs for finished scans, from their raw data file"
    )
    create_parser.add_argument("--raw", help="Path to the raw BLISS dataset .h5 file")
    create_parser.add_argument(
        "--scans", nargs="+", metavar="N|N-M",
        help="Scan numbers, e.g. 6 7 8 or 6-30 - required with --raw; with --sample, "
             "defaults to every scan matching --title"
    )
    create_parser.add_argument("--skip", nargs="+", metavar="N|N-M", default=[],
                               help="Scan numbers to exclude, e.g. for alignment blocks "
                                    "in an in-situ series")
    create_parser.add_argument("--sample", nargs="+", help="Sample name(s) - alternative to --raw")
    create_parser.add_argument("--dataset", nargs="+",
                               help="Dataset name(s) within --sample (default: every dataset)")
    create_parser.add_argument("--title", metavar="PATTERN",
                               help="With --sample: only scans whose title matches this substring "
                                    "or glob (e.g. 'ascan chi 0.02*')")
    _add_common_arguments(create_parser)

    return parser


def run_cli(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        rows, errors = list_scans(args.config, samples=args.sample, datasets=args.dataset,
                                  scan_tokens=args.scans, title_pattern=args.title)
        _print_list(rows, errors)
        return 1 if errors and not rows else 0

    if args.command == "update":
        if bool(args.paths) == bool(args.sample):
            parser.error("update: give either paths or --sample, not both or neither")
        if args.sample:
            paths, name_errors = find_workflow_jsons_by_name(
                args.config, args.sample, datasets=args.dataset,
                scan_tokens=args.scans, title_pattern=args.title,
            )
        else:
            paths, name_errors = args.paths, []
        pre_results = [_result(None, None, "skipped", e) for e in name_errors]
        results = pre_results + update_workflows(paths, args.config, write=args.write, submit=args.submit,
                                                  force=args.force, timeout=args.timeout)

    else:  # create
        if bool(args.raw) == bool(args.sample):
            parser.error("create: give either --raw or --sample, not both or neither")
        if args.raw:
            if not args.scans:
                parser.error("create --raw needs --scans")
            scans = sorted(set(parse_scan_tokens(args.scans)) - set(parse_scan_tokens(args.skip)))
            results = create_workflows(args.raw, scans, args.config, write=args.write, submit=args.submit,
                                       force=args.force, timeout=args.timeout)
        else:
            if not args.scans and not args.title:
                parser.error("create --sample needs --scans and/or --title")
            results = create_workflows_by_name(
                args.config, args.sample, datasets=args.dataset, scan_tokens=args.scans,
                title_pattern=args.title, skip_tokens=args.skip, write=args.write, submit=args.submit,
                force=args.force, timeout=args.timeout,
            )

    counts = _print_summary(results, log_path=args.log)
    return 1 if counts.get("failed") else 0


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
