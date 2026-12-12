from pathlib import Path

from ewoksutils.task_utils import task_inputs
from ewoksjob.client import submit
import os


from .config import make_full_paths, save_scan
from .fs_utils import make_subfolders, find_smpl_metadata, resolve_env_dirs, to_json_safe

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")

def submit_mlgid_pipeline(scan_info: dict, scan_key, config: dict, engine: str = None,
                           wait: bool = True, **engine_options):
    """Build and submit the mlgid ewoks workflow for one scan.

    `wait` only matters in queued mode (EWOKS.EWOKS_CONFIG_URI set): when
    True (default), blocks until the Celery worker finishes the whole scan
    and returns its result - unchanged from before. When False, returns the
    ewoksjob future right after submission, without waiting - for a caller
    (e.g. a BLISS scan hook, or a listener) that must not stall while the
    scan is still running; the worker then processes frames live as they
    arrive, independently of the caller. Local execution (EWOKS_CONFIG_URI
    unset) has no worker to hand off to, so it always runs the whole
    pipeline synchronously regardless of `wait`.
    """
    config = make_full_paths(config)

    if engine is None:
        engine = config['EWOKS'].get('engine')

    if config['EWOKS'].get('save_scan_info', False):
        save_scan(
            scan_info,
            scan_key,
            resolve_env_dirs(config)['config_dir'],
            scan_number=scan_info.get('scan_nb', 'unknown'),
        )

    scan_params = set_scan_params(scan_info, scan_key, config)

    inputs = task_inputs(task_identifier="main", inputs={'config': to_json_safe(config),
                                                         'scan_params': scan_params}
                         )
    kwargs = {
        "inputs": inputs, "upload_parameters": None, "convert_destination": scan_params['convert_destination']
    }
    if engine is not None:
        kwargs["engine"] = engine
    kwargs.update(config['EWOKS'].get('engine_options') or {})
    kwargs.update(engine_options)

    workflow = {
        "graph": {"id": "mlgid_workflow", "schema_version": "1.2"},
        "nodes": [
            {
                "id": "main",
                "task_type": "method",
                "task_identifier": config["EWOKS"]["task_identifier"],
            }
        ],
            "links": [],
    }

    if config['EWOKS'].get("EWOKS_CONFIG_URI") is not None:
        os.environ["EWOKS_CONFIG_URI"] =  config['EWOKS']["EWOKS_CONFIG_URI"]
        logging.info(f"Submission  to {config['EWOKS']['EWOKS_CONFIG_URI']}")
        #future = submit(args=(workflow,), kwargs=kwargs)
        future = submit(args=(workflow,), kwargs=kwargs, queue=config['EWOKS'].get('queue'))
        if not wait:
            logging.info("Not waiting for the result - job id: %s", future.uuid)
            return future
        result = future.result(timeout=None)
    else:
        logging.info("Local execution")
        from ewoks import execute_graph
        result = execute_graph(workflow, **kwargs)

    print(result)
    return result


def set_scan_params(scan_info, scan_key, config):

    scan_params = {
        "scan_key": scan_key,
        "scan_nb": scan_info["scan_nb"],
        "lima_name": config["EWOKS"]["lima_name"],
    }

    # define filenames
    scan_params["input_filename"] = scan_info['filename']
    # scan_nb in the name: a raw data file commonly holds many scans (BLISS
    # writes one file per dataset, many "<scan_nb>.1" entries inside it), so
    # without it every scan of that file would overwrite the same result file.
    raw_path = Path(str(scan_info['filename']).replace(config['ENV']['raw_dir'], config['ENV']['processed_dir']))
    scan_params["output_filename"] = str(
        raw_path.with_name(f"{raw_path.stem}_scan{scan_info['scan_nb']:04d}_result.h5")
    )
    if str(Path(scan_params["output_filename"]).parent) == str(Path(config['ENV']['base_dir']) / config['ENV']['processed_dir']):
        scan_params["output_filename"] = str(Path(scan_params["output_filename"]).parent / scan_info["name"] / Path(scan_params["output_filename"]).name)

    make_subfolders(Path(scan_params["output_filename"]).parent, ("plots", "workflows"))
    scan_params["convert_destination"] = str(Path(scan_params["output_filename"]).parent / "workflows" / f"{scan_info['name']}.json")
    config_dir = resolve_env_dirs(config)['config_dir']
    scan_params["smpl_metadata_file"] = find_smpl_metadata(config_dir / 'smpl_metadata', scan_info["name"])

    return scan_params

if __name__ == "__main__":

    import json
    repo_root = Path(__file__).resolve().parent.parent

    with open(repo_root / "esrf_scan_01KX4DXW2CDF2Z47MJ1XC2XMED.json", "r") as f:
        scan_info = json.load(f)

    from .config import load_config
    config = load_config(str(repo_root / "config_mlgid.yaml"))


    # submit_mlgid_pipeline(scan_info, "esrf_scan_01KX4DXW2CDF2Z47MJ1XC2XMED", config)
    submit_mlgid_pipeline(scan_info, None, config)
