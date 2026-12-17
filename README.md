# mlgidFLY

![mlgidFLY logo](docs/images/mlgidfly_logo.jpg)

`mlgidFLY` is an EWOKS task that processes GIWAXS/GID detector images frame by
frame while a scan runs. For each frame it:

1. reads the raw image, live from Bliss/blissdata memory or from a file,
2. converts it to reciprocal space / polar coordinates with `pygid`,
3. optionally runs ML peak detection (`mlgiddetect`), peak fitting (`pygidfit`)
   and CIF matching (`mlgidmatch`),
4. tracks fitted peaks across frames and alerts when a structure appears or
   disappears,
5. saves results (and optional plots) to a NeXus file with experiment metadata.

Everything is configured in one YAML file, `config_mlgid.yaml`.

Beamline-specific setup: [ESRF ID10](mlgidfly/examples/README_ID10.md).

## Installation

```bash
git clone https://github.com/mlgid-project/mlgidFLY.git
cd mlgidFLY
pip install -e .              # submitting jobs (e.g. a BLISS machine)
pip install -e ".[worker]"    # the machine that runs the processing
```

The base install only needs the [EWOKS](https://ewoksfordevs.readthedocs.io/en/stable/)
client stack (`ewoks`, `ewoksjob`, `ewoksutils`) and `pyyaml`. The `worker` extra adds
[`pygid`](https://github.com/mlgid-project/pygid),
[`mlgidbase`](https://github.com/mlgid-project/mlgidBASE) (with
[`mlgiddetect`](https://github.com/mlgid-project/mlgidDETECT),
[`pygidfit`](https://github.com/mlgid-project/pygidFIT),
[`mlgidmatch`](https://github.com/mlgid-project/mlgidMATCH) and PyTorch), `silx` and
`ewoksdata`. Reinstall after pulling a version that adds console scripts
(e.g. `mlgidfly-workflows`).

## Setting up EWOKS

`mlgidFLY` is one EWOKS task (`mlgidfly.executor.main`), submitted as a single-node
workflow by `submitter.submit_mlgid_pipeline`. `EWOKS.EWOKS_CONFIG_URI` selects how it runs:

- **unset**: locally and synchronously via `ewoks.execute_graph` (development).
- **set** (a Celery config file or a `beacon:///...` URI): queued with
  `ewoksjob.client.submit` to a Celery worker consuming `EWOKS.queue`.

`submit_mlgid_pipeline` waits for the result by default. Pass `wait=False` from a scan
hook or listener: it returns the `ewoksjob` future right away and the worker processes
frames live while the scan runs. Local execution is always synchronous.

`EWOKS.engine` (`"core"`, `"dask"`, `"ppf"`) selects the ewoks engine;
`EWOKS.engine_options` passes engine kwargs (e.g. `{pool_type: "thread"}` for `"ppf"`,
`{scheduler: "multithreading"}` for `"dask"`; their multiprocessing defaults cannot
spawn processes inside a Celery prefork worker). For broker/worker setup see the
[EWOKS documentation](https://ewoksfordevs.readthedocs.io/en/stable/#/70).

### Worker settings

```bash
ewoksjob --config=<celeryconfig> worker --pool=threads -Q <queue> --concurrency=1 --prefetch-multiplier=1
```

- `--pool=threads`: one long-lived process, so packages and the detection model load
  once, on the first job.
- `--concurrency=1`: one job at a time. The default is one per CPU core, and each job
  holds full frames and coordinate matrices in memory.
- `--prefetch-multiplier=1`: waiting jobs stay in the queue instead of being taken in
  advance.

Restart the worker after updating the code: a running process keeps what it imported.

### Local development

```bash
redis-server
ewoksjob --config=<path-to>.celeryconfig_redis worker
FLOWER_UNAUTHENTICATED_API=true ewoksjob --config=<path-to>.celeryconfig_redis monitor   # http://127.0.0.1:5555
```

with `EWOKS.EWOKS_CONFIG_URI` pointing at the same `celeryconfig_redis.py`.

### Example: lab source with BLISS (Xeuss 2.0, Uni Tübingen)

- A listener process (not part of mlgidFLY) watches BLISS for new scans flagged in
  `scan_info` (e.g. `{"trigger_workflow": True}`), builds `scan_params` like
  `submitter.set_scan_params` and submits with `ewoksjob.client.submit` without waiting.
- BLISS macros wrap `loopscan`/`ascan`/`sct` to set that flag; nothing is installed
  into the BLISS environment.
- The processing stack (`pip install -e ".[worker]"`) lives in its own conda env with
  its own Celery Redis, separate from the BLISS data Redis.
- supervisor runs the worker, Flower and the listener.
- A detector that is a counter rather than a Lima image needs `EWOKS.lima_name` set to
  the counter and `EWOKS.memory_reader_function` pointing to a reader such as
  `user_extensions.iter_bliss_scan_data_from_memory_Xeuss`.

## Quick start

```bash
python -m mlgidfly.config docs/config_mlgid.yaml   # validate ENV, create config_dir
```

```python
from mlgidfly.config import load_config
from mlgidfly.submitter import submit_mlgid_pipeline

config = load_config("docs/config_mlgid.yaml")
submit_mlgid_pipeline(scan_info, scan_key, config)
```

`scan_info` needs `filename`, `scan_nb` and `name` (used for the output path and
folders). `scan_key` is the Bliss scan key for live reading, or `None` to read from file.

## Reprocessing finished scans

Each processed scan has a workflow JSON at
`PROCESSED_DATA/<sample>/<dataset>/workflows/<scan>_<type>.json`. To rerun one:

```bash
ewoks execute <file>.json -p scan_key=null
ewoks submit  <file>.json -c queue=<queue> -p scan_key=null --wait 3600
```

`-p scan_key=null` reads frames from the raw file; without it the saved `scan_key` is
used, and if that scan is no longer in Bliss memory the task falls back to the file.

For many scans use `mlgidfly-workflows` (or `python -m mlgidfly.workflows`). It finds
raw files as `ENV.base_dir/ENV.raw_dir/<sample>/<dataset>/<dataset>.h5`.

```bash
# scans with title, frame count, existing workflow/result
mlgidfly-workflows list --config config_mlgid.yaml --sample sample1

# workflow JSONs for scans that have none (--scans and/or --title required)
mlgidfly-workflows create --config config_mlgid.yaml --sample sample1 --title "ascan chi*" --write
mlgidfly-workflows create --config config_mlgid.yaml --raw dataset.h5 --scans 6 7 8-30 --skip 20-22 --write

# rewrite existing JSONs with a corrected config
mlgidfly-workflows update --config config_mlgid.yaml --sample sample1 sample2 --write

# also submit, one job at a time
mlgidfly-workflows update --config config_mlgid.yaml --sample sample1 --write --submit --log reprocess.log
```

- Selectors: `--sample` (several allowed), `--dataset` (default: all datasets),
  `--scans N N-M`, `--skip`, `--title` (substring or glob). Which scans are data
  differs per experiment; check with `list`.
- `update` keeps `scan_params`, sets `scan_key` to null and drops `graph.requirements`
  (a `pip freeze` that can contain credentials).
- Without `--write` nothing is changed. `--submit` skips scans whose `_result.h5` is
  newer than the JSON; `--force` resubmits them.
- Unresolved samples, datasets or scans are reported as skipped with the reason.

## Architecture

```
config_mlgid.yaml
        |
        v
  submitter.py            builds the ewoks workflow and submits/executes it
        |
        v
  executor.py             ewoks task: loops over frames, postprocessing() at the end
        |
        v
  mlgid_prod.py           per frame: motors/metadata, pygid geometry, conversions
        |
   +----+----------------------+
   |                           |
   v                           v
pygid_utils.py           mlgidBASE_untils.py
  - pygid conversions       - mlgidDETECT / pygidFIT / mlgidMATCH
  - matrix caching          - live peak tracking -> finalize_peak_tracking
  - postprocessing
   |                           |
   +---------------------------+
                |
                v
        NeXus .h5 file (+ plots, tracked-peaks table)
```

`user_extensions/` holds beamline-specific readers (image, incidence angle, motors),
referenced from the config by dotted path. `closed_loop_by_tracking.check_return` runs
every frame and reports structures appearing or disappearing.

## Configuration reference

`config_mlgid.yaml` has three sections: `ENV` (paths), `EWOKS` (submission), `MLGID`
(processing). Fields are commented in the shipped file; this section covers the rest.

### `ENV`

| Field | Meaning |
|---|---|
| `base_dir` | Experiment root folder. |
| `config_dir` | Relative to `base_dir`. Holds mask, poni, detection and matching files, plus `matrices/`, `smpl_metadata/`, `info/` (created by `setup_env`). |
| `raw_dir` / `processed_dir` | Relative to `base_dir`. Output = input path with `raw_dir` replaced by `processed_dir`, named `<name>_scan<NNNN>_result.h5`. |
| `redis_url` / `beacon_url` | Bliss access (live mode). |

`setup_env(config)` checks the folders and warns about missing input files. It is not
called by `submitter.py`; run it (or `python -m mlgidfly.config`) after config changes.

### `EWOKS`

| Field | Meaning |
|---|---|
| `task_identifier` | `"mlgidfly.executor.main"`. |
| `engine` / `engine_options` | See [Setting up EWOKS](#setting-up-ewoks). |
| `EWOKS_CONFIG_URI` | Celery config; unset = local execution. |
| `queue` | Celery queue (queued mode). |
| `lima_name` | Detector to read. |
| `data_reader_function` / `memory_reader_function` | `"module.function"` or `null`; see [Custom reader functions](#custom-reader-functions). |
| `retry_timeout_memory` / `retry_timeout_file` / `retry_period` | Frame-read retries (seconds). |
| `save_scan_info` | Save `scan_info` to `config_dir/info/<scan_key>.json`. |

### `MLGID.pygid`

Detector geometry (`mask_path`, `poni_path`, `flipud`/`fliplr`/`transp`,
`hor_positive`/`vert_positive`, `angle_of_incidence_motor`/`angle_of_incidence_reader`)
and `conversions`: twelve switchable `pygid.Conversion` methods (2D q-space, 2D polar
and four 1D profiles, each plain and `_gid`). Each has `run`, `entry` (HDF5 group) and
the parameters of its pygid method. A 1D profile can be a list of such mappings, each
with its own `entry`; the 2D types must stay single mappings. `is_lisa: true` selects
the [LISA geometry](#lisa-diffractometer-setup).

### `MLGID.mlgidDETECT` / `MLGID.pygidFIT` / `MLGID.mlgidMATCH`

`run` switches plus method parameters. `mlgidMATCH.peaks_type`/`threshold` are parallel
lists (e.g. `["rings", "segments"]` / `[0.8, 0.5]`); results are merged per frame.

With `mlgidDETECT.run: true`, `det2q_gid` is not run separately: detection saves the
q-space image with its results, and peak tracking writes into the same group. Group
name: `conversions.det2q_gid.entry`, else `MLGID.pygid.entry`, else `"entry"`. The
detection polar image (`mlgidDETECT.save_polar`) goes to `mlgidDETECT.entry_polar`
(default `"entry_polar"`).

### `MLGID.peak_tracking`

| Field | Meaning |
|---|---|
| `run` | On/off. |
| `threshold` | IoU threshold to link a peak to a track. |
| `window_size` | Frames back to compare against; `null` = whole scan (cost grows with scan length). |
| `length` | Minimum track length kept at scan end. |

### `MLGID.visualization` / `MLGID.metadata`

`visualization` sets plot style and `png_every_n_frames`. **Without this section no
PNGs are written**, including profile plots. `metadata` fills NeXus metadata
(experiment, contributors, beamtime, techniques); `beamtime_info` can be read from a
DESY `beamtime-metadata-*.json` with `config.read_beamtime_information_from_json`.

## Peak tracking & closed-loop monitoring

`mlgidBASE_untils._track_peaks` links each frame's peaks to recent ones as they arrive
(incremental union-find over a windowed IoU comparison), so the per-frame cost stays
constant. Set `window_size` (e.g. `5`); `null` compares against all previous peaks.

At scan end `finalize_peak_tracking` (from `pygid_utils.postprocessing`) builds the
tracked-peaks table, assigns CIFs by majority vote, and saves it with
`mlgidbase.save_tracked_peaks`.

`user_extensions/closed_loop_by_tracking.check_return` checks the live state every
frame: a structure with `>= MIN_MATCHED_PEAKS` matched peaks over `> MIN_FRAMES`
frames logs "new structure found" (once); `>= MIN_FRAMES` consecutive frames without a
match logs "structure disappeared" and resets its evidence.

## LISA diffractometer setup

LISA orients the sample with three motors that can change every frame.
`MLGID.pygid.is_lisa: true` switches geometry handling to `user_extensions/lisa.py`:

- `get_lisa_ExpParams` reads `alpha`/`beta`/`stth` every frame and combines them with
  the poni detector tilt via `pygid.calc_rots`.
- `apply_lisa_matrix_kwargs` takes `radial_range`/`angular_range`/`dq`/`dang` from
  `conversions.det2pol` (there is no `det2q_gid` box to derive them from).
- Motor paths (`LISA_MOTORS`), their reader (`LISA_MOTORS_READER`) and the offset
  (`BETA_ALIGN`) are constants in `lisa.py`.
- `px_size` comes from the poni file.

The matrix cache is keyed by the full geometry, so repeated orientations reuse it.

## Custom reader functions

Four fields take a dotted path (`"module.function"`); `null` uses the default. A path
that cannot be imported raises an error.

- `EWOKS.data_reader_function` (file mode):
  `reader(filename, scan_nb, lima_names=[...], counter_names=[...], retry_timeout=..., retry_period=...)`,
  yields `{lima_name: image}`. Default: `ewoksdata.data.bliss.iter_bliss_scan_data`
  (matches Lima images and counters).
- `EWOKS.memory_reader_function` (live mode):
  `reader(scan_key, lima_names=[...], counter_names=[...], retry_timeout=..., retry_period=...)`.
  Default: `ewoksdata.data.blissdata.iter_bliss_scan_data_from_memory` (Lima streams
  only). For a counter detector see `user_extensions.iter_bliss_scan_data_from_memory_Xeuss`.
- `MLGID.pygid.angle_of_incidence_reader`:
  `reader(input_filename, scan_nb, motor_path, frame_idx)` returns a float.
- `MLGID.metadata.exp_metadata.metadata_reader`:
  `reader(input_filename, scan_nb, frame_idx, motor_dict)` returns a dict with
  `motor_dict`'s keys.

Implementations for P08, ID10 and Xeuss 2.0 are in `user_extensions/`. Incidence-angle
readers raise instead of returning a guessed value.

## Running the tests

```bash
pip install -e . --no-deps
pip install pytest pyyaml numpy h5py silx matplotlib ewoks ewoksjob ewoksutils ewoksdata
pytest tests
```

The fixture config (`tests/data/`) switches off detection, fitting and matching, and
`tests/stubs/` replaces `mlgidbase`/`mlgiddetect`, so the tests need no GPU, detector
data, worker or PyTorch.
