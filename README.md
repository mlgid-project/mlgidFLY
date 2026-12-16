# mlgidFLY

![mlgidFLY logo](docs/images/mlgidfly_logo.jpg)

`mlgidFLY` is an EWOKS task that converts raw GIWAXS/GID detector images
on-the-fly, frame by frame, as a scan runs. For each frame it:

1. reads the raw detector image (live, from a Bliss/blissdata memory
   buffer, or from a file on disk),
2. converts it to reciprocal space / polar coordinates with `pygid`,
3. optionally runs ML peak detection (`mlgiddetect`), peak
   fitting (`pygidfit`), and CIF matching against reference structures
   (`mlgidmatch`),
4. incrementally tracks fitted peaks across frames into "tracks", and
   raises a live alert when a structure is confidently identified (or
   later disappears),
5. saves the results (and plots) into a NeXus file, with experiment/
   beamtime/contributor metadata.

Everything about *what* runs and *how* is driven by one YAML file,
`config_mlgid.yaml`.

## Installation
First, clone the repository:
```bash
git clone https://github.com/mlgid-project/mlgidFLY.git
```

Then navigate to the project directory and install it:
```bash
cd mlgidFLY
pip install -e .
```

That's a **lightweight install**: just enough for `mlgidfly.config` and
`mlgidfly.submitter` to build/validate a `config_mlgid.yaml` and submit a
scan as an EWOKS job. It's what a BLISS machine needs to trigger
processing, and it pulls in only the [EWOKS](https://ewoksfordevs.readthedocs.io/en/stable/)
client stack (`ewoks`, `ewoksjob`, `ewoksutils`) and `pyyaml` - none of
`pygid`/`mlgidbase`/`mlgiddetect`/`pygidfit`/`mlgidmatch`, and none of
their own PyTorch/CUDA dependencies.

The machine that actually *runs* the pipeline (the EWOKS worker executing
`mlgidfly.executor.main`) needs the full stack instead - install the
`worker` extra there:
```bash
pip install -e ".[worker]"
```
This pulls in the rest of the `mlgid-project` ecosystem
([`pygid`](https://github.com/mlgid-project/pygid),
[`mlgidbase`](https://github.com/mlgid-project/mlgidBASE) - which in turn
pulls [`mlgiddetect`](https://github.com/mlgid-project/mlgidDETECT),
[`pygidfit`](https://github.com/mlgid-project/pygidFIT) and
[`mlgidmatch`](https://github.com/mlgid-project/mlgidMATCH)), `silx`, and
`ewoksdata`.

## Setting up EWOKS

`mlgidFLY` is itself just one EWOKS task
(`EWOKS.task_identifier: "mlgidfly.executor.main"`), submitted as a
single-node workflow by `submitter.submit_mlgid_pipeline`. Two ways to run
it, controlled by `EWOKS.EWOKS_CONFIG_URI` in `config_mlgid.yaml`:

- **Local / synchronous** (`EWOKS_CONFIG_URI` unset): runs in the calling
  process via `ewoks.execute_graph` - good for development, no broker/
  worker needed.
- **Queued** (`EWOKS_CONFIG_URI` set to a Celery config file, e.g.
  `celeryconfig_redis.py`): submits via `ewoksjob.client.submit` to a
  Celery worker consuming `EWOKS.queue`, which actually runs the task.

By default `submit_mlgid_pipeline` blocks until the whole scan has been
processed, in both modes - fine for a script, but wrong for anything that
must not stall while the scan is still running (a BLISS scan hook, a
listener triggering processing at scan start). Pass `wait=False` to
return right after submission instead, without waiting for the result;
the worker then processes frames live as they arrive from the still-
running scan, independently of the caller. `wait=False` only changes
queued-mode behavior - local execution has no worker to hand off to, so
it always runs synchronously regardless. `submit_mlgid_pipeline` returns
the task's result by default (`wait=True`); with `wait=False` in queued
mode, it returns the `ewoksjob` future instead, without waiting - call
`.result()` on it yourself later if you need the outcome.

For installing/configuring the broker and worker (Redis/Celery), and the
general EWOKS task/workflow model this package builds on, see the
[EWOKS developer documentation](https://ewoksfordevs.readthedocs.io/en/stable/#/70).
`EWOKS.engine` (`"core"`, `"dask"`, or `"ppf"`) selects which `ewoks`
execution engine runs the graph; `EWOKS.engine_options` forwards extra
engine-specific kwargs (e.g. `{pool_type: "thread"}` for `"ppf"` or
`{scheduler: "multithreading"}` for `"dask"` - both engines default to a
multiprocessing-based pool, which can't spawn child processes from inside
a Celery prefork worker).

### Minimal setup for local development (any beamline-style config)

Enough to run queued-mode against configs like `config_mlgid_ESRF.yaml` or
the LISA setup, without any site infrastructure - three terminals:

```bash
redis-server                                                    # broker + result backend
ewoksjob --config=<path-to>.celeryconfig_redis worker            # runs mlgidfly.executor.main
export FLOWER_UNAUTHENTICATED_API="true"
ewoksjob --config=<path-to>.celeryconfig_redis monitor           # Flower, http://127.0.0.1:5555
```

with `EWOKS.EWOKS_CONFIG_URI` in `config_mlgid.yaml` pointing at the same
`celeryconfig_redis.py` (`broker_url`/`result_backend` on that Redis).
This is what development and testing of mlgidFLY itself uses - it isn't a
production deployment, just the minimum needed to exercise the queued
path (`ewoksjob.client.submit`, `wait=False`, a real worker) instead of
local `execute_graph`. How a given beamline's own acquisition system
actually triggers `submit_mlgid_pipeline` for a scan is site-specific and
not something this README documents.

### Lab source example: a BLISS instrument with its own Celery worker

One real deployment pattern, run in production at a lab-source
instrument (Xeuss 2.0, Uni Tübingen) under BLISS, generalizes like this:

- A **listener** process (not part of mlgidFLY) watches BLISS's scan
  store for new scans flagged with a chosen `scan_info` key (e.g.
  `{"trigger_workflow": True}`), skips anything not relevant (not saved,
  missing the expected detector), and otherwise builds the same
  `scan_params` `submitter.set_scan_params` would and submits the ewoks
  job itself via `ewoksjob.client.submit` - **without** calling
  `submit_mlgid_pipeline`/waiting for it, so the scan isn't blocked.
- A small set of **BLISS macros** wrap the normal scan commands
  (`loopscan`, `ascan`, `sct`) to set that `scan_info` flag, so measuring
  with or without on-the-fly processing is just a different command name -
  nothing is installed into the BLISS session/environment itself.
- The actual processing stack (`pip install -e ".[worker]"` and its
  dependencies, including PyTorch) lives in a **separate environment**
  from BLISS's own (e.g. a dedicated conda env), with its own Celery
  broker/result-backend Redis - a different instance from BLISS's own
  data-store Redis, since the two serve unrelated purposes.
- **Process supervision** (Celery worker, Flower, the listener, and the
  broker if self-hosted) is handled by a process manager (e.g.
  supervisor) with its own log rotation and a oneshot system-service
  entry point for autostart at boot - restarting the worker is how code
  or config changes take effect, since `-e` keeps the worker's imports
  live but doesn't reload an already-running process.
- A detector that isn't a Lima-managed image needs `EWOKS.lima_name` set
  to its counter name and `EWOKS.memory_reader_function` pointed at a
  reader that asks for it as a counter (see [Writing a custom reader
  function](#writing-a-custom-reader-function)) - this is what
  `user_extensions.iter_bliss_scan_data_from_memory_Xeuss` exists for.

This is a real, working pattern, not a guess - but the specific services,
paths, and process manager are a site choice, not something mlgidFLY
prescribes.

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

`scan_info` is a dict with at least `filename`, `scan_nb`, and `name` (the
sample name, used to build the output path and plot/workflow folders).
`scan_key` is the Bliss scan key when reading live from memory, or `None`
when reading from a file on disk.

## Reprocessing finished scans

A saved workflow JSON (`PROCESSED_DATA/<sample>/<dataset>/workflows/<scan>_<type>.json`)
embeds `scan_key` inside its `scan_params` input, so a bare ewoks input
parameter can't override it - `executor.main` now accepts `scan_key` as its
own optional input instead, which does reach the nested value:

```bash
ewoks execute <file>.json -p scan_key=null
ewoks submit  <file>.json -c queue=mlgid -p scan_key=null --wait 3600
```

`null` forces reading from the raw file instead of (long-expired) BLISS
memory; omitting `-p scan_key=...` entirely keeps whatever `scan_key` was
saved in the JSON. (If the scan *is* still in memory but has since expired,
`executor.main` now detects that immediately and falls back to the file on
its own, without waiting out `retry_timeout_memory`.)

For reprocessing more than a handful of scans, `mlgidfly-workflows`
(installed with mlgidfly; also runnable as `python -m mlgidfly.workflows`)
replaces a hand-rolled script and manual yaml edits. Scans can be picked by
raw-file path (as before) or, more conveniently, by sample/dataset/scan
number straight from `ENV.base_dir/ENV.raw_dir/<sample>/<dataset>/<dataset>.h5` -
`--dataset` defaults to every dataset of the sample, `--scans` to every
scan. `--title` (a substring or glob, e.g. `"ascan chi 0.02*"`) picks the
real data scans out of a mixed series - which scans those are differs per
experiment, so nothing about titles is hard-coded.

```bash
# see what's there before doing anything: title, frame count, whether a
# workflow JSON/_result.h5 already exist, per scan
mlgidfly-workflows list --config config_mlgid.yaml --sample sample1

# write fresh workflow JSONs for every "ascan chi" data scan of a sample
# (across all its datasets) - --scans and/or --title is required, so
# nothing is created by accident
mlgidfly-workflows create --sample sample1 --title "ascan chi*" --config config_mlgid.yaml --write

# ...or still by raw path + explicit scan numbers, as before
mlgidfly-workflows create --raw dataset.h5 --scans 6 7 8-30 --skip 20-22 \
    --config config_mlgid.yaml --write

# rewrite existing workflow JSONs (by path, or the same --sample/--dataset/
# --scans/--title selectors) with a corrected config: keeps scan_params,
# nulls scan_key, drops graph.requirements (a pip freeze that has leaked a
# git token in the past)
mlgidfly-workflows update --sample sample1 sample2 --config config_mlgid.yaml --write

# either command: also submit (one job at a time; --force resubmits scans
# whose _result.h5 is already newer than the workflow JSON)
mlgidfly-workflows update --sample sample1 sample2 --config config_mlgid.yaml --write --submit --log reprocess.log
```

`update`/`create` default to a dry run (print what would happen) unless
`--write` is given; `--submit` without `--write` likewise only prints what
would be submitted. A sample, dataset or scan number that doesn't resolve
(typo, not yet processed, scan not in the file) is reported as skipped,
with the reason, rather than silently dropped or aborting the whole run.

## Architecture

```
config_mlgid.yaml
        |
        v
  submitter.py            builds the ewoks workflow and submits/executes it
        |
        v
  executor.py              ewoks task entry point, loops over every frame,
        |                  then postprocessing() once at the end
        v
  mlgid_prod.py             per-frame orchestration: reads motors/metadata,
        |                   builds the pygid geometry, dispatches conversions
        |
   +----+----------------------+
   |                            |
   v                            v
pygid_utils.py           mlgidBASE_untils.py
  - pygid conversions       - mlgidDETECT / pygidFIT / mlgidMATCH
  - matrix caching          - live peak tracking (_track_peaks)
  - postprocessing            -> finalize_peak_tracking at scan end
   |                            |
   +----------------------------+
                |
                v
        NeXus .h5 file + plots, tracked-peaks table
```

`user_extensions/` holds beamline-specific hooks (image reader, incidence-
angle reader, motor reader), referenced from `config_mlgid.yaml` by dotted
path - see [Writing a custom reader function](#writing-a-custom-reader-function).
`closed_loop_by_tracking.check_return` runs once per frame from
`executor.main`, watching the live tracking state for a structure appearing
or disappearing (see [Peak tracking](#peak-tracking--closed-loop-monitoring)).

## Configuration reference

All configuration lives in `config_mlgid.yaml`: `ENV` (filesystem layout),
`EWOKS` (job submission), `MLGID` (everything about the actual processing).
The shipped `config_mlgid.yaml` has every field commented inline - this
section covers what's not obvious from the file itself.

### `ENV`

| Field | Meaning |
|---|---|
| `base_dir` | Root folder for the experiment. |
| `config_dir` | Relative to `base_dir`; holds `mask_path`/`poni_path`/detection & matching config files, plus `matrices/`, `smpl_metadata/`, `info/` (auto-created by `setup_env`). |
| `raw_dir` / `processed_dir` | Relative to `base_dir`. Output paths are built by substring-replacing `raw_dir` with `processed_dir/<sample name>` in the input filename, with the scan number appended to the result filename (`<name>_scan<NNNN>_result.h5`) - a raw data file commonly holds many scans (e.g. BLISS writes one file per dataset, many scans inside it), so without the scan number every scan of that file would overwrite the same result file. |
| `redis_url` / `beacon_url` | Bliss device access (live mode only). |

Call `setup_env(config)` (`config.py`) before running to validate
`base_dir`/`raw_dir`/`processed_dir` exist and get upfront warnings about
missing `mask_path`/`poni_path`/detection/matching config files - note this
isn't called automatically by `submitter.py`, so call it yourself once
per deployment (or whenever `config_mlgid.yaml` changes).

### `EWOKS`

| Field | Meaning |
|---|---|
| `task_identifier` | The ewoks task to run - `"mlgidfly.executor.main"`. |
| `engine` / `engine_options` | See [Setting up EWOKS](#setting-up-ewoks). |
| `EWOKS_CONFIG_URI` | Celery config file; unset = local/synchronous execution. |
| `queue` | Celery queue name (queued mode only). |
| `lima_name` | Detector name to read. |
| `data_reader_function` | `"module.function"` or `null` - file-mode image reader, see [Writing a custom reader function](#writing-a-custom-reader-function). |
| `memory_reader_function` | `"module.function"` or `null` - live/memory-mode image reader, same section. |
| `retry_timeout_memory` / `retry_timeout_file` / `retry_period` | Frame-read retry behavior (seconds). |
| `save_scan_info` | Save `scan_info` as `config_dir/info/<scan_key>.json` before running. |

### `MLGID.pygid`

Detector geometry/orientation (`mask_path`, `poni_path`, `flipud`/`fliplr`/
`transp`, `hor_positive`/`vert_positive`, `angle_of_incidence_motor` +
`angle_of_incidence_reader`) and `conversions`: up to twelve independently
toggled `pygid.Conversion` methods (2D q-space, 2D polar, and four 1D
profiles, each in plain and grazing-incidence-corrected variants), called
via `pygid_utils.run_single_conversion`. Each shares `run`/`entry` plus a
parameter set matching the underlying `pygid.Conversion` method - see the
inline comments in `config_mlgid.yaml` for the exact field names per
conversion type. The four 1D profile types (plain or `_gid`) can instead
give a *list* of such mappings, to run the same profile over several
ranges per frame, each saved under its own `entry`; the 2D types
(`det2q_gid`/`det2pol_gid`/`det2q`/`det2pol`) must stay single mappings,
since their ranges also feed the shared coordinate matrix. `is_lisa: true`
selects the LISA diffractometer geometry instead - see
[LISA diffractometer setup](#lisa-diffractometer-setup).

### `MLGID.mlgidDETECT` / `MLGID.pygidFIT` / `MLGID.mlgidMATCH`

On/off switches (`run`) plus the usual parameters for ML peak detection,
Gaussian peak fitting, and CIF matching - see the inline comments in
`config_mlgid.yaml`. `mlgidMATCH.peaks_type`/`threshold` are parallel lists
(e.g. `["rings", "segments"]` / `[0.8, 0.5]`); matching against multiple
peak types in one scan merges their results per frame rather than the
second call overwriting the first.

When `mlgidDETECT.run` is true, `run_processing` (`mlgid_prod.py`) skips
`conversions.det2q_gid` and lets the detection pipeline save the q-space
image itself (`mlgidBASE_untils._save_result`), with peak tracking (below)
writing into the same file. Both pick the HDF5 group name via
`mlgidBASE_untils.resolve_detect_h5_group`, in this order:
`MLGID.pygid.conversions.det2q_gid.entry` (so the name you set there still
applies even though `det2q_gid` itself never runs) → `MLGID.pygid.entry`
(an explicit override, for when you want a different group than
`det2q_gid.entry` without changing that) → `"entry"`.

The polar image detection actually runs inference on (saved separately
when `mlgidDETECT.save_polar` is true) uses its own group name,
`MLGID.mlgidDETECT.entry_polar` (default `"entry_polar"`) - unrelated to
`pygid.entry`/`det2q_gid.entry` above.

### `MLGID.peak_tracking`

Live, incremental peak tracking across a scan's frames - see
[Peak tracking](#peak-tracking--closed-loop-monitoring).

| Field | Meaning |
|---|---|
| `run` | On/off switch. |
| `threshold` | IoU threshold for linking a peak to an existing track. |
| `window_size` | How many frames back a new peak is compared against. `null` = no limit (compares against the whole scan so far - cost then grows with scan length, see the note below). |
| `length` | Minimum number of members a track needs to be kept at scan end. |

### `MLGID.visualization` / `MLGID.metadata`

Plot styling (shared across conversions and detection/fitting/matching
plots) and NeXus metadata (experiment, contributors, beamtime, techniques) -
see the inline comments in `config_mlgid.yaml`. `beamtime_info` can be
auto-filled from a DESY `beamtime-metadata-*.json` file via
`config.read_beamtime_information_from_json`.

## Peak tracking & closed-loop monitoring

Rather than waiting for a scan to finish and then clustering every fitted
peak against every other one (as `mlgidbase`'s own from-file `track_peaks`
does), `mlgidBASE_untils._track_peaks` links each frame's new peaks to
recent ones as they arrive - an incremental union-find over a bounded,
windowed IoU comparison, so per-frame cost stays roughly constant instead
of growing with the scan. `window_size` is the knob that bounds it:
set it (e.g. `5`) unless you specifically want exact-match behavior with
the from-file batch tracker, since leaving it `null` means every frame
re-compares against the *entire* scan's peaks so far.

At scan end, `finalize_peak_tracking` (called from `pygid_utils.postprocessing`)
turns that live state into the same tracked-peaks table mlgidbase's batch
tracker produces - CIF-attributed by majority vote across each track's
matched peaks - and saves it into the output file via `mlgidbase.save_tracked_peaks`.

`user_extensions/closed_loop_by_tracking.check_return` runs this same live
state through a simpler, real-time check every frame: once a structure has
`>= MIN_MATCHED_PEAKS` matched peaks across `> MIN_FRAMES` distinct frames,
it logs a "new structure found" alert (once); if that structure then goes
`>= MIN_FRAMES` consecutive frames without a new match, it logs a
"structure disappeared" alert and resets that structure's evidence, so a
later reappearance has to re-earn the bar rather than instantly re-firing.

## LISA diffractometer setup

LISA's sample orientation is driven by three motors (not a single
incidence angle like the grazing-incidence setups above), and can change
frame to frame within a scan. Setting `MLGID.pygid.is_lisa: true` switches
`pygid_utils.get_pygidExpParams`/`get_pygidCoordMaps` over to
`user_extensions/lisa.py` instead of the usual `pygid.ExpParams(ai=...)`
path:

- `lisa.get_lisa_ExpParams` reads `alpha`/`beta`/`stth` fresh every frame
  (via the same per-frame motor reader the other setups use for their
  incidence angle) and combines them with the poni's own detector tilt
  into one rotation stack via `pygid.calc_rots`.
- `lisa.apply_lisa_matrix_kwargs` overrides the `CoordMaps` matrix's
  `radial_range`/`angular_range`/`dq`/`dang` from `conversions.det2pol`'s
  own config, since LISA has no `det2q_gid` q_xy/q_z box to derive them
  from - set those under `MLGID.pygid.conversions.det2pol`, not at the
  top `MLGID.pygid` level.
- The motor paths (`LISA_MOTORS`), their reader (`LISA_MOTORS_READER`),
  and the fixed calibration offset (`BETA_ALIGN`) are hardcoded constants
  in `lisa.py`, not config fields - edit them there for a different LISA
  beamtime/motor naming.
- `px_size` doesn't need to be set anywhere: `pygid.ExpParams` reads it
  straight from the poni file's `Detector_config` JSON block.

Since the geometry can genuinely differ every frame, `get_pygidCoordMaps`
recomputes the matrix whenever it does - but its disk cache is keyed by
the full geometry's content hash, so frames that land on the same
orientation (not uncommon run to run, or within a scan) reuse the cached
matrix instead of recomputing it.

## Writing a custom reader function

Four config fields point at swappable Python functions by dotted path
(`"module.function"`, resolved via `data_iterator.resolve_data_reader_function`):

- `EWOKS.data_reader_function` - file-mode image reader, called as
  `reader(filename, scan_nb, lima_names=[...], counter_names=[...], retry_timeout=..., retry_period=...)`,
  must return/yield `{lima_name: image}` dicts. Defaults to
  `ewoksdata.data.bliss.iter_bliss_scan_data`, which already matches
  `lima_name` against either a Lima image stream or a plain counter.
- `EWOKS.memory_reader_function` - live/memory-mode image reader, called
  as `reader(scan_key, lima_names=[...], counter_names=[...], retry_timeout=..., retry_period=...)`,
  same return shape. Defaults to
  `ewoksdata.data.blissdata.iter_bliss_scan_data_from_memory`, which -
  unlike the file-mode default - only matches `lima_names` against Lima
  streams: a detector image that is a plain counter stream in memory mode
  (e.g. read through camserver without Lima, like the Xeuss 2.0's Pilatus)
  needs this overridden - see `user_extensions.iter_bliss_scan_data_from_memory_Xeuss`
  for the pattern (move the name from `lima_names` into `counter_names`
  before delegating to the real reader).
- `MLGID.pygid.angle_of_incidence_reader` - called as
  `reader(input_filename, scan_nb, motor_path, frame_idx)`, must return a
  float.
- `MLGID.metadata.exp_metadata.metadata_reader` - called as
  `reader(input_filename, scan_nb, frame_idx, motor_dict)`, must return a
  `{field_name: value}` dict matching `motor_dict`'s keys.

If the dotted path is set but the module/function can't be found, this
**raises** rather than silently falling back - a broken config fails
loudly. Leaving a field unset (`null`) uses the built-in default reader.
See `user_extensions/` for the P08, ID10 and Xeuss 2.0 beamline
implementations. The incidence-angle readers themselves also raise
(rather than returning a guessed `0`) when the value can't be read after
retrying for a while - a wrong incidence angle would otherwise silently
corrupt every q-value that frame computes.

## Running the tests

```bash
pip install -e . --no-deps
pip install pytest pyyaml numpy h5py silx ewoks ewoksjob ewoksutils ewoksdata
pytest tests
```

Tests live in `tests/`, with small fixtures under `tests/data/`
(`config_mlgid_test.yaml`, `scan_info.json`) - every heavy pipeline step
(`mlgidDETECT`/`pygidFIT`/`mlgidMATCH`) is switched off in the fixture
config, so the suite exercises mlgidFLY's own orchestration logic
(config/path handling, the submission payload, live peak tracking, the
closed-loop monitor) without needing a real detector image, a GPU, or a
running EWOKS worker. `tests/stubs/` provides lightweight stand-ins for
`mlgidbase`/`mlgiddetect`, so running the suite never needs to install
their real dependency chains (PyTorch, CUDA, onnxruntime-gpu, pymatgen) -
that's why the install above uses `--no-deps` plus an explicit, lightweight
package list instead of `pip install ".[test]"`.