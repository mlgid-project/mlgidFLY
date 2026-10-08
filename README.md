# mlgidFLY

![mlgidFLY logo](docs/images/mlgidfly_logo.jpg)

`mlgidFLY` is the ewoks-based production pipeline for converting raw GIWAXS/GID
detector images on-the-fly. For each frame of a scan it:

1. reads the raw detector image (from a live Bliss/blissdata memory buffer, or
   from a Bliss HDF5 file on disk),
2. converts it to reciprocal space / polar coordinates with `pygid`,
3. optionally runs ML peak detection (`mlgidbase` + `mlgiddetect`), peak
   fitting, and CIF matching against reference structures,
4. saves the results (and plots) into a NeXus file, and
5. attaches experiment/beamtime/contributor metadata.

Everything about *what* runs and *how* is driven by one YAML file,
`config_mlgid.yaml`, at the project root. This README documents the package's
structure and that file in full.

## Contents

- [Architecture](#architecture)
- [Module reference](#module-reference)
- [Running the pipeline](#running-the-pipeline)
- [Configuration reference](#configuration-reference)
  - [`ENV`](#env)
  - [`EWOKS`](#ewoks)
  - [`MLGID.pygid`](#mlgidpygid)
  - [`MLGID.pygid.conversions`](#mlgidpygidconversions)
  - [`MLGID.mlgidDETECT`](#mlgidmlgiddetect)
  - [`MLGID.pygidFIT`](#mlgidpygidfit)
  - [`MLGID.mlgidMATCH`](#mlgidmlgidmatch)
  - [`MLGID.visualization`](#mlgidvisualization)
  - [`MLGID.metadata`](#mlgidmetadata)
- [Writing a custom reader function](#writing-a-custom-reader-function)
- [Known limitations](#known-limitations)

## Architecture

```
config_mlgid.yaml
        |
        v
  submitter.py            builds the ewoks workflow and submits/executes it
        |
        v
  executor.py              ewoks task entry point (EWOKS.task_identifier),
        |                  loops over every frame in the scan
        v
  mlgid_prod.py             per-frame orchestration: reads motors/metadata,
        |                   builds the pygid geometry, dispatches conversions
        |
   +----+----------------------+
   |                            |
   v                            v
pygid_utils.py           mlgidBASE_untils.py
  - pygid conversions       - mlgidDETECT (ML peak detection)
  - matrix caching          - pygidFIT (peak fitting)
                             - mlgidMATCH (CIF matching)
                             - plotting + saving the result
   |                            |
   +----------------------------+
                |
                v
        NeXus .h5 file + plots (config_dir-relative "Plots"/"plots" folder)
```

Frame images are read by `data_iterator.py`, which delegates to either the
default `ewoksdata` reader or a beamline-specific function named in
`EWOKS.data_reader_function` (see
[Writing a custom reader function](#writing-a-custom-reader-function)).
Postprocessing (writing contributor/beamtime metadata into the NeXus file)
happens once per scan, at the end of `executor.main`, via
`pygid_utils.postprocessing`.

## Module reference

| File | Role |
|---|---|
| `config.py` | Loads `config_mlgid.yaml`, validates `ENV` and prepares `config_dir` (`setup_env`), saves scan metadata as JSON (`save_scan`), fills beamtime info from a DESY metadata JSON (`read_beamtime_information_from_json`), writes a config back out (`update_config`). Re-exports the path helpers from `fs_utils.py`. |
| `fs_utils.py` | Path/folder helpers shared across the package: `resolve_env_dirs` (absolute `ENV` paths, without mutating config), `make_full_paths` (resolves `pygid`/`mlgidDETECT`/`mlgidMATCH` file references to absolute paths), `make_subfolders`, `find_smpl_metadata`, `to_json_safe` (strips `pathlib.Path` objects so a config dict can be JSON-serialized for an ewoks task input). |
| `submitter.py` | Entry point. `submit_mlgid_pipeline(scan_info, scan_key, config)` resolves paths, optionally saves scan info, builds the per-scan `scan_params` (output filename, plot/workflow folders, sample metadata file), and submits the ewoks graph. |
| `executor.py` | The ewoks task (`EWOKS.task_identifier`, currently `"executor.main"`). Iterates every frame via `data_iterator._iter_data`, builds `frame_params`, calls `mlgid_prod.run_processing` per frame, then `pygid_utils.postprocessing` once at the end. |
| `data_iterator.py` | `_iter_data(...)` yields one image dict per frame, either from a live Bliss memory buffer (`scan_key` given) or from a file. `resolve_data_reader_function` resolves `EWOKS.data_reader_function`/`angle_of_incidence_reader`/`metadata_reader`-style dotted paths (`"module.function"`) to a callable, raising if the function is missing. |
| `mlgid_prod.py` | Per-frame orchestration: reads the incidence angle and any extra motor values from the raw file, builds the `pygid.ExpMetadata`, builds the `pygid.CoordMaps`/`pygid.Conversion` geometry, and dispatches whichever of the 12 `conversions` have `run: true`. |
| `pygid_utils.py` | Thin wrappers around `pygid`: `get_pygidExpParams`, `get_pygidCoordMaps` (with matrix caching under `config_dir/matrices`), `get_pygidConversion`, `set_plot_defaults`, `run_single_conversion` (dynamically calls `conversion.<type>(...)`, forwarding whatever range/`dq`/`dang` parameters that conversion type defines), and `postprocessing` (writes `user_info`/`beamtime_info`/`techniques_information` into the NeXus file at the end of the scan). |
| `mlgidBASE_untils.py` | Wraps `mlgidbase.mlgidBASE` for the ML side: `_run_detection`, `_run_fitting`, `_run_matching`, `_plot_result`, `_save_result`. `run_pipeline` is the per-frame entry point called from `mlgid_prod.py` when `mlgidDETECT.run: true`. |
| `user_extensions/` | Beamline-specific (P08) hooks, referenced from `config_mlgid.yaml` by dotted path: `iter_bliss_scan_data_P08` (image reader), `get_angle_of_incidence_P08` (incidence-angle reader, with a `.fio`-file fallback), `read_exp_params_P08` (arbitrary motor reader). `user_extensions/__init__.py` re-exports everything public from `user_extensions_P08.py`, so `"user_extensions.<function>"` resolves regardless of the submodule split. |
| `lisa.py` | Placeholder for the LISA diffractometer geometry. **Currently empty/unimplemented** - see [Known limitations](#known-limitations). |

## Running the pipeline

```bash
cd mlgidFLY
python submitter.py
```

or, programmatically:

```python
from config import load_config, setup_env
from submitter import submit_mlgid_pipeline

config = load_config("config_mlgid.yaml")
config = setup_env(config)          # validates ENV, creates config_dir + subfolders

submit_mlgid_pipeline(scan_info, scan_key, config)
```

`scan_info` is a dict with at least `filename`, `scan_nb`, and `name` (the
sample name, used to build the output path and plot/workflow folders).
`scan_key` is the Bliss scan key when reading live from memory, or `None`
when reading from a file on disk.

## Configuration reference

All configuration lives in `config_mlgid.yaml`, structured as three top-level
sections: `ENV`, `EWOKS`, `MLGID`.

### `ENV`

Filesystem layout for one beamtime/experiment.

| Field | Type | Meaning |
|---|---|---|
| `base_dir` | path | Root folder for the experiment (raw data, processed data, scripts). |
| `config_dir` | path, relative to `base_dir` | Folder holding this config's supporting files: `mask_path`, `poni_path`, `mlgidDETECT.config_file`, `mlgidMATCH.prepr_cifs_file`, plus the `matrices/`, `smpl_metadata/`, and `info/` subfolders that `setup_env` creates automatically. |
| `raw_dir` | path, relative to `base_dir` | Where raw scan files live. |
| `processed_dir` | path, relative to `base_dir` | Where output `_result.h5` files and their `plots`/`workflows` subfolders are written. `submitter.set_scan_params` builds the output path by substring-replacing `raw_dir` with `processed_dir/<sample name>` in the input filename. |
| `redis_url` | string | Redis server used by `blissdata` for live scan access. |
| `beacon_url` | string | Beacon server for device configuration; exported as `BEACON_HOST` before the pipeline runs. |

Call `setup_env(config)` (in `config.py`) before running the pipeline to
validate `base_dir`/`raw_dir`/`processed_dir` exist, create `config_dir` and
its subfolders, and get upfront warnings about any missing
`mask_path`/`poni_path`/`mlgidDETECT.config_file`/`mlgidMATCH.prepr_cifs_file`.
Use `resolve_env_dirs(config)`/`make_full_paths(config)` (in `fs_utils.py`)
whenever you need those paths resolved to absolute `pathlib.Path` objects.

### `EWOKS`

Job submission and data-source settings.

| Field | Type | Meaning |
|---|---|---|
| `queue` | string | ewoks/celery queue name (used only once the queued `submit(...)` path in `submitter.py` is enabled - `execute_graph` currently runs the job synchronously instead). |
| `lima_name` | string | Name of the Lima detector to read (e.g. `"eiger2"`, `"lambda_m1"`). |
| `data_reader_function` | `"module.function"` or `null` | Reader used by `data_iterator._iter_data` for file-based reads. `null`/unset falls back to `ewoksdata.data.bliss.iter_bliss_scan_data`. See [Writing a custom reader function](#writing-a-custom-reader-function). |
| `retry_timeout_memory` | seconds | How long to wait for a frame when reading live from memory. |
| `retry_timeout_file` | seconds | How long to wait for the input file to appear on disk before giving up. |
| `retry_period` | seconds | Interval between retries. |
| `save_scan_info` | bool | If `true`, `submit_mlgid_pipeline` saves `scan_info` as `config_dir/info/<scan_key>.json` before running (via `config.save_scan`). |
| `task_identifier` | `"module.function"` | The ewoks task run per scan - currently `"executor.main"`. |

### `MLGID.pygid`

Detector geometry and orientation.

| Field | Type | Meaning |
|---|---|---|
| `mask_path` | filename, inside `config_dir` | Detector mask file (`.npy`). |
| `poni_path` | filename, inside `config_dir` | pyFAI/pygid calibration file (`.poni`). |
| `flipud` / `fliplr` / `transp` | bool | Flip/transpose the raw image before conversion. |
| `hor_positive` / `vert_positive` | bool | Direction convention for the horizontal/vertical q axes. |
| `angle_of_incidence_motor` | HDF5 path | Path to the incidence-angle motor inside the raw file, passed to `angle_of_incidence_reader`. |
| `angle_of_incidence_reader` | `"module.function"` | Reader used to get the incidence angle per frame. Default fallback in code is `"user_extensions.get_angle_of_incidence_P08"`. |
| `is_lisa` | bool | Selects the LISA diffractometer geometry branch. **Unimplemented** - see [Known limitations](#known-limitations). |
| `conversions` | mapping | The 12 pygid conversion functions - see below. |

### `MLGID.pygid.conversions`

Twelve independently toggled conversion functions, called via
`pygid_utils.run_single_conversion`. Every entry shares `run` (bool - on/off
switch) and `entry` (the NeXus group name results are saved under), plus a
parameter set that matches the underlying `pygid.Conversion` method exactly:

| Group | Types (plain / `_gid` grazing-incidence-corrected) | Parameters |
|---|---|---|
| 2D q-space | `det2q` / `det2q_gid` | `q_x_range`+`q_y_range` (plain) or `q_xy_range`+`q_z_range` (`_gid`), `dq` |
| 2D polar | `det2pol` / `det2pol_gid` | `radial_range`, `angular_range`, `dq` |
| Radial profile (1D) | `radial_profile` / `radial_profile_gid` | `radial_range`, `angular_range`, `dq`, `dang` |
| Azimuthal profile (1D) | `azim_profile` / `azim_profile_gid` | `radial_range`, `angular_range`, `dq`, `dang` |
| Horizontal profile (1D) | `horiz_profile` / `horiz_profile_gid` | `q_xy_range`, `q_z_range`, `dq` |
| Vertical profile (1D) | `vert_profile` / `vert_profile_gid` | `q_xy_range`, `q_z_range`, `dq` |

`run_single_conversion` forwards **every** field in a conversion's block
except `run`/`entry` that isn't `null`, so any parameter name here must match
the corresponding `pygid.Conversion` method's actual keyword arguments -
double-check with `inspect.signature(pygid.Conversion.<name>)` before adding a
new one. `clims` (from `MLGID.visualization`) is forwarded automatically to
every conversion whose name doesn't contain `"profile"` (the 1D profile
functions don't accept it).

Note the `det2q` (non-`_gid`) group uses `q_x_range`/`q_y_range`, not
`q_xy_range`/`q_z_range` like every other pair - this is a real difference in
`pygid`'s API, not a typo.

`radial_range`/`angular_range` are in Å⁻¹/degrees; `dq`/`dang` are the
corresponding bin sizes. `null` means "use `pygid`'s default" (full range /
default binning).

### `MLGID.mlgidDETECT`

ML-based peak detection, via `mlgidbase`/`mlgiddetect`.

| Field | Type | Meaning |
|---|---|---|
| `run` | bool | On/off switch for detection. When `true`, `mlgid_prod.py` also skips running `det2q_gid` directly - `mlgidBASE_untils.run_pipeline`'s `_save_result` covers that entry instead. |
| `save_polar` | bool | Save the polar image used for detection into the NeXus file. |
| `config_file` | filename, inside `config_dir`, or `null` | Base `mlgiddetect` YAML config. If set, it's loaded first and `config_dict` is deep-merged onto it (only the leaf fields given in `config_dict` are overridden - siblings from the file are preserved). If `null`, `config_dict` is used as the whole config. |
| `config_dict` | mapping | Inline detection config, e.g. `MODEL.TYPE` (`'dino'` or `'faster_rcnn'`), `PREPROCESSING.LOG`, `PREPROCESSING.HISTOGRAMEQUALIZATION`. |
| `model_type` | string | **Currently unused** - the effective model comes from `config_dict.MODEL.TYPE`. Kept here only as a stale/legacy field; don't rely on it. |

### `MLGID.pygidFIT`

Peak fitting on the detected peaks.

| Field | Type | Meaning |
|---|---|---|
| `run` | bool | On/off switch for fitting. |
| `crit_angle` | degrees | Critical-angle cutoff. |
| `clustering_distance_rings` / `clustering_distance_peaks` | number | Clustering distance for ring vs. spot peaks. |
| `clustering_extend` | number | Clustering extension factor. |

### `MLGID.mlgidMATCH`

Matching detected/fitted peaks against reference CIF structures.

| Field | Type | Meaning |
|---|---|---|
| `run` | bool | On/off switch for matching. |
| `prepr_cifs_file` | filename, inside `config_dir` | Preprocessed reference CIFs (`.pickle`). |
| `peaks_type` | list | Which peak types to match (e.g. `["rings", "segments"]`), in order. |
| `threshold` | list | Match confidence threshold per entry in `peaks_type`, same order/length. |

### `MLGID.visualization`

Plot styling, shared across conversions and the detection/fitting/matching
plots.

| Field | Type | Meaning |
|---|---|---|
| `png_every_n_frames` | int | Save a plot every N frames (`1` = every frame). Also gates `mlgidBASE_untils._plot_result`. |
| `clims` | `[min, max]` or `null` | Color scale limits for 2D plots; `null` = auto. |
| `savefig_dpi` | int | Resolution of saved figures. |
| `font_size` | int | Base plot font size. |
| `savefig_pad_inches` | float | Padding around saved figures. |
| `detected_params` | mapping | Marker/line/label styling for **detected** peaks (passed to `mlgidbase`'s `plot_analysis_results`). |
| `fitted_params` | mapping | Same, for **fitted** peaks/rings. |
| `matched_params` | mapping | Same, for **matched** peaks - most fields here are per-reference-structure lists (`marker`, `marker_size`, `marker_facecolor`, `marker_edgecolor`, `line_width`, `line_style`, `line_color`), one entry per structure being matched against, plus `legend` to show a legend when matching multiple structures. |

`detected_params`/`fitted_params`/`matched_params` share a similar field set
(`plot`, `plot_segments`/`plot_rings`, `marker*`, `line*`, `plot_id`,
`text_color`, `text_size`) - see the inline comments in `config_mlgid.yaml`
for the exact meaning of each.

### `MLGID.metadata`

Everything written into the output NeXus file's metadata.

**`exp_metadata`** - per-frame experiment metadata:
- `metadata`: static fields attached to every frame (`source_type`,
  `source_name`, `instrument_name`, `detector`, `measurement_technique`,
  `measurement_mode`).
- `motors_from_file`: `{field_name: HDF5 path}` - read once per frame via
  `metadata_reader` and merged into `metadata`.
- `metadata_reader`: `"module.function"` used to read `motors_from_file`.
  Default fallback in code: `"user_extensions.read_exp_params_P08"`.

**`user_info`** - a list of contributors (name, role, affiliation, address,
phone, email, ORCID), written to the NeXus file once per scan.

**`beamtime_info`** - proposal/beamtime-level metadata (`description`,
`proposal_id`, `beamtime_id`, `principal_investigator`, `title`, `DOI`).
Can be auto-filled from a DESY `beamtime-metadata-*.json` file in `base_dir`
via `config.read_beamtime_information_from_json`. Any field left `null` is
dropped before writing (see `pygid_utils._drop_none`) rather than crashing
the HDF5 writer.

**`techniques_information`** - a list of `{name, pid}` measurement technique
identifiers (PaNET URIs).

## Writing a custom reader function

Three config fields point at swappable Python functions by dotted path
(`"module.function"`, resolved via `data_iterator.resolve_data_reader_function`):

- `EWOKS.data_reader_function` - image reader, called as
  `reader(filename, scan_nb, lima_names=[...], counter_names=[...], retry_timeout=..., retry_period=...)`,
  must return/yield `{lima_name: image}` dicts.
- `MLGID.pygid.angle_of_incidence_reader` - called as
  `reader(input_filename, scan_nb, motor_path, frame_idx)`, must return a
  float.
- `MLGID.metadata.exp_metadata.metadata_reader` - called as
  `reader(input_filename, scan_nb, frame_idx, motor_dict)`, must return a
  `{field_name: value}` dict matching `motor_dict`'s keys.

If the dotted path is set but the module or function can't be found, this
**raises** (`ImportError`/`AttributeError`) rather than silently falling back
- a broken config fails loudly. Leaving a field unset (`null`) uses the
built-in default reader instead. See `user_extensions/user_extensions_P08.py`
for the P08 implementations.

## Known limitations

- **`MLGID.pygid.is_lisa: true` is unimplemented.** `lisa.py` is an empty
  placeholder; `pygid_utils.get_pygidExpParams` just returns `None` for the
  LISA branch, which crashes the very next step. Leave `is_lisa: false` until
  this is filled in.
- **`MLGID.mlgidDETECT.model_type` has no effect.** The real model type comes
  from `MLGID.mlgidDETECT.config_dict.MODEL.TYPE`.
- **`setup_env` isn't called by `submitter.py`.** Only `make_full_paths` runs
  during actual submission, so the upfront `ENV` validation and
  missing-file warnings `setup_env` provides don't fire in production - call
  it yourself first if you want that safety net.
- **`EWOKS.queue`** is only meaningful once `submitter.py` switches from
  `execute_graph` (synchronous, in-process) to the commented-out
  `ewoksjob.client.submit` (queued) call.
