# mlgidFLY on ID10 (lid10surf / lid10dynamix)

## Overview

- **Worker** (`lid10dynamix`): mlgidFLY is pip-installed (with the `[worker]` extra)
  into the `dau_id10_mlgidworker` conda env. This is what actually runs the
  processing pipeline.
- **BLISS** (`lid10surf`): nothing is installed there. mlgidFLY is loaded
  directly from a checkout at `~/ewoks/resources/mlgidFLY`, via two files
  copied out of it into `~/ewoks/resources/`:
  - `macros_ESRF.py` — the BLISS scan-hook macro
  - `config_mlgid_ESRF.yaml` — the pipeline configuration

## Using it from BLISS

Once per BLISS session:

```python
user_script_load("/home/opid10/ewoks/resources/macros_ESRF.py")
user.register_mlgid_triggering()
```

Then use the `_with_analysis` versions of your usual scans instead of the
plain ones:

```python
user.loopscan_with_analysis(10, 1)
user.ascan_with_analysis(chi, 0, 1, 20, 1)
```

Normal `loopscan`/`ascan`/etc. are untouched and won't trigger any processing.

## Before each beamtime

Edit `~/ewoks/resources/config_mlgid_ESRF.yaml`:

**Set these (still placeholders):**

- `ENV.base_dir` — still `/data/visitor/<proposal>/id10-surf/<date>` — set to this
  proposal's real folder.
- `MLGID.pygid.poni_path` / `mask_path` — set to this calibration's real filenames,
  placed in `SCRIPTS/mlgid_prod/` (subfolders are created automatically — no need
  to make them by hand).
- `MLGID.metadata.user_info` / `beamtime_info` — fill in this experiment's real
  contributor/proposal details.

**Just confirm these (already correct template defaults):**

- `EWOKS.EWOKS_CONFIG_URI` — should be `"beacon:///ewoks/config.yml"`. **Do not**
  change it to a path placeholder or `null` — `null` would run the whole
  pipeline locally inside BLISS instead of on the worker.
- `EWOKS.retry_timeout_memory` / `retry_timeout_file` — should be `300` / `3600`
  (matches the old script). Lower values would time out on a real scan.
- `ENV.beacon_url` — can stay commented out; already falls back safely to this
  machine's own `BEACON_HOST`.

After editing, validate once:

```bash
cd ~/ewoks/resources/mlgidFLY
python -m mlgidfly.config ~/ewoks/resources/config_mlgid_ESRF.yaml
```

## Known open items

Both confirmed only by mechanism/inference so far, not by a live test -
confirm both for real by running one `loopscan_with_analysis` and
checking it shows up and completes on `dynamix`:

- Whether `beacon:///ewoks/config.yml` actually points at the same broker
  the `dau_id10_mlgidworker` Celery worker listens on.
- Whether `EWOKS.queue: "mlgid"` matches the queue name that worker is
  actually consuming from (e.g. its `-Q` startup option).

## Updating mlgidFLY itself

On both machines:

```bash
cd ~/ewoks/repositories/dau_id10/mlgidFLY   # dynamix
# or
cd ~/ewoks/resources/mlgidFLY                # lid10surf
git pull
```

On `lid10surf`, after pulling, re-copy the macro/config if they changed
upstream:

```bash
cp ~/ewoks/resources/mlgidFLY/mlgidfly/examples/macros_ESRF.py ~/ewoks/resources/macros_ESRF.py
cp ~/ewoks/resources/mlgidFLY/mlgidfly/examples/config_mlgid_ESRF.yaml ~/ewoks/resources/config_mlgid_ESRF.yaml
```

Re-editing your beamtime-specific values back into the copied config
(base_dir, poni/mask, user/beamtime info, etc.) is needed after re-copying,
since this overwrites the local copy.