# mlgidFLY at ESRF ID10-SURF

Setup as used in the December 2026 beamtime (proposal `xc1`). Check paths and
versions before relying on them: the machines may change between beamtimes.

## Machines

| Machine | Role |
|---|---|
| BLISS machine | BLISS (scans). Submits processing jobs |
| Worker machine | Celery worker that runs the processing. GPU, 125 GiB RAM, **no swap** |
| Beacon host | Beacon and the Celery broker for the whole beamline |
| Beamline ewoks host | Generic beamline ewoks workers (queues `celery`, `exp`, `dev`, `slurm`). **No mlgidfly there** |

Ask the beamline staff for the current host names. Below, `<beacon>` is the Beacon
address (`host:port`, as in `BEACON_HOST`) and `<broker>` the Celery broker URL. Get the
broker from Beacon:
```bash
BEACON_HOST=<beacon> python -c "from blissdata.beacon.files import read_config; print(read_config('beacon:///ewoks/config.yml')['celery']['broker_url'])"
```

## What is installed where

### BLISS machine

Nothing is pip-installed. The macro imports `mlgidfly` from a plain checkout:
`/home/opid10/ewoks/resources/mlgidFLY`. Keep it on the same commit as the worker.

### Worker machine

Conda env: `/home/opid10/.conda/envs/dau_id10_mlgidworker` (`conda activate dau_id10_mlgidworker`).

| Package                                                          | Installed from |
|------------------------------------------------------------------|---|
| mlgidfly                                                         | editable, `~/ewoks/repositories/dau_id10/mlgidFLY` (GitHub `mlgid-project/mlgidFLY`) |
| mlgidbase                                                        | editable, `~/ewoks/repositories/dau_id10/mlgidBASE-github` (GitHub `mlgid-project/mlgidBASE`) |
| pygid 0.2.21, pygidfit 0.1.9, mlgiddetect 0.2.8, mlgidmatch 0.1.3, pygidsim 0.1.6 | PyPI (Dec 2026) |


## Worker and broker

- The worker is started by **supervisor** on the worker machine (runs as root, config
  `/opt/ansible_dau_id10/etc/supervisor/supervisord.conf`, managed by the DAU Ansible
  setup). Its web UI has start/stop/restart and the worker logs (ask the beamline staff for the address).
- The beamline may also run Flower on the beamline ewoks host (port 5555).

### Recommended worker command

Process one job at a time. In the supervisor program of the worker:
```ini
command=/home/opid10/.conda/envs/dau_id10_mlgidworker/bin/ewoksjob worker --pool=threads -n mlgid@%(host_node_name)s -Q mlgid --concurrency=1 --prefetch-multiplier=1
```
- `--pool=threads`: one long-lived process. Packages are imported and the detection
  model is loaded once, on the first job; later jobs reuse them
  (`Reusing cached detection model` in the log).
- `--concurrency=1`: one job at a time. Without it the worker runs as many jobs as
  there are CPU cores (64), which ran the worker machine out of memory in Dec 2026.
- `--prefetch-multiplier=1`: the worker does not take jobs in advance; waiting jobs
  stay visible in the Redis queue `mlgid`.

Apply as root with `supervisorctl reread && supervisorctl update`. The supervisor
config is deployed by the DAU Ansible setup, so ask DAU to make the change there;
manual edits are overwritten on the next deployment.

Restart the worker after every package update: the process keeps the code, packages
and model it loaded at start. The first job after a restart is slower (imports, model
load, possibly the coordinate matrix); the matrix cache on disk survives restarts.
With one job at a time, processing can lag behind the scans; jobs whose scan is no
longer in BLISS memory read their frames from the raw `.h5`.

[//]: # (Useful checks &#40;on the worker machine, in the worker env&#41;:)

[//]: # (```bash)

[//]: # (celery --broker=<broker> inspect active_queues --destination mlgid@<worker-host>)

[//]: # (celery --broker=<broker> inspect active --destination mlgid@<worker-host>)

[//]: # (celery --broker=<broker> inspect stats --destination mlgid@<worker-host> | grep -E "max-concurrency|total" -A3)

[//]: # (```)

## Per-beamtime preparation

1. Copy the macro (`macros_ESRF.py`) and the config file (`config_mlgid_ESRF.yaml`)
   into your working directory, for example `/data/id10-surf/inhouse/userXX/userYY/macros/`.
   The examples are in `/home/opid10/ewoks/resources/mlgidFLY/mlgidfly/examples` on the BLISS machine.
2. In `macros_ESRF.py`, set `CONFIG_PATH` to the path of your config file.
3. Edit the config file and set:
   - the beamtime folder `ENV.base_dir` (`/data/visitor/<proposal>/id10-surf/<session>`)
   - the mask file `MLGID.pygid.mask_path`
   - the PONI file `MLGID.pygid.poni_path`
   - the preprocessed CIFs for peak matching `MLGID.mlgidMATCH.prepr_cifs_file`

   The three files go into `SCRIPTS/mlgid_config/` of the session; the config gives
   their file names only.
4. Select the conversions, analysis steps and visualization to run. The comments in
   the config file list the required parameters.
5. Validate the config. Run it on the worker machine in the worker env (on the BLISS machine,
   plain `python3` lacks the ewoks packages that `mlgidfly` imports):
   ```bash
   conda activate dau_id10_mlgidworker
   cd ~
   python -m mlgidfly.config /path/to/config_mlgid_ESRF.yaml
   ```
   It fails if the config is not valid. It also creates `mlgid_config/` under the
   session's `SCRIPTS` directory with two subfolders: `matrices`, where the coordinate
   matrices are cached, and `smpl_metadata`, where you put YAML files with sample metadata.
6. Check that the `mlgid` worker is running:
   ```bash
   celery --broker=<broker> inspect active_queues --destination mlgid@<worker-host>
   ```
   After any package change (for example a `git pull`), restart the worker in the
   supervisor web UI. A running worker keeps the old code in memory.
7. Load the macro in BLISS:
   ```python
   user_script_load("/path/to/macros_ESRF.py")
   ```

## Online processing from BLISS

On the BLISS machine, in the BLISS session:
```python
user_script_load("/data/id10-surf/inhouse/user26/<user>/macros/macros_ESRF.py")
user.loopscan_with_analysis(10, 1)
user.ascan_with_analysis(chi, 0.02, 0.2, 18, 1)
```
Plain `loopscan`/`ascan` do not trigger processing. After a package update, restart
the BLISS session: `user_script_load` reloads the macro, not the `mlgidfly` package.

## Reprocessing finished scans

Each processed scan has a workflow JSON in `PROCESSED_DATA/<sample>/<dataset>/workflows/`
with the config embedded. Run everything on the worker machine, in the worker env, from `~`:
```bash
conda activate dau_id10_mlgidworker
export BEACON_HOST=<beacon>
export EWOKS_CONFIG_URI=beacon:///ewoks/config.yml
cd ~
C=/path/to/config_mlgid_ESRF.yaml
```
`mlgidfly-workflows` finds samples and datasets through `ENV.base_dir` in the config.

**1. List scans** (read only). One line per scan: number, whether a workflow and a
result exist, frame count, title. Use it to tell data scans from alignment scans,
which differ per experiment.
```bash
mlgidfly-workflows list --config $C --sample NP_LOW_500_2
mlgidfly-workflows list --config $C --sample REF_65_3 --title "ascan chi 0.02*"
```

**2. Create workflows** for scans that have none (e.g. measured without `_with_analysis`):
```bash
mlgidfly-workflows create --config $C --sample NP_LOW_500_2 --scans 6-8 --write
```
Select scans with `--scans 6 7 8` or `--scans 6-30`, `--skip 17-21`, or
`--title "ascan chi 0.02*"`. `--sample` takes several names; `--dataset` defaults to
all datasets of the sample. Only select scans that have detector data (`list` shows
`frames=-` otherwise).

**3. Update workflows after editing the yaml.** The config is copied into each JSON,
so rerun this after every yaml change. Scan parameters are kept; `scan_key` is set to
null and `graph.requirements` is dropped.
```bash
mlgidfly-workflows update --config $C --sample NP_LOW_500_2 --write
mlgidfly-workflows update /data/visitor/<proposal>/id10-surf/<session>/PROCESSED_DATA/ --config $C --write
```

**4. Process.** Add `--submit` to `create` or `update`. Jobs go to `EWOKS.queue` one at
a time; scans whose `_result.h5` is newer than the JSON are skipped (`--force` to redo
them), so an interrupted run can simply be restarted. Run long jobs in `tmux`.
```bash
mlgidfly-workflows update --config $C --sample NP_LOW_500_2 --write --submit --log ~/reprocess.log
```

All commands are dry runs without `--write`. Each run ends with a summary
(created/updated/submitted/skipped/failed).

**One scan with plain ewoks:**
```bash
ewoks submit <file>.json -c queue=mlgid -p scan_key=null --wait 3600
```
`-p scan_key=null` reads the frames from the raw `.h5` instead of BLISS memory;
`-c queue=mlgid` is required.

## Known pitfalls

- **Memory.** In Dec 2026 only ~15 GiB of RAM was free on the worker machine (GPFS
  `mmfsd` ~66 GiB, orphaned XPCS processes ~40 GiB). Many scans in parallel froze the
  machine for hours (no swap, no OOM kill). Submit sequentially and watch `free -h`.
- **GPU memory** is not returned after model loads; ~16 GiB held by the worker is normal.
- **Workflow JSONs record `pip freeze` of the worker env.** Packages installed from a
  git URL with a token put that token into every JSON. Install from PyPI or from
  checkouts whose `origin` has no credentials. Check:
  `grep -rl "oauth2:" PROCESSED_DATA --include=*.json`
- **Shared grid state** (fixed in mlgidFLY `1297098`, `4cb4375`, `1b0af38`): detection
  together with GID profiles used to break detection (`INVALID_ARGUMENT ... Expected:
  512/1024`) or change the q image size after frame 0 (`<entry>_0000` group). If either
  shows up again, check the worker runs current `main`.
- The worker log is the place to look for errors: supervisor web UI, Tail on the
  worker program.
