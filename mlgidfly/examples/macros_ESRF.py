"""BLISS scan hook for ESRF ID10: submit mlgidFLY processing on PREPARED.

A from-scratch reference for wiring mlgidFLY into a BLISS session, replacing
an earlier, pre-mlgidFLY ad-hoc submission script (macros_ESRF_2026.py) that
built its own flat parameter dicts and called ewoksjob.client.submit directly
against a bespoke task. Everything that script did by hand - the scan-
numbered output filename, the ewoks workflow/inputs, the actual submission -
is now mlgidfly.submitter.submit_mlgid_pipeline's job; this file is just the
BLISS side: deciding which scans to process and handing them off without
blocking the scan.

Usage (from a BLISS session):

    MLGID [1]: user_script_load("/data/visitor/<proposal>/id10-surf/<date>/SCRIPTS/macros_ESRF.py")
    MLGID [2]: user.register_mlgid_triggering()
    MLGID [3]: user.loopscan_with_analysis(10, 1)

Not merged into mlgidfly.user_extensions on purpose: unlike those readers
(called by the ewoks worker, which already depends on mlgidfly), this module
imports bliss and only ever runs inside a BLISS session - loading it
doesn't add that as an mlgidfly dependency.
"""
from pathlib import Path

from bliss import current_session
from bliss import setup_globals

from mlgidfly.config import load_config
from mlgidfly.submitter import submit_mlgid_pipeline

# The packaged example config (config_mlgid_ESRF.yaml, next to this file).
# Copy it to this beamtime's own SCRIPTS folder and edit ENV/EWOKS/poni/mask
# for the real deployment, then point this at that copy instead - validate
# with `python -m mlgidfly.config <path>` once per beamtime.
CONFIG_PATH = Path(__file__).parent / "config_mlgid_ESRF.yaml"

_REGISTERED = False


def register_mlgid_triggering():
    """Call once per BLISS session - wires _trigger_mlgid_analysis_on_new_scan
    to fire as soon as a scan reaches PREPARED (early enough for live
    processing to read frames from memory as they arrive)."""
    global _REGISTERED
    scan_meta = current_session.user_scan_meta
    scan_meta.add_categories({"mlgid"})
    scan_meta.mlgid.timing = scan_meta.mlgid.timing.PREPARED
    scan_meta.mlgid.set("trigger_mlgid_analysis_on_new_scan", _trigger_mlgid_analysis_on_new_scan)
    _REGISTERED = True


def loopscan_with_analysis(num=10, time=1, sleep_time=0, trigger_workflow=True):
    """loopscan(num, time, sleep_time=sleep_time), processed on the fly."""
    global _REGISTERED
    if not _REGISTERED:
        print("Register MLGID scan hook the first time")
        register_mlgid_triggering()

    setup_globals.loopscan(
        num, time, sleep_time=sleep_time,
        scan_info={"trigger_workflow": trigger_workflow},
    )


def ascan_with_analysis(motor, start, stop, intervals, count_time, sleep_time=0, trigger_workflow=True):
    """ascan(motor, start, stop, intervals, count_time, sleep_time=sleep_time), processed on the fly."""
    global _REGISTERED
    if not _REGISTERED:
        print("Register MLGID scan hook the first time")
        register_mlgid_triggering()

    setup_globals.ascan(
        motor=motor, start=start, stop=stop, intervals=intervals, count_time=count_time,
        sleep_time=sleep_time,
        scan_info={"trigger_workflow": trigger_workflow},
    )


def _trigger_mlgid_analysis_on_new_scan(scan):
    if not scan.scan_info.get("trigger_workflow"):
        return

    name = scan.scan_info["name"]
    print(f"mlgid: submitting scan {name!r}")

    config = load_config(str(CONFIG_PATH))

    scan_info = {
        "filename": scan.scan_info["filename"],
        "scan_nb": scan.scan_info["scan_nb"],
        "name": name,
    }

    # wait=False: return right after submission instead of blocking this
    # scan hook for the whole scan's processing time - the worker then
    # processes frames live as they arrive, independently of BLISS.
    submit_mlgid_pipeline(scan_info, scan._scan_data.key, config, wait=False)
    return {}
