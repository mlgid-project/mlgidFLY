"""Tests for mlgidBASE_untils._run_detection's frame-0 failure handling.

Before this fix, a frame-0 failure (any exception - including, but not
limited to, the polar-grid mismatch covered by test_detection_polar_grid.py)
left scan_params without 'config_detect'/'imp_detect'. Every later frame in
that scan then hit the `else` branch and raised KeyError instead of the
real error, and never got a chance to recover even if frame 0's failure was
transient. _run_detection now retries frame 0's own setup on any later
frame where 'imp_detect' is still missing.
"""
import pytest

from mlgidfly import mlgidBASE_untils as mbu


class FakeAnalysis:
    """run_detection(config_detect=...) models frame 0's model-load step
    (optionally failing the first `fail_setup_times` times); run_detection()
    with no config_detect models a later frame's plain inference call."""

    def __init__(self, fail_setup_times=0):
        self._fail_setup_times = fail_setup_times
        self.setup_calls = 0
        self.inference_calls = 0
        self.config_detect = None
        self.imp_detect = None

    def run_detection(self, config_detect=None):
        if config_detect is not None:
            self.setup_calls += 1
            if self.setup_calls <= self._fail_setup_times:
                raise RuntimeError("boom: bad detect config")
            self.config_detect = config_detect
            self.imp_detect = f"model-{self.setup_calls}"
        else:
            self.inference_calls += 1


@pytest.fixture(autouse=True)
def _clear_inference_cache(monkeypatch):
    monkeypatch.setattr(mbu, "_INFERENCE_CACHE", {})


def test_frame_0_succeeds_normally():
    analysis = FakeAnalysis()
    scan_params = {}
    mbu._run_detection(analysis, {"config_dict": {"k": "normal"}}, scan_params, {"frame_idx": 0})

    assert scan_params["imp_detect"] == "model-1"
    assert analysis.setup_calls == 1


def test_frame_1_reuses_the_model_when_frame_0_succeeded():
    analysis = FakeAnalysis()
    scan_params = {}
    mbu._run_detection(analysis, {"config_dict": {"k": "reuse"}}, scan_params, {"frame_idx": 0})
    mbu._run_detection(analysis, {"config_dict": {"k": "reuse"}}, scan_params, {"frame_idx": 1})

    assert analysis.setup_calls == 1  # not retried - frame 0 already succeeded
    assert analysis.inference_calls == 1


def test_frame_1_retries_setup_instead_of_keyerror_when_frame_0_failed():
    """frame 0 fails once, then succeeds on the retry triggered by frame 1 -
    scan_params must end up populated, with no KeyError along the way."""
    analysis = FakeAnalysis(fail_setup_times=1)
    scan_params = {}
    config = {"config_dict": {"k": "retry-success"}}

    with pytest.raises(RuntimeError, match="boom"):
        mbu._run_detection(analysis, config, scan_params, {"frame_idx": 0})
    assert "imp_detect" not in scan_params

    mbu._run_detection(analysis, config, scan_params, {"frame_idx": 1})  # retries setup, not a KeyError

    assert scan_params["imp_detect"] == "model-2"
    assert analysis.setup_calls == 2


def test_frame_1_reraises_the_real_error_when_setup_keeps_failing():
    """A persistent failure must keep surfacing the real exception on every
    later frame, not mask it behind a KeyError."""
    analysis = FakeAnalysis(fail_setup_times=10)
    scan_params = {}
    config = {"config_dict": {"k": "always-fails"}}

    with pytest.raises(RuntimeError, match="boom"):
        mbu._run_detection(analysis, config, scan_params, {"frame_idx": 0})

    with pytest.raises(RuntimeError, match="boom"):
        mbu._run_detection(analysis, config, scan_params, {"frame_idx": 1})

    assert "imp_detect" not in scan_params


def test_frame_0_setup_populates_the_inference_cache():
    analysis = FakeAnalysis()
    scan_params = {}
    config = {"config_dict": {"k": "cache-me"}}

    mbu._run_detection(analysis, config, scan_params, {"frame_idx": 0})

    cache_key = mbu._detect_config_cache_key(config["config_dict"])
    assert mbu._INFERENCE_CACHE[cache_key] == (config["config_dict"], "model-1")
