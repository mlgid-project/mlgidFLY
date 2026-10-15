"""Tests for the live found/disappeared structure monitor.

Unlike test_peak_tracking.py, this module has no mlgidbase/pygid imports,
so these tests build the minimal scan_params['peak_tracking'] shape
check_return() actually reads (frame_num/matches) directly, instead of
going through mlgidBASE_untils.
"""
import logging

import pytest

from mlgidfly.user_extensions import closed_loop_by_tracking as clbt


@pytest.fixture
def config():
    return {"MLGID": {"peak_tracking": {"run": True}}}


@pytest.fixture
def scan_params():
    return {"peak_tracking": {"n": 0, "frame_num": [], "matches": {}}}


def add_match(scan_params, frame_idx, cif):
    state = scan_params["peak_tracking"]
    idx = state["n"]
    state["frame_num"].append(frame_idx)
    state["matches"][idx] = [(cif, 1, 0, 0, 0.9)]
    state["n"] += 1


def warnings_from(caplog):
    return [r.getMessage() for r in caplog.records if r.name == clbt.logger.name]


def test_check_return_is_noop_when_peak_tracking_disabled(scan_params, caplog):
    config = {"MLGID": {"peak_tracking": {"run": False}}}
    add_match(scan_params, 0, "A")
    with caplog.at_level(logging.WARNING):
        clbt.check_return(config, scan_params, 0)
    assert warnings_from(caplog) == []


def test_check_return_is_noop_without_tracking_state(config, caplog):
    with caplog.at_level(logging.WARNING):
        clbt.check_return(config, {}, 0)
    assert warnings_from(caplog) == []


def test_found_fires_once_past_both_thresholds(config, scan_params, caplog):
    with caplog.at_level(logging.WARNING):
        for frame in range(clbt.MIN_FRAMES + 1):
            add_match(scan_params, frame, "A")
            clbt.check_return(config, scan_params, frame)

    found = [m for m in warnings_from(caplog) if "FOUND" in m]
    assert len(found) == 1
    assert "CIF = A" in found[0]


def test_found_requires_min_matched_peaks(config, scan_params, caplog):
    # Only 1 matched peak, even across many frames - should never fire
    # (MIN_MATCHED_PEAKS is 2 or more, per closed_loop_by_tracking.py).
    add_match(scan_params, 0, "A")
    with caplog.at_level(logging.WARNING):
        for frame in range(1, clbt.MIN_FRAMES + 5):
            clbt.check_return(config, scan_params, frame)

    assert [m for m in warnings_from(caplog) if "FOUND" in m] == []


def test_found_requires_more_than_min_frames(config, scan_params, caplog):
    # Exactly MIN_MATCHED_PEAKS peaks, but all within <= MIN_FRAMES distinct
    # frames - "more than" MIN_FRAMES should not include the boundary.
    for frame in range(clbt.MIN_MATCHED_PEAKS):
        add_match(scan_params, frame, "A")
    with caplog.at_level(logging.WARNING):
        for frame in range(clbt.MIN_MATCHED_PEAKS):
            clbt.check_return(config, scan_params, frame)

    assert [m for m in warnings_from(caplog) if "FOUND" in m] == []


def test_disappeared_fires_after_consecutive_gap_and_resets_evidence(config, scan_params, caplog):
    with caplog.at_level(logging.WARNING):
        for frame in range(clbt.MIN_FRAMES + 1):
            add_match(scan_params, frame, "A")
            clbt.check_return(config, scan_params, frame)

        last_frame = clbt.MIN_FRAMES
        # No new match for MIN_FRAMES frames in a row.
        for frame_idx in range(last_frame + 1, last_frame + clbt.MIN_FRAMES + 2):
            clbt.check_return(config, scan_params, frame_idx)

    disappeared = [m for m in warnings_from(caplog) if "DISAPPEARED" in m]
    assert len(disappeared) == 1
    assert "CIF = A" in disappeared[0]

    # One stray match right after disappearing should not instantly
    # re-trigger "found" - evidence resets on disappearance.
    caplog.clear()
    reappear_frame = last_frame + clbt.MIN_FRAMES + 2
    with caplog.at_level(logging.WARNING):
        add_match(scan_params, reappear_frame, "A")
        clbt.check_return(config, scan_params, reappear_frame)
    assert [m for m in warnings_from(caplog) if "FOUND" in m] == []


def test_two_structures_tracked_independently(config, scan_params, caplog):
    with caplog.at_level(logging.WARNING):
        for frame in range(clbt.MIN_FRAMES + 1):
            add_match(scan_params, frame, "A")
            clbt.check_return(config, scan_params, frame)
        # B never gets enough matched peaks.
        add_match(scan_params, 0, "B")
        clbt.check_return(config, scan_params, clbt.MIN_FRAMES)

    messages = warnings_from(caplog)
    assert any("CIF = A" in m for m in messages)
    assert not any("CIF = B" in m for m in messages)
