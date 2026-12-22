"""Tests for the fatigue signals.

Everything here is fed as (measurement, timestamp) pairs, so a ten-minute
session -- blinks, yawns, microsleeps and all -- replays in milliseconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p07_drowsiness"))

from fatigue import (ALERT, CRITICAL, DROWSY, TIRED, BlinkDetector,  # noqa: E402
                     Calibration, Calibrator, FatigueMonitor, PerclosWindow,
                     YawnDetector)

OPEN_EAR = 0.30
SHUT_EAR = 0.12
CAL = Calibration(ear_open=OPEN_EAR, mar_closed=0.05)
DT = 1 / 30


def feed(detector, values, start=0.0, dt=DT):
    """Replay measurements at a fixed frame rate; returns the end time."""
    t = start
    for v in values:
        detector.update(v, t)
        t += dt
    return t


# -- blinks --------------------------------------------------------------
@pytest.fixture
def blinks():
    return BlinkDetector(CAL.closed_threshold(), CAL.open_threshold())


def test_a_blink_is_counted(blinks):
    feed(blinks, [OPEN_EAR] * 10 + [SHUT_EAR] * 4 + [OPEN_EAR] * 10)
    assert len(blinks.blinks) == 1
    assert blinks.closed is False


def test_eye_hovering_at_the_threshold_does_not_blink(blinks):
    """A single threshold would emit a blink on almost every frame here."""
    edge = CAL.closed_threshold()
    feed(blinks, [edge - 0.001, edge + 0.001] * 60)
    assert len(blinks.blinks) <= 1


def test_one_noisy_frame_is_not_a_blink(blinks):
    feed(blinks, [OPEN_EAR] * 10 + [SHUT_EAR] + [OPEN_EAR] * 10)
    assert blinks.blinks == []


def test_a_long_closure_is_not_counted_as_a_blink(blinks):
    """Blink rate should not go up because someone shut their eyes for a while."""
    feed(blinks, [OPEN_EAR] * 5 + [SHUT_EAR] * 60 + [OPEN_EAR] * 5)
    assert blinks.blinks == []
    assert blinks.long_closures == 1


def test_closed_for_grows_while_the_eyes_stay_shut(blinks):
    end = feed(blinks, [OPEN_EAR] * 3 + [SHUT_EAR] * 30)
    assert blinks.closed
    assert blinks.closed_for(end) == pytest.approx(30 * DT, abs=0.05)
    assert blinks.closed_for(end + 2.0) == pytest.approx(30 * DT + 2.0, abs=0.05)


def test_open_eyes_report_zero_closure(blinks):
    end = feed(blinks, [OPEN_EAR] * 20)
    assert blinks.closed_for(end) == 0.0


def test_blink_rate_is_per_minute(blinks):
    t = 0.0
    for _ in range(10):
        t = feed(blinks, [OPEN_EAR] * 10 + [SHUT_EAR] * 4 + [OPEN_EAR] * 10, start=t)
    assert len(blinks.blinks) == 10
    assert blinks.rate_per_minute(t) == pytest.approx(10.0, abs=0.01)


# -- PERCLOS -------------------------------------------------------------
def test_open_eyes_give_zero_perclos():
    w = PerclosWindow(window=60)
    for i in range(200):
        w.update(False, i * DT)
    assert w.value == 0.0


def test_half_closed_gives_half_perclos():
    w = PerclosWindow(window=60)
    t = 0.0
    for i in range(400):
        w.update(i % 2 == 0, t)
        t += DT
    assert w.value == pytest.approx(0.5, abs=0.02)


def test_old_data_falls_out_of_the_window():
    """Eyes shut a minute ago should not condemn you now."""
    w = PerclosWindow(window=10)
    t = 0.0
    for _ in range(200):        # ~6.7s closed
        w.update(True, t)
        t += DT
    for _ in range(400):        # ~13.3s open, pushing the closed span out
        w.update(False, t)
        t += DT
    assert w.value == pytest.approx(0.0, abs=0.05)


def test_a_gap_is_not_counted_either_way():
    """Away from the desk for a minute is neither eyes-open nor eyes-closed."""
    w = PerclosWindow(window=600, max_gap=1.0)
    for i in range(30):
        w.update(False, i * DT)
    banked = w.seconds
    w.update(False, 300.0)      # returns five minutes later
    assert w.seconds == pytest.approx(banked, abs=0.05)


def test_pause_prevents_bridging_across_the_gap():
    w = PerclosWindow(window=600)
    for i in range(30):
        w.update(True, i * DT)
    before = w.seconds
    w.pause()
    w.update(True, 0.5 + 30 * DT)
    assert w.seconds == pytest.approx(before, abs=1e-6)


# -- yawns ---------------------------------------------------------------
@pytest.fixture
def yawns():
    return YawnDetector(open_above=CAL.yawn_threshold(), min_seconds=1.2)


def test_a_held_open_mouth_is_a_yawn(yawns):
    feed(yawns, [0.05] * 5 + [0.7] * 60 + [0.05] * 5)
    assert len(yawns.yawns) == 1


def test_talking_is_not_a_yawn(yawns):
    """Short mouth openings are speech, not fatigue."""
    for _ in range(10):
        feed(yawns, [0.05] * 4 + [0.7] * 8 + [0.05] * 4)
    assert yawns.yawns == []


def test_recent_only_counts_yawns_inside_the_window(yawns):
    feed(yawns, [0.05] * 3 + [0.7] * 60 + [0.05] * 3)
    assert yawns.recent(now=10.0, window=120) == 1
    assert yawns.recent(now=600.0, window=120) == 0


# -- monitor -------------------------------------------------------------
def run(monitor, ear, mar, pitch, seconds, start=0.0, dt=DT, yaw=0.0):
    t = start
    last = None
    while t < start + seconds:
        last = monitor.update(ear, mar, pitch, t, yaw)
        t += dt
    return last, t


def test_awake_face_reads_alert():
    m = FatigueMonitor(CAL)
    result, _ = run(m, OPEN_EAR, 0.05, 0.0, seconds=30)
    assert result.level == ALERT
    assert result.reasons == []
    assert not result.paused


def test_sustained_closure_is_critical():
    m = FatigueMonitor(CAL, microsleep_seconds=1.1)
    result, _ = run(m, SHUT_EAR, 0.05, 0.0, seconds=2.0)
    assert result.level == CRITICAL
    assert "eyes closed" in result.reasons[0]


def test_a_normal_blink_is_not_critical():
    m = FatigueMonitor(CAL, microsleep_seconds=1.1)
    result, t = run(m, OPEN_EAR, 0.05, 0.0, seconds=5)
    result, t = run(m, SHUT_EAR, 0.05, 0.0, seconds=0.15, start=t)
    result, t = run(m, OPEN_EAR, 0.05, 0.0, seconds=1, start=t)
    assert result.level == ALERT


def test_perclos_is_ignored_until_there_is_enough_data():
    """Two seconds of measurements cannot tell you about the last minute."""
    m = FatigueMonitor(CAL)
    result, _ = run(m, SHUT_EAR, 0.05, 0.0, seconds=1.0)
    assert not any("last minute" in r for r in result.reasons)


def test_heavy_eye_closure_over_time_reads_drowsy():
    m = FatigueMonitor(CAL, microsleep_seconds=99)   # isolate the PERCLOS path
    t = 0.0
    for _ in range(40):                              # 40 cycles of ~0.5s
        _, t = run(m, SHUT_EAR, 0.05, 0.0, seconds=0.2, start=t)
        result, t = run(m, OPEN_EAR, 0.05, 0.0, seconds=0.3, start=t)
    assert m.perclos.value > FatigueMonitor.PERCLOS_DROWSY
    assert result.level == DROWSY
    assert any("last minute" in r for r in result.reasons)


def test_two_yawns_are_tiring_three_are_drowsy():
    m = FatigueMonitor(CAL)
    t = 0.0
    for _ in range(2):
        _, t = run(m, OPEN_EAR, 0.9, 0.0, seconds=2.0, start=t)
        result, t = run(m, OPEN_EAR, 0.05, 0.0, seconds=1.0, start=t)
    assert result.level == TIRED

    _, t = run(m, OPEN_EAR, 0.9, 0.0, seconds=2.0, start=t)
    result, t = run(m, OPEN_EAR, 0.05, 0.0, seconds=1.0, start=t)
    assert result.level == DROWSY
    assert result.yawns == 3


def test_a_sustained_head_drop_reads_drowsy():
    m = FatigueMonitor(CAL)
    result, _ = run(m, OPEN_EAR, 0.05, pitch=25.0, seconds=4.0)
    assert result.level == DROWSY
    assert any("head down" in r for r in result.reasons)


def test_a_quick_glance_down_is_not_a_nod():
    m = FatigueMonitor(CAL)
    _, t = run(m, OPEN_EAR, 0.05, pitch=25.0, seconds=1.0)
    result, _ = run(m, OPEN_EAR, 0.05, pitch=0.0, seconds=1.0, start=t)
    assert result.level == ALERT


def test_head_baseline_means_camera_angle_does_not_matter():
    """A camera below eye level offsets every pitch reading."""
    tilted = Calibration(ear_open=OPEN_EAR, mar_closed=0.05, pitch=-28.0)
    m = FatigueMonitor(tilted)
    result, _ = run(m, OPEN_EAR, 0.05, pitch=-28.0, seconds=4.0)
    assert result.level == ALERT


def test_turning_away_stops_measurement():
    """An eye seen from the side is foreshortened, not closed."""
    m = FatigueMonitor(CAL)
    result, _ = run(m, SHUT_EAR, 0.05, 0.0, seconds=3.0, yaw=55.0)
    assert result.level == ALERT
    assert result.reasons == ["head turned away"]
    assert result.paused  # the app shows WAITING, not a green ALERT


def test_pause_holds_the_tally_and_drops_the_closure():
    m = FatigueMonitor(CAL)
    _, t = run(m, SHUT_EAR, 0.05, 0.0, seconds=0.5)
    assert m.blinks.closed
    m.pause(t)
    assert m.blinks.closed is False
    assert m.blinks.closed_for(t + 10) == 0.0


def test_recalibration_discards_measurements_made_under_the_old_baseline():
    """The bug this guards: a wide-awake session opening at 69% PERCLOS.

    The first seconds get scored against a guessed threshold while the real one
    is still being measured. Carrying that history forward poisons the session.
    """
    m = FatigueMonitor(Calibration(ear_open=0.50, mar_closed=0.05))
    run(m, 0.30, 0.05, 0.0, seconds=20)      # "closed" only by the wrong baseline
    assert m.perclos.value > 0.9

    m.recalibrate(Calibration(ear_open=0.30, mar_closed=0.05))
    assert m.perclos.value == 0.0
    assert m.perclos.seconds == 0.0
    assert m.blinks.closed is False

    result, _ = run(m, 0.30, 0.05, 0.0, seconds=20)
    assert result.level == ALERT


# -- calibration ---------------------------------------------------------
def test_calibrator_returns_a_baseline_after_its_window():
    c = Calibrator(seconds=1.0)
    c.start(0.0)
    t = 0.0
    result = None
    while result is None and t < 3.0:
        t += DT
        result = c.feed(0.31, 0.04, -12.0, t, yaw=2.0)
    assert result is not None
    assert result.ear_open == pytest.approx(0.31, abs=0.01)
    assert result.pitch == pytest.approx(-12.0, abs=0.5)
    assert result.yaw == pytest.approx(2.0, abs=0.5)
    assert not c.active


def test_blinking_during_calibration_does_not_lower_the_open_baseline():
    """A mean would bake the blinks into 'eyes open'; a percentile does not."""
    c = Calibrator(seconds=1.0, ear_percentile=70)
    c.start(0.0)
    t = 0.0
    result = None
    frame = 0
    while result is None and t < 3.0:
        t += DT
        frame += 1
        ear = 0.11 if frame % 8 == 0 else 0.30     # blink every eighth frame
        result = c.feed(ear, 0.04, 0.0, t)
    assert result.ear_open == pytest.approx(0.30, abs=0.02)


def test_progress_runs_from_zero_to_one():
    c = Calibrator(seconds=2.0)
    c.start(10.0)
    assert c.progress(10.0) == 0.0
    assert c.progress(11.0) == pytest.approx(0.5)
    assert c.progress(99.0) == 1.0
