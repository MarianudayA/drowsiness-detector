"""Turning eye and mouth measurements into a drowsiness assessment.

The naive detector -- "eyes closed for N frames, sound the alarm" -- fails in
both directions. It fires on every normal blink if N is small, and misses the
dangerous state if N is large, because real fatigue shows up as *slow* blinks
and long partial closures well before anyone's eyes stay shut.

So four signals are tracked, each with its own timescale:

* microsleep: eyes closed right now for longer than any blink lasts;
* PERCLOS: the fraction of the last minute spent with eyes closed, the standard
  fatigue measure in driver-monitoring research;
* yawns: mouth open wide and *held*, which is what separates a yawn from
  speech;
* head nod: the head pitching down and staying there.

Every threshold is relative to a calibrated baseline, because eye shape,
glasses and camera angle move the absolute numbers far more than tiredness
does.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

ALERT, TIRED, DROWSY, CRITICAL = "alert", "tired", "drowsy", "critical"

LEVEL_ORDER = {ALERT: 0, TIRED: 1, DROWSY: 2, CRITICAL: 3}


@dataclass
class Calibration:
    """What this person's face looks like awake, with eyes open."""

    ear_open: float
    mar_closed: float
    pitch: float = 0.0
    yaw: float = 0.0

    def closed_threshold(self, fraction: float = 0.70) -> float:
        return self.ear_open * fraction

    def open_threshold(self, fraction: float = 0.82) -> float:
        return self.ear_open * fraction

    def yawn_threshold(self, minimum: float = 0.45) -> float:
        return max(minimum, self.mar_closed + 0.35)


DEFAULT_CALIBRATION = Calibration(ear_open=0.30, mar_closed=0.05)


@dataclass
class Blink:
    seconds: float
    at: float


class BlinkDetector:
    """Eye open/closed state, blink events, and how long the eyes are shut.

    Uses two thresholds: eyes count as closed below the lower one and open
    again only above the higher one. With a single threshold, an eye resting
    near it produces a burst of phantom blinks.
    """

    def __init__(self, closed_below: float, open_above: float,
                 min_blink: float = 0.04, max_blink: float = 0.6):
        self.closed_below = closed_below
        self.open_above = open_above
        self.min_blink = min_blink
        self.max_blink = max_blink
        self.closed = False
        self.blinks: list[Blink] = []
        self.long_closures = 0
        self._closed_since: float | None = None

    def update(self, ear: float, now: float) -> Blink | None:
        """Feed one frame. Returns a Blink on the frame the eyes reopen."""
        if not self.closed and ear < self.closed_below:
            self.closed = True
            self._closed_since = now
            return None

        if self.closed and ear > self.open_above:
            self.closed = False
            started = self._closed_since if self._closed_since is not None else now
            self._closed_since = None
            seconds = now - started
            if seconds < self.min_blink:
                return None                     # a single noisy frame
            blink = Blink(seconds=seconds, at=now)
            if seconds > self.max_blink:
                self.long_closures += 1
            else:
                self.blinks.append(blink)
            return blink
        return None

    def closed_for(self, now: float) -> float:
        """Seconds the eyes have been shut, 0 if they are open."""
        if not self.closed or self._closed_since is None:
            return 0.0
        return max(0.0, now - self._closed_since)

    def rate_per_minute(self, now: float, window: float = 60.0) -> float:
        recent = [b for b in self.blinks if now - b.at <= window]
        return len(recent) * 60.0 / window

    def reset_state(self) -> None:
        """Forget the current closure -- used when the face leaves frame."""
        self.closed = False
        self._closed_since = None


class PerclosWindow:
    """Fraction of a rolling time window spent with the eyes closed.

    Integrating real elapsed time rather than counting frames means the number
    stays honest when the frame rate drops.
    """

    def __init__(self, window: float = 60.0, max_gap: float = 1.0):
        self.window = window
        self.max_gap = max_gap
        self._spans: deque[tuple[float, float, bool]] = deque()  # (end, dt, closed)
        self._last: tuple[float, bool] | None = None

    def update(self, closed: bool, now: float) -> float:
        if self._last is not None:
            last_t, last_closed = self._last
            dt = now - last_t
            # A long gap means the face was missing or the app was paused;
            # counting it either way would be a lie.
            if 0 < dt <= self.max_gap:
                self._spans.append((now, dt, last_closed))
        self._last = (now, closed)

        cutoff = now - self.window
        while self._spans and self._spans[0][0] < cutoff:
            self._spans.popleft()
        return self.value

    def pause(self) -> None:
        self._last = None

    @property
    def seconds(self) -> float:
        return sum(dt for _, dt, _ in self._spans)

    @property
    def value(self) -> float:
        total = self.seconds
        if total <= 0:
            return 0.0
        return sum(dt for _, dt, closed in self._spans if closed) / total


@dataclass
class Yawn:
    seconds: float
    at: float


class YawnDetector:
    """Mouth open past a threshold and held there.

    The hold is what matters: talking, laughing and surprise all open the mouth
    briefly, but a yawn lasts well over a second.
    """

    def __init__(self, open_above: float, close_below: float | None = None,
                 min_seconds: float = 1.2):
        self.open_above = open_above
        self.close_below = (open_above * 0.7 if close_below is None else close_below)
        self.min_seconds = min_seconds
        self.open = False
        self.yawns: list[Yawn] = []
        self._open_since: float | None = None

    def update(self, mar: float, now: float) -> Yawn | None:
        if not self.open and mar > self.open_above:
            self.open = True
            self._open_since = now
            return None

        if self.open and mar < self.close_below:
            self.open = False
            started = self._open_since if self._open_since is not None else now
            self._open_since = None
            seconds = now - started
            if seconds < self.min_seconds:
                return None                     # said something, did not yawn
            yawn = Yawn(seconds=seconds, at=now)
            self.yawns.append(yawn)
            return yawn
        return None

    def recent(self, now: float, window: float = 120.0) -> int:
        return sum(1 for y in self.yawns if now - y.at <= window)

    def reset_state(self) -> None:
        self.open = False
        self._open_since = None


@dataclass
class Assessment:
    """What the monitor thinks, and why."""

    level: str = ALERT
    reasons: list[str] = field(default_factory=list)
    ear: float = 0.0
    mar: float = 0.0
    perclos: float = 0.0
    closed_for: float = 0.0
    blink_rate: float = 0.0
    yawns: int = 0
    nod_seconds: float = 0.0
    paused: bool = False         # nothing measured: no face, calibrating, head away

    @property
    def alarming(self) -> bool:
        return LEVEL_ORDER[self.level] >= LEVEL_ORDER[DROWSY]


class FatigueMonitor:
    """Combines the four signals into one level."""

    MICROSLEEP_SECONDS = 1.1
    PERCLOS_TIRED = 0.08
    PERCLOS_DROWSY = 0.15
    PERCLOS_MIN_DATA = 15.0      # do not judge on the first few seconds
    NOD_DEGREES = 15.0
    NOD_SECONDS = 2.5            # a drowsy nod is sustained, not a glance down
    MAX_YAW = 30.0               # beyond this the eyes cannot be measured
    YAWN_WINDOW = 120.0

    def __init__(self, calibration: Calibration | None = None,
                 microsleep_seconds: float | None = None):
        self.calibration = calibration or DEFAULT_CALIBRATION
        self.microsleep_seconds = (self.MICROSLEEP_SECONDS if microsleep_seconds is None
                                   else microsleep_seconds)
        self.blinks = BlinkDetector(self.calibration.closed_threshold(),
                                    self.calibration.open_threshold())
        self.perclos = PerclosWindow()
        self.yawns = YawnDetector(self.calibration.yawn_threshold())
        self._nod_since: float | None = None
        self.last = Assessment()

    def recalibrate(self, calibration: Calibration) -> None:
        """Swap in a fresh baseline and discard everything measured before it.

        Keeping the old history would be tempting and wrong: a PERCLOS figure
        accumulated against a guessed threshold says nothing about eyes judged
        against the real one. In practice that showed up as a fresh session
        reporting 69% eyes-closed on a wide-awake face, because the two seconds
        of calibration were themselves scored with the default numbers.
        """
        self.calibration = calibration
        self.blinks = BlinkDetector(calibration.closed_threshold(),
                                    calibration.open_threshold())
        self.yawns = YawnDetector(calibration.yawn_threshold())
        self.perclos = PerclosWindow(window=self.perclos.window)
        self._nod_since = None

    def pause(self, now: float, reason: str = "no face") -> Assessment:
        """Stop measuring: no face, mid-calibration, or head turned away.

        The tally is held rather than reset, and any in-progress eye closure is
        dropped -- resuming should not credit a blink that spanned the gap.
        """
        self.blinks.reset_state()
        self.yawns.reset_state()
        self.perclos.pause()
        self._nod_since = None
        self.last = Assessment(level=ALERT, reasons=[reason], paused=True,
                               perclos=self.perclos.value)
        return self.last

    def update(self, ear: float, mar: float, pitch: float, now: float,
               yaw: float | None = None) -> Assessment:
        # An eye seen from the side is foreshortened, and its aspect ratio
        # drops for reasons that have nothing to do with being tired.
        if yaw is not None and abs(yaw - self.calibration.yaw) > self.MAX_YAW:
            return self.pause(now, reason="head turned away")

        self.blinks.update(ear, now)
        self.yawns.update(mar, now)
        perclos = self.perclos.update(self.blinks.closed, now)
        closed_for = self.blinks.closed_for(now)

        # Pitch grows as the head tips forward; only the change matters.
        drop = pitch - self.calibration.pitch
        if drop > self.NOD_DEGREES:
            if self._nod_since is None:
                self._nod_since = now
        else:
            self._nod_since = None
        nod_seconds = 0.0 if self._nod_since is None else now - self._nod_since

        level = ALERT
        reasons: list[str] = []

        if closed_for >= self.microsleep_seconds:
            level = CRITICAL
            reasons.append(f"eyes closed {closed_for:.1f}s")

        if self.perclos.seconds >= self.PERCLOS_MIN_DATA:
            if perclos >= self.PERCLOS_DROWSY:
                level = max(level, DROWSY, key=LEVEL_ORDER.get)
                reasons.append(f"eyes shut {perclos * 100:.0f}% of the last minute")
            elif perclos >= self.PERCLOS_TIRED:
                level = max(level, TIRED, key=LEVEL_ORDER.get)
                reasons.append(f"eyes shut {perclos * 100:.0f}% of the last minute")

        recent_yawns = self.yawns.recent(now, self.YAWN_WINDOW)
        if recent_yawns >= 3:
            level = max(level, DROWSY, key=LEVEL_ORDER.get)
            reasons.append(f"{recent_yawns} yawns")
        elif recent_yawns == 2:
            level = max(level, TIRED, key=LEVEL_ORDER.get)
            reasons.append("2 yawns")

        if nod_seconds >= self.NOD_SECONDS:
            level = max(level, DROWSY, key=LEVEL_ORDER.get)
            reasons.append(f"head down {nod_seconds:.1f}s")

        self.last = Assessment(
            level=level, reasons=reasons, ear=ear, mar=mar, perclos=perclos,
            closed_for=closed_for, blink_rate=self.blinks.rate_per_minute(now),
            yawns=recent_yawns, nod_seconds=nod_seconds,
        )
        return self.last

    def summary(self, now: float) -> str:
        return (f"{len(self.blinks.blinks)} blinks, "
                f"{self.blinks.long_closures} long closures, "
                f"{len(self.yawns.yawns)} yawns, "
                f"PERCLOS {self.perclos.value * 100:.0f}%")


class Calibrator:
    """Collects a few seconds of face measurements to build a baseline.

    It takes a high percentile of the eye ratio rather than the mean, because
    people blink while calibrating and a mean would quietly bake those blinks
    into "eyes open". The mouth and head measurements use the median for the
    same reason: robustness to a moment of talking or looking away.
    """

    def __init__(self, seconds: float = 2.0, ear_percentile: float = 70.0):
        self.seconds = seconds
        self.ear_percentile = ear_percentile
        self._ear: list[float] = []
        self._mar: list[float] = []
        self._pitch: list[float] = []
        self._yaw: list[float] = []
        self._started: float | None = None

    @property
    def active(self) -> bool:
        return self._started is not None

    def start(self, now: float) -> None:
        self._ear.clear()
        self._mar.clear()
        self._pitch.clear()
        self._yaw.clear()
        self._started = now

    def progress(self, now: float) -> float:
        if self._started is None:
            return 0.0
        return min(1.0, (now - self._started) / self.seconds)

    def feed(self, ear: float, mar: float, pitch: float, now: float,
             yaw: float = 0.0):
        """Returns a Calibration once enough samples have been gathered."""
        if self._started is None:
            return None
        self._ear.append(ear)
        self._mar.append(mar)
        self._pitch.append(pitch)
        self._yaw.append(yaw)
        if now - self._started < self.seconds or len(self._ear) < 5:
            return None

        import numpy as np

        calibration = Calibration(
            ear_open=float(np.percentile(self._ear, self.ear_percentile)),
            mar_closed=float(np.median(self._mar)),
            pitch=float(np.median(self._pitch)),
            yaw=float(np.median(self._yaw)),
        )
        self._started = None
        return calibration

    def cancel(self) -> None:
        self._started = None
