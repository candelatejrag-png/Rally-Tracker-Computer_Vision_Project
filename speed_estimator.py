"""Ball speed in pixels per second (and an approximate km/h).

New module (not in the practices). Key points:
    * Speed = distance / TIME BETWEEN FRAMES. The times are the frame
      timestamps (video time or capture time), never the processing FPS.
    * Only REAL detections are used. Predicted positions come from the
      Kalman model itself, so using them would "measure" our own assumption.
    * Noise is reduced twice: a straight-line least-squares fit over a short
      time window, then an exponential moving average.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ball_tracker import TrackResult
from config import SpeedConfig


def fit_velocity(times: Sequence[float], xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Least-squares velocity of a short piece of trajectory.

    Fits x(t) and y(t) with straight lines; the slopes are vx and vy.
    Compared with (last - previous) / dt this averages the detection jitter
    of all the samples. np.polyfit(t, values, 1) receives the sample times
    and values and returns [slope, intercept] of the best line.

    For a ball under gravity y(t) is a parabola; the slope of the best line
    through evenly spaced samples of a parabola equals its true velocity at
    the MEAN time of the samples, which is why that time is also returned.

    Returns:
        (vx, vy, t_mean)
    """
    t = np.asarray(times, dtype=np.float64)
    t_mean = float(t.mean())
    vx = float(np.polyfit(t - t_mean, np.asarray(xs, dtype=np.float64), 1)[0])
    vy = float(np.polyfit(t - t_mean, np.asarray(ys, dtype=np.float64), 1)[0])
    return vx, vy, t_mean


@dataclass
class SpeedReading:
    """Speed shown on screen. None = not enough reliable observations."""

    px_per_s: Optional[float] = None
    kmh: Optional[float] = None   # approximate, image-plane only


class SpeedEstimator:
    """Sliding-window speed estimator fed with the tracker output."""

    def __init__(self, cfg: SpeedConfig):
        """Store the configuration and start with no data."""
        self.cfg = cfg
        self._samples = deque()   # (t, x, y) of real detections
        self._track_id = None
        self._ema: Optional[float] = None
        self._last_valid_t: Optional[float] = None
        self._last_ppm: Optional[float] = None

    def _reset(self) -> None:
        """Forget the history (new track or ball lost)."""
        self._samples.clear()
        self._ema = None
        self._last_valid_t = None

    def update(self, result: TrackResult, t: float) -> SpeedReading:
        """Add the tracker result of the frame taken at time t."""
        cfg = self.cfg
        if result.track_id != self._track_id or result.center is None:
            # New track or no ball: never mix points of different flights.
            self._reset()
            self._track_id = result.track_id
        if result.measured:
            self._samples.append((t, result.center[0], result.center[1]))
            self._last_ppm = result.px_per_m
        # Keep only the samples inside the time window.
        while self._samples and t - self._samples[0][0] > cfg.window_s:
            self._samples.popleft()

        if result.measured and len(self._samples) >= cfg.min_samples:
            ts, xs, ys = zip(*self._samples)
            vx, vy, _ = fit_velocity(ts, xs, ys)
            speed = float(np.hypot(vx, vy))
            # Exponential moving average: alpha weights the newest value.
            self._ema = speed if self._ema is None else cfg.ema_alpha * speed + (1 - cfg.ema_alpha) * self._ema
            self._last_valid_t = t
        elif self._last_valid_t is None or t - self._last_valid_t > cfg.hold_s:
            # Too long without reliable data: show "--" instead of a stale
            # or invented number.
            self._ema = None

        reading = SpeedReading(px_per_s=self._ema)
        if self._ema is not None and cfg.show_kmh and self._last_ppm:
            reading.kmh = self._ema / self._last_ppm * 3.6
        return reading
