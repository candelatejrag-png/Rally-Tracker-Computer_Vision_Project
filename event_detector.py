"""Keep-ups (touch) counter from the ball trajectory.

New module (not in the practices). It only uses observable signals: the
timestamps and positions of REAL ball detections, the image scale (px/m)
and the floor line from the config.

Physical idea
-------------
Between two contacts the ball is in free flight: horizontal velocity
constant, vertical velocity changing only by gravity. So for every sample we
compare
    velocity just AFTER   vs   velocity just BEFORE + gravity * elapsed time
A large difference cannot be explained by free flight => something hit the
ball. This "unexplained velocity change" (residual) is the core signal:
    * top of a flight: vy changes sign smoothly -> fully explained by
      gravity -> residual ~ 0 -> no event.
    * short occlusion during free flight: the samples after the gap still
      agree with gravity -> no event.
    * touch / bounce / catch: residual is large -> candidate event, then
      classified by WHERE it happened and HOW the velocity changed.

Rules
-----
    TOUCH       = residual peak, not a floor bounce, the ball ARRIVES falling
                  and LEAVES the contact going up (vy < -keepup_min_up).
                  Every touch adds 1 to the current streak.
    BOUNCE      = down->up change next to the floor line.
    STREAK_END  = the streak is over (logged with the reason and the length):
                  'floor'   -> down->up bounce on the floor line,
                  'below_floor' -> ball centre under the floor line,
                  'caught'  -> big velocity change but the ball does not go up,
                  'lost'    -> ball unseen for more than rally_end_lost_s.
The best streak of the session is kept.
"""

import csv
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ball_tracker import LOST, TrackResult
from config import EventConfig
from speed_estimator import fit_velocity

TOUCH, BOUNCE, STREAK_END = "TOUCH", "BOUNCE", "STREAK_END"


@dataclass
class Sample:
    """One real detection of the ball."""

    t: float
    x: float
    y: float
    r: float
    near_player: Optional[bool]
    frame: int


@dataclass
class Event:
    """A detected event (time = moment of the contact, not of detection)."""

    id: int
    type: str
    t: float
    frame: int
    x: float
    y: float
    speed_before: float
    speed_after: float
    near_player: Optional[bool]
    note: str = ""


class EventLogger:
    """Append events to a CSV file as soon as they are detected."""

    HEADER = ["event_id", "type", "time_s", "frame", "x_px", "y_px",
              "speed_before_px_s", "speed_after_px_s", "near_player", "note"]

    def __init__(self, path: str):
        """Create the file (overwriting) and write the header."""
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._file.flush()

    def log(self, e: Event) -> None:
        """Write one event and flush, so a crash does not lose data."""
        near = "" if e.near_player is None else int(e.near_player)
        self._writer.writerow([e.id, e.type, f"{e.t:.3f}", e.frame, f"{e.x:.1f}", f"{e.y:.1f}",
                               f"{e.speed_before:.1f}", f"{e.speed_after:.1f}", near, e.note])
        self._file.flush()

    def close(self) -> None:
        """Close the CSV file."""
        self._file.close()


class EventDetector:
    """Keep-ups state machine (no streak <-> streak) fed with the tracker output."""

    def __init__(self, cfg: EventConfig, frame_size: Tuple[int, int], logger: Optional[EventLogger] = None):
        """frame_size: (width, height) of the frames given to the tracker."""
        self.cfg = cfg
        self.w, self.h = frame_size
        self.logger = logger
        self.samples: List[Sample] = []
        self.in_streak = False   # True from the first touch until the streak ends
        self.counts = {TOUCH: 0, BOUNCE: 0, STREAK_END: 0}
        self.streak = 0          # touches in the current keep-up streak
        self.best_streak = 0     # best streak of the session
        self.last_event: Optional[Event] = None
        self._events_total = 0
        self._track_id = None
        self._ppm: Optional[float] = None
        self._last_meas_t: Optional[float] = None
        self._last_sample: Optional[Sample] = None
        self._last_event_t = -1e9
        self._pending = None                       # best residual peak so far

    # ------------------------------------------------------------------ #
    def _emit(self, kind: str, s: Sample, v_before, v_after, near, note="") -> Event:
        """Register an event: counters, CSV, last-event memory."""
        self._events_total += 1
        self.counts[kind] += 1
        e = Event(self._events_total, kind, s.t, s.frame, s.x, s.y,
                  float(np.hypot(*v_before)), float(np.hypot(*v_after)), near, note)
        self.last_event = e
        self._last_event_t = s.t
        if self.logger:
            self.logger.log(e)
        return e

    def _end_streak(self, s: Optional[Sample], reason: str, out: List[Event]) -> None:
        """Close the current streak (if any) and log why it ended."""
        if self.streak == 0:
            self.in_streak = False
            return
        self.best_streak = max(self.best_streak, self.streak)
        if s is not None:
            out.append(self._emit(STREAK_END, s, (0.0, 0.0), (0.0, 0.0), s.near_player,
                                  f"{reason};touches={self.streak}"))
        self.streak = 0
        self.in_streak = False

    def reset_counts(self) -> None:
        """Forget all counters (new session) without touching the trajectory."""
        self.counts = {k: 0 for k in self.counts}
        self.streak = self.best_streak = 0
        self.in_streak = False
        self.last_event = None

    def _break_segment(self, out: List[Event]) -> None:
        """Trajectory interrupted: resolve what is pending and start clean."""
        self._flush_pending(out)
        self.samples = []

    # ------------------------------------------------------------------ #
    # Touch / bounce / catch
    # ------------------------------------------------------------------ #
    def _check_contact(self, out: List[Event]) -> None:
        """Evaluate the sample that now has `fit_samples` points on each side."""
        cfg, k = self.cfg, self.cfg.fit_samples
        c = len(self.samples) - 1 - k
        if c - k < 0:
            return
        before, after = self.samples[c - k:c + 1], self.samples[c:c + k + 1]
        if (before[-1].t - before[0].t > cfg.max_fit_span_s
                or after[-1].t - after[0].t > cfg.max_fit_span_s):
            self._flush_pending(out)
            return  # samples too sparse to say anything
        vb = fit_velocity([s.t for s in before], [s.x for s in before], [s.y for s in before])
        va = fit_velocity([s.t for s in after], [s.x for s in after], [s.y for s in after])
        # Free-flight prediction: same vx, vy increased by gravity (image y
        # points down, so gravity is positive). Gravity in px/s^2 comes from
        # the image scale: g[m/s^2] * px_per_m.
        g_px = cfg.gravity_mps2 * self._ppm
        expected = (vb[0], vb[1] + g_px * (va[2] - vb[2]))
        residual = float(np.hypot(va[0] - expected[0], va[1] - expected[1]))
        threshold = max(cfg.touch_min_dv_mps * self._ppm,
                        cfg.touch_rel_dv * max(np.hypot(vb[0], vb[1]), np.hypot(va[0], va[1])))
        if residual > threshold:
            # A hit raises the residual for several neighbouring samples.
            # Keep only the strongest one (the peak) = best contact instant.
            if self._pending is None or residual > self._pending[0]:
                flags = [n.near_player for n in self.samples[c - 1:c + 2]]
                near = None if all(f is None for f in flags) else any(f for f in flags)
                # A gap next to the candidate means the contact (if any)
                # happened while the ball was hidden: flag it in the CSV.
                dts = np.diff([n.t for n in self.samples])
                gap = max(self.samples[c].t - self.samples[c - 1].t,
                          self.samples[c + 1].t - self.samples[c].t)
                note = "after_occlusion" if gap > 2.5 * float(np.median(dts)) else ""
                self._pending = (residual, self.samples[c], vb, va, near, note)
                return
        self._flush_pending(out)

    def _flush_pending(self, out: List[Event]) -> None:
        """Turn the stored residual peak into an event (or discard it)."""
        if self._pending is None:
            return
        cfg = self.cfg
        _, s, vb, va, near, note = self._pending
        self._pending = None
        if s.t - self._last_event_t < cfg.min_event_interval_s:
            return  # same contact seen twice
        self._classify(s, vb, va, near, note, out)

    def _classify(self, s: Sample, vb, va, near, note, out: List[Event]) -> None:
        """NEW: decide what a residual peak means (touch, bounce, catch or nothing).

        vb / va: (vx, vy, t) velocity fitted just before / after the contact,
        in px/s of the image (y points DOWN, so going up means vy < 0).
        """
        cfg = self.cfg
        floor = cfg.floor_y
        if (floor is not None and s.y + s.r >= (floor - cfg.floor_tolerance) * self.h
                and vb[1] > 0 and va[1] < 0):
            # Down -> up next to the floor line: the ball bounced, streak over.
            out.append(self._emit(BOUNCE, s, vb[:2], va[:2], near, note))
            self._end_streak(s, "floor", out)
            return
        min_up = cfg.keepup_min_up_mps * self._ppm
        # The ball ARRIVED going down, and mostly DOWN (in keep-ups it falls
        # almost vertically onto the hands). A tracker that jumps sideways
        # between hands and arms (e.g. while the player throws the ball up to
        # start) moves mostly sideways, so it cannot fake a touch.
        falling = vb[1] > min_up and vb[1] > abs(vb[0])
        if va[1] < -min_up and not falling:
            # Leaves upwards but did not arrive falling: the player threw the
            # ball up from the hands to START a streak. Not a touch.
            return
        if va[1] < -min_up:
            # Arrives falling, leaves going up: a real keep-up touch.
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.in_streak = True
            extra = f"streak={self.streak}"
            out.append(self._emit(TOUCH, s, vb[:2], va[:2], near, f"{note};{extra}" if note else extra))
        elif falling and np.hypot(va[0], va[1]) < min_up:
            # Big change: the ball was FALLING and almost stops -> caught.
            # (A slow ball that was going up is just the top of a flight.)
            self._end_streak(s, "caught", out)
        # Otherwise (pushed sideways / down, e.g. a bad touch) we do not
        # count it; if the ball then falls, the floor rules end the streak.

    # ------------------------------------------------------------------ #
    def update(self, result: TrackResult, t: float, frame_index: int) -> List[Event]:
        """Add the tracker output of one frame; return the new events."""
        cfg, out = self.cfg, []
        if result.status == LOST or result.track_id != self._track_id:
            # Re-acquisition after losing the ball is NOT a change of
            # direction: never compare points of different tracks.
            self._break_segment(out)
            self._track_id = result.track_id
        if self.in_streak and self._last_meas_t is not None and t - self._last_meas_t > cfg.rally_end_lost_s:
            self._end_streak(self._last_sample, "lost", out)
        if not result.measured or result.px_per_m is None:
            return out
        self._ppm = result.px_per_m
        s = Sample(t, result.center[0], result.center[1], result.radius or 0.0, result.near_player, frame_index)
        jumped = not self.samples  # first point of a new trajectory: not trusted yet
        if self.samples:
            last = self.samples[-1]
            jump_speed = np.hypot(s.x - last.x, s.y - last.y) / max(s.t - last.t, 1e-3)
            if jump_speed > cfg.max_plausible_speed_mps * self._ppm:
                # Faster than any real ball: the detector jumped to another
                # object. Treat it as a new trajectory, not as a touch.
                self._break_segment(out)
                jumped = True
        self.samples.append(s)
        self.samples = self.samples[-150:]
        self._last_meas_t = t
        self._last_sample = s
        self._check_contact(out)
        # The camera may not see the floor: the centre of the ball under
        # the floor line already means the streak is lost.
        # Only if this point continues the ball's path: a detection that
        # suddenly appears far away (e.g. something in a bottom corner)
        # must not end the streak.
        # A falling ball CROSSES the line: some earlier point of this same
        # continuous trajectory must be above it (a track that is born
        # down there, e.g. something moving at the bottom, is not the ball).
        floor_px = None if cfg.floor_y is None else cfg.floor_y * self.h
        if (self.streak and not jumped and floor_px is not None and s.y > floor_px
                and any(p.y <= floor_px for p in self.samples[:-1])):
            self._flush_pending(out)   # a bounce right there is logged first
            self._end_streak(s, "below_floor", out)
        return out
