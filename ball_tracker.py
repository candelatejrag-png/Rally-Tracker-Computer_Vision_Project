"""Volleyball detector + tracker (fixed camera, known ball, classical vision).

Detection (every frame):
    blur -> MOG2 foreground mask (what moves)        [Practice 5, part B]
         -> HSV colour mask (what is ball-coloured)   [Practice 1, part B]
         -> combine + morphology                      [Practice 3, part B]
         -> contours + size/shape filters             [new]
Tracking:
    Kalman filter with state [x, y, vx, vy]           [Practice 5, part D]
    adapted in three ways: (1) the measurement comes from our detector
    instead of MeanShift, (2) dt is the real time between frames instead of
    1 frame, (3) when there is no detection the filter only predicts, like
    the `correct_until` experiment of the practice, and the track is dropped
    after `max_lost_s`.
"""

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import BallConfig

SEARCHING = "SEARCHING"   # no track yet
MEASURED = "MEASURED"     # ball detected in this frame (real detection)
PREDICTED = "PREDICTED"   # not detected: position extrapolated by Kalman
LOST = "LOST"             # track has just been dropped


@dataclass
class TrackResult:
    """Output of the tracker for one frame (full-resolution pixels)."""

    status: str = SEARCHING
    center: Optional[Tuple[float, float]] = None
    bbox: Optional[Tuple[int, int, int, int]] = None   # x, y, w, h
    radius: Optional[float] = None
    near_player: Optional[bool] = None   # None = could not be checked
    track_id: int = 0
    px_per_m: Optional[float] = None     # current image scale at the ball

    @property
    def measured(self) -> bool:
        """True only for real detections."""
        return self.status == MEASURED


@dataclass
class _Candidate:
    """A blob that passed the shape filters (processing-image pixels)."""

    x: float
    y: float
    r: float
    bbox: Tuple[int, int, int, int]
    circularity: float
    moving: bool = True   # overlaps real foreground motion in this frame
    color_frac: float = 1.0  # fraction of red/green pixels inside the blob

def create_kalman_filter() -> cv2.KalmanFilter:
    """Kalman filter with state [x, y, vx, vy] and measurement [x, y].

    Same structure as create_kalman_filter() of Practice 5 (constant-velocity
    model, we only observe the position). The transition and noise matrices
    are filled in every frame because dt changes.
    """
    kalman = cv2.KalmanFilter(4, 2)
    kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kalman.transitionMatrix = np.eye(4, dtype=np.float32)
    return kalman


class GravityScale:
    """NEW: image scale (px per metre) measured from GRAVITY.

    The apparent ball size is a bad ruler when only part of the ball is
    segmented (white panels in front of a white wall), and a fixed number only
    works for one camera position. But a ball in free flight follows
    y(t) = c + b*t + (g_px / 2) * t^2, and the curvature g_px (px/s^2) is
    gravity seen in the image, so  px_per_m = g_px / 9.81.

    Every new measured point, the last `window` positions are fitted with a
    parabola (np.polyfit, degree 2). Only clean fits are kept: no time gaps,
    the ball really moving, small residual (a contact inside the window makes
    a 'V' that a parabola fits badly) and curvature pointing down. The scale is
    the MEDIAN of the kept fits, so a few bad ones do not matter.
    All positions are in processing-image pixels.
    """

    def __init__(self, window: int, min_fits: int, max_rms_px: float, g: float = 9.81):
        """window: samples per fit; min_fits: fits needed before answering."""
        self.points = deque(maxlen=window)
        self.fits = deque(maxlen=120)
        self.min_fits = min_fits
        self.max_rms_px = max_rms_px
        self.g = g

    def new_track(self) -> None:
        """Positions of different tracks must never be fitted together."""
        self.points.clear()

    def add(self, t: float, y: float, radius: float) -> None:
        """Add one REAL detection (time, vertical position, radius)."""
        self.points.append((t, y))
        if len(self.points) < self.points.maxlen:
            return
        ts = np.array([p[0] for p in self.points])
        ys = np.array([p[1] for p in self.points])
        dts = np.diff(ts)
        if dts.max() > 2.0 * np.median(dts):
            return                       # missing frames inside the window
        if ys.max() - ys.min() < 2.0 * radius:
            return                       # not flying (held ball, still object)
        tt = ts - ts.mean()
        coef, res, *_ = np.polyfit(tt, ys, 2, full=True)
        rms = float(np.sqrt(res[0] / len(ys))) if res.size else 0.0
        if rms > self.max_rms_px or coef[0] <= 0:
            return                       # contact inside, jump, or upwards curve
        self.fits.append(2.0 * coef[0])  # g in px/s^2

    @property
    def px_per_m(self) -> Optional[float]:
        """Median scale, or None while there are not enough clean flights."""
        if len(self.fits) < self.min_fits:
            return None
        return float(np.median(self.fits)) / self.g


class BallTracker:
    """Detect the ball in each frame and follow it over time."""

    def __init__(self, cfg: BallConfig):
        """Create the background model and the empty track."""
        self.cfg = cfg
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history, varThreshold=cfg.mog2_var_threshold, detectShadows=True)
        self.kalman: Optional[cv2.KalmanFilter] = None
        self.track_id = 0
        self.frames_seen = 0
        self.scale = 1.0
        self._last_t: Optional[float] = None
        self._last_meas_t: Optional[float] = None
        self._last_meas_xy: Optional[Tuple[float, float]] = None
        self._last_bbox_wh = (0, 0)
        self._last_motion_t: Optional[float] = None
        self._radii = deque(maxlen=30)      # recent radii -> stable scale
        self.gravity = (GravityScale(cfg.gravity_window, cfg.gravity_min_fits, cfg.gravity_max_rms_px)
                        if cfg.gravity_scale else None)
        self._radius_limits = (cfg.min_radius_px, cfg.max_radius_px)
        self._close_ksize = cfg.close_ksize
        self._track_pts = deque()           # (t, x, y) of the current track, for _is_stuck
        self._tentatives: List[List[tuple]] = []
        self.debug = {}                     # intermediate masks for figures

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #
    def _color_mask(self, hsv: np.ndarray, loose: bool = False) -> np.ndarray:
        """OR of all configured HSV ranges (as the two reds of Practice 1).

        loose=True keeps the hue ranges but lowers the minimum saturation and
        brightness to `loose_sv_min`. Motion blur mixes the red and green
        panels with the white ones, so a fast ball looks pale (low
        saturation) although its hue is still red or green.
        """
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in self.cfg.hsv_ranges:
            lower = np.array(lower)
            if loose:
                lower[1] = min(lower[1], self.cfg.loose_sv_min[0])
                lower[2] = min(lower[2], self.cfg.loose_sv_min[1])
            mask |= cv2.inRange(hsv, lower, np.array(upper))
        return mask

    def _detect(self, small: np.ndarray, gate: Optional[Tuple[float, float, float]]):
        """Return (candidates, foreground mask) for one processing image.

        gate: (x, y, radius) small circle around the last real position of
        the tracked ball. Inside it colour alone is enough, so a ball that is
        momentarily still (slow at the top of a flight) is not lost just because "it
        does not move". The circle is small on purpose: a ball that does not
        move is, by definition, where it was.
        """
        cfg = self.cfg
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        fg = None
        if cfg.mode != "color":
            fg = self.mog2.apply(blur)
            # MOG2 marks shadows with 127 and foreground with 255: keep 255.
            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        color = self._color_mask(hsv) if cfg.mode != "motion" else None

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self._close_ksize, self._close_ksize))
        masks = []
        if cfg.mode == "color":
            masks.append(color)
        elif cfg.mode == "motion":
            masks.append(fg.copy())
        else:
            # Route A - colour AND motion. Dilating the motion mask tolerates
            # small misalignments between "moving" and "ball-coloured" pixels.
            allowed = cv2.dilate(fg, k5, iterations=2)
            if gate is not None:
                cv2.circle(allowed, (int(gate[0]), int(gate[1])), int(gate[2]), 255, -1)
            masks.append(cv2.bitwise_and(color, allowed))
            # Route B - motion blobs, checked afterwards for ball colour.
            # NEW: our ball is red, white and green. White cannot be searched
            # by colour (walls, whiteboards and shirts are white too), so in
            # route A the white panels are holes that only the closing can
            # fill, and with motion blur the colours mix and fade. A moving
            # ball, however, is ONE full disc in the MOG2 mask, white panels
            # included. Route B takes those discs and keeps only the ones
            # that contain enough red/green pixels (min_color_fraction), so a
            # moving white shirt or hand is rejected.
            masks.append(fg.copy())
        self.debug = {"foreground": fg, "color": color}

        candidates = []
        for route, mask in enumerate(masks):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)    # remove specks
            # Closing joins the pieces of a multi-colour ball: in route A
            # only the red and green panels pass the colour test and the
            # white panels are holes. The kernel must be at least as wide as
            # a white panel in the image: too small -> the ball breaks into
            # pieces that fail the circularity test; too big -> the ball
            # merges with nearby red/green objects.
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc if route == 0 else k5)
            self.debug["combined" if route == 0 else "motion_blobs"] = mask
                        # NEW (keep-ups): with the player close to the camera, the LOOSE
            # colour test lets skin through (face/arms: ~65% "loose red", but
            # ~0% with the normal ranges, while the ball keeps ~25%). So in
            # this mode route B checks the blob with the normal ranges.
            colour_check = (self._color_mask(hsv, loose=not cfg.color_check_strict)
                            if route == 1 else None)
            for c in self._shape_candidates(mask, fg, colour_check):
                # The same ball found by both routes: keep it once.
                if all(np.hypot(c.x - o.x, c.y - o.y) > max(c.r, o.r) for o in candidates):
                    candidates.append(c)
        return candidates, fg

    def _shape_candidates(self, mask: np.ndarray, fg: Optional[np.ndarray],
                          color: Optional[np.ndarray]) -> List[_Candidate]:
        """Blobs of a binary mask with the size and shape of the ball.

        If `color` is given, a blob must also contain at least
        `min_color_fraction` of ball-coloured (red/green) pixels.
        """
        cfg = self.cfg
        # NEW - contours. cv2.findContours(mask, mode, method) receives a
        # binary image and returns one list of boundary points per blob
        # (RETR_EXTERNAL = only outer boundaries; CHAIN_APPROX_SIMPLE =
        # compress straight segments to save memory).
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if area < 3.0 or perimeter == 0:
                continue
            # NEW - cv2.minAreaRect(points) returns the smallest ROTATED
            # rectangle containing the blob: ((cx, cy), (w, h), angle).
            # A fast ball is smeared by motion blur into a capsule whose
            # SHORT side is still the ball diameter, so the short side gives
            # a radius that does not depend on the speed.
            if cfg.shape_on_hull:
                # NEW (keep-ups): measure the shape on the CONVEX HULL of the
                # blob. cv2.convexHull(points) returns the smallest convex
                # polygon that contains them (a rubber band around the blob).
                # Close to the camera, the Molten is seen as red/green
                # crescents with big white holes (white panels, or white panels
                # in front of a white wall for MOG2). The blob itself is ragged
                # (low circularity), but its hull is still the ball disc.
                shape = cv2.convexHull(cnt)
                blob_area = area
                area, perimeter = cv2.contourArea(shape), cv2.arcLength(shape, True)
                if area < 3.0 or perimeter == 0:
                    continue
                # Solidity = blob area / hull area. The ball fills at least
                # about half of its hull; scattered pieces of a shirt or an arm
                # whose hull happens to be round fill much less (~0.35).
                if blob_area / area < cfg.min_solidity:
                    continue
                min_circ = cfg.min_hull_circularity
            else:
                shape, min_circ = cnt, cfg.min_circularity
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(shape)            
            minor, major = min(rw, rh), max(rw, rh)
            radius = minor / 2.0
            # Circularity = 4*pi*area / perimeter^2: 1 for a circle, lower for
            # ragged or elongated shapes (arms, shirts, lines).
            circularity = 4.0 * np.pi * area / (perimeter ** 2)
            if not (self._radius_limits[0] <= radius <= self._radius_limits[1]):
                continue
            if major / max(minor, 1e-3) > cfg.max_elongation:
                continue
            if circularity < min_circ:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if color is not None:
                # Pixels of this blob (filled contour) that are red/green.
                inside = np.zeros((bh, bw), np.uint8)
                cv2.drawContours(inside, [cnt - [bx, by]], -1, 255, -1)
                coloured = np.count_nonzero(color[by:by + bh, bx:bx + bw] & inside)
                color_frac = coloured / max(np.count_nonzero(inside), 1)
                if color_frac < cfg.min_color_fraction:
                    continue
            else:
                color_frac = 1.0
            # Does this blob overlap pixels that MOG2 says are moving?
            moving = True if fg is None else bool(
                np.count_nonzero(fg[by:by + bh, bx:bx + bw]) > 0.2 * bw * bh)
            candidates.append(_Candidate(cx, cy, radius, (bx, by, bw, bh), circularity, moving, color_frac))
        return candidates

    # ------------------------------------------------------------------ #
    # Scale helpers
    # ------------------------------------------------------------------ #
    def _median_radius(self) -> Optional[float]:
        """Median of the recent radii (robust to one bad segmentation)."""
        return float(np.median(self._radii)) if self._radii else None

    def _px_per_m_proc(self, radius: Optional[float] = None) -> Optional[float]:
        """Pixels per metre in the processing image at the ball depth."""
        if self.cfg.fixed_px_per_m is not None:
            return self.cfg.fixed_px_per_m * self.scale
        if self.gravity is not None and self.gravity.px_per_m is not None:
            return self.gravity.px_per_m
        r = radius if radius is not None else self._median_radius()
        return None if r is None else 2.0 * r / self.cfg.ball_diameter_m

    def _ball_radius(self) -> float:
        """Real ball radius (proc px): from the gravity scale if known, else
        the median measured radius (an underestimate if only part is seen)."""
        if self.gravity is not None and self.gravity.px_per_m:
            return 0.5 * self.cfg.ball_diameter_m * self.gravity.px_per_m
        return self._median_radius() or self.cfg.min_radius_px

    def _is_stuck(self, t: float, c: _Candidate) -> bool:
        """NEW: has the track stayed (almost) in place for stuck_window_s?"""
        cfg = self.cfg
        if cfg.stuck_window_s is None:
            return False
        self._track_pts.append((t, c.x, c.y))
        while self._track_pts and t - self._track_pts[0][0] > cfg.stuck_window_s:
            self._track_pts.popleft()
        if t - self._track_pts[0][0] < 0.8 * cfg.stuck_window_s:
            return False                     # not enough history yet
        xs = np.array([p[1] for p in self._track_pts])
        ys = np.array([p[2] for p in self._track_pts])
        spread = max(xs.max() - xs.min(), ys.max() - ys.min())
        return spread < cfg.stuck_frac * self._ball_radius()

    def _reach(self, dt: float, radius: Optional[float] = None) -> float:
        """Max distance (proc px) the ball can physically travel in dt."""
        ppm = self._px_per_m_proc(radius)
        if ppm is None:
            return 1e9
        return self.cfg.max_speed_mps * ppm * dt + self.cfg.gate_margin_px

    # ------------------------------------------------------------------ #
    # Track management
    # ------------------------------------------------------------------ #
    def _set_dt(self, dt: float) -> None:
        """Write dt into the Kalman matrices.

        Transition: x += vx*dt, y += vy*dt. Process noise: we model unknown
        accelerations (gravity, hits) of standard deviation `accel_std`; an
        acceleration a during dt changes the velocity by a*dt and the position
        by a*dt^2/2, hence the two variances below.
        """
        f = np.eye(4, dtype=np.float32)
        f[0, 2] = f[1, 3] = dt
        self.kalman.transitionMatrix = f
        a = self.cfg.kalman_accel_std
        q_pos, q_vel = (0.5 * a * dt * dt) ** 2, (a * dt) ** 2
        self.kalman.processNoiseCov = np.diag([q_pos, q_pos, q_vel, q_vel]).astype(np.float32)

    def _start_track(self, points: List[tuple]) -> None:
        """Initialise the Kalman filter from a confirmed tentative track."""
        (t0, x0, y0, _), (t1, x1, y1, _) = points[-2], points[-1]
        dt = max(t1 - t0, 1e-3)
        self.kalman = create_kalman_filter()
        self.kalman.measurementNoiseCov = (np.eye(2, dtype=np.float32)
                                           * self.cfg.kalman_measurement_noise ** 2)
        self.kalman.statePost = np.array([[x1], [y1], [(x1 - x0) / dt], [(y1 - y0) / dt]], np.float32)
        self.kalman.errorCovPost = np.diag([4.0, 4.0, 1e4, 1e4]).astype(np.float32)
        self.track_id += 1
        self._track_pts.clear()
        if self.gravity is not None:
            self.gravity.new_track()
        self._radii.clear()
        for p in points:
            self._radii.append(p[3])
        self._tentatives = []

    def _drop_track(self) -> None:
        """Forget the current track."""
        self.kalman = None
        self._last_meas_t = None
        self._last_meas_xy = None
        self._last_motion_t = None

    def _update_tentatives(self, candidates: List[_Candidate], t: float) -> Optional[_Candidate]:
        """Grow short tentative tracks; return a candidate when one is confirmed.

        Problem: a single blob can be a false alarm (a red shirt, a
        reflection). A real ball produces detections in consecutive frames at
        physically reachable distances. Each tentative is a list of
        (t, x, y, r); a candidate extends the tentative whose last point is
        closest within reach, otherwise it starts a new one. Tentatives that
        are not extended in a frame are discarded.
        """
        used, grown = set(), []
        for points in self._tentatives:
            lt, lx, ly, lr = points[-1]
            reach = self._reach(max(t - lt, 1e-3), lr)
            best, best_d = None, reach
            for i, c in enumerate(candidates):
                d = float(np.hypot(c.x - lx, c.y - ly))
                if i not in used and d <= best_d:
                    best, best_d = i, d
            if best is not None:
                used.add(best)
                c = candidates[best]
                grown.append((points + [(t, c.x, c.y, c.r)], c))
        new = [([(t, c.x, c.y, c.r)], c) for i, c in enumerate(candidates) if i not in used]
        self._tentatives = [p for p, _ in grown + new]
        # A track may only START on something that actually moved (at least
        # one radius): a static ball-coloured object (bench, poster, another
        # ball on the floor) can never become "the ball", even if the
        # background model glitches.
        confirmed = [(p, c) for p, c in grown
                     if len(p) >= self.cfg.init_confirm_frames
                     and np.hypot(p[-1][1] - p[0][1], p[-1][2] - p[0][2]) >= max(3.0, p[-1][3])]
        if not confirmed:
            return None
        if self.cfg.color_check_strict:
            # NEW (keep-ups): start on the most ball-coloured, biggest blob,
            # not just the roundest one (a face or a fist can be round too).
            points, cand = max(confirmed, key=lambda pc: (pc[1].color_frac * pc[1].r, pc[1].circularity))
        else:
            points, cand = max(confirmed, key=lambda pc: pc[1].circularity)
        self._start_track(points)
        return cand

    def _near_player(self, fg: Optional[np.ndarray], c: _Candidate) -> Optional[bool]:
        """Is there a big moving blob (a player) right next to the ball?

        Counts foreground pixels in a square window around the ball, ignoring
        the ball itself. This is a 2D test: a player standing behind the ball
        in depth also gives True (see ambiguities in the README).
        """
        if fg is None:
            return None
        half = int(4 * c.r) + 2
        x0, y0 = max(0, int(c.x) - half), max(0, int(c.y) - half)
        x1, y1 = min(fg.shape[1], int(c.x) + half), min(fg.shape[0], int(c.y) + half)
        window = fg[y0:y1, x0:x1].copy()
        cv2.circle(window, (int(c.x) - x0, int(c.y) - y0), int(1.8 * c.r) + 1, 0, -1)
        return bool(np.count_nonzero(window) > self.cfg.player_fg_fraction * window.size)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(self, frame: np.ndarray, t: float) -> TrackResult:
        """Process one frame taken at time t (seconds) and return the track."""
        cfg = self.cfg
        h, w = frame.shape[:2]
        self.scale = min(1.0, cfg.proc_width / w) if cfg.proc_width > 0 else 1.0
        small = frame if self.scale == 1.0 else cv2.resize(
            frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        dt = (t - self._last_t) if self._last_t is not None else 1.0 / 30.0
        dt = dt if dt > 0 else 1.0 / 30.0
        self._last_t = t
        self.frames_seen += 1
        self._radius_limits = (cfg.min_radius_px, cfg.max_radius_px)
        self._close_ksize = cfg.close_ksize
        if self.gravity is not None and self.gravity.px_per_m:
            # NEW: once the scale is known, so is the real size of the ball
            # (whatever the distance to the camera): only blobs of about that
            # size can be the ball. Smaller pieces (lips, fingers) and bigger
            # ones (the moving torso) are dropped, and the closing is just
            # big enough to join the red/green panels of THIS ball.
            r_exp = 0.5 * cfg.ball_diameter_m * self.gravity.px_per_m
            if cfg.radius_frac_range is not None:
                lo, hi = cfg.radius_frac_range
                self._radius_limits = (max(3.0, lo * r_exp), hi * r_exp)
            if cfg.close_frac is not None:
                self._close_ksize = max(3, int(cfg.close_frac * r_exp) | 1)   # odd size

        # Predict first: the prediction defines where we expect the ball.
        prediction, gate = None, None
        if self.kalman is not None:
            self._set_dt(dt)
            prediction = self.kalman.predict().ravel().copy()
            reach = self._reach(t - self._last_meas_t)
            still_radius = 2.5 * (self._median_radius() or cfg.min_radius_px) + cfg.gate_margin_px
            gate = (self._last_meas_xy[0], self._last_meas_xy[1], still_radius)

        candidates, fg = self._detect(small, gate)
        if self.frames_seen <= cfg.warmup_frames and cfg.mode != "color":
            candidates = []  # background model not reliable yet

        result = TrackResult(track_id=self.track_id)
        chosen: Optional[_Candidate] = None

        if self.kalman is None:
            chosen = self._update_tentatives(candidates, t)
            if chosen is None:
                return result  # SEARCHING
            result.track_id = self.track_id
        else:
            # Data association: among the blobs the ball could physically
            # have reached since its last real position, take the one closest
            # to the Kalman prediction (a wrong radius is penalised).
            r_ref = self._median_radius() or 1.0
            best_cost = None
            # A still blob is accepted only for a while after the track last
            # showed real motion (a held ball is never still for long); this
            # stops the track from sticking to a static ball-coloured object.
            allow_still = (t - self._last_motion_t) <= cfg.still_grace_s
            # NEW: MOG2 can miss a ball that IS moving (a pale ball over a white
            # wall looks like a 'shadow'; the contact zone is visited so often
            # that it enters the background). A 'still' blob lying right where
            # the Kalman filter expects the ball is accepted: it is on the path.
            on_path = None if cfg.still_on_path_frac is None else cfg.still_on_path_frac * self._ball_radius()
            for c in candidates:
                dist = np.hypot(c.x - gate[0], c.y - gate[1])
                if c.moving and dist > reach:
                    continue  # too far to be the same ball
                if not c.moving and not (allow_still and dist <= still_radius) and not (
                        on_path is not None and np.hypot(c.x - prediction[0], c.y - prediction[1]) <= on_path):
                    continue  # static blob that is not our resting ball
                cost = np.hypot(c.x - prediction[0], c.y - prediction[1]) + 20.0 * abs(c.r - r_ref) / r_ref
                if best_cost is None or cost < best_cost:
                    chosen, best_cost = c, cost
            if chosen is not None:
                self.kalman.correct(np.array([[chosen.x], [chosen.y]], np.float32))

        inv = 1.0 / self.scale
        if chosen is not None:
            self._radii.append(chosen.r)
            if self.gravity is not None:
                self.gravity.add(t, chosen.y, self._median_radius())
            self._last_meas_t, self._last_meas_xy = t, (chosen.x, chosen.y)
            if chosen.moving or self._last_motion_t is None:
                self._last_motion_t = t
            if self._is_stuck(t, chosen):
                # NEW: what we follow has barely moved for a while: a flying
                # ball never does that, a chin or a hand does. Let it go so the
                # search can find the real ball again.
                self._drop_track()
                result.status = LOST
                return result
            bx, by, bw, bh = chosen.bbox
            self._last_bbox_wh = (bw, bh)
            result.status = MEASURED
            result.center = (chosen.x * inv, chosen.y * inv)
            result.bbox = (int(bx * inv), int(by * inv), int(bw * inv), int(bh * inv))
            result.near_player = self._near_player(fg, chosen)
        else:
            # No detection: coast on the prediction, but not forever.
            px, py = float(prediction[0]), float(prediction[1])
            outside = not (0 <= px < small.shape[1] and 0 <= py < small.shape[0])
            if outside or (t - self._last_meas_t) > cfg.max_lost_s:
                self._drop_track()
                result.status = LOST
                return result
            bw, bh = self._last_bbox_wh
            result.status = PREDICTED
            result.center = (px * inv, py * inv)
            result.bbox = (int((px - bw / 2) * inv), int((py - bh / 2) * inv), int(bw * inv), int(bh * inv))
        r = self._median_radius()
        result.radius = None if r is None else r * inv
        ppm = self._px_per_m_proc()
        result.px_per_m = None if ppm is None else ppm * inv
        return result
