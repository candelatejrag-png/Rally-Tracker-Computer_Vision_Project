"""Central configuration of the volleyball vision project.

Every value that depends on OUR recording (camera position, jersey colours,
ball colour, floor line) lives here so that it can be tuned without
touching the algorithms. Positions are stored as FRACTIONS of the frame
(0.0 - 1.0) so they stay valid if the resolution changes.

Use ``python tools/pick_points.py`` to measure fractions on a real frame and
``python tools/hsv_tuner.py`` to measure the HSV range of the ball.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class CalibrationConfig:
    """Camera calibration files and chessboard description (Practice 2)."""

    images_dir: str = "calibration/images"   # chessboard photos (jpg/png)
    file: str = "calibration/calibration.npz"
    # Number of INNER corners of the chessboard, as in Practice 2.
    chessboard_shape: Tuple[int, int] = (10, 7)
    square_size_mm: float = 15.0


@dataclass
class JerseyConfig:
    """Jersey number reader (security system: pattern detection)."""

    # Reading region (x, y, w, h) as fractions of the frame.
    roi: Tuple[float, float, float, float] = (0.35, 0.20, 0.30, 0.55)
    # "auto": the border of the ROI is assumed to be jersey fabric, so the
    # digits are whatever differs from the border. "light"/"dark" force it.
    digit_polarity: str = "auto"
    blur_ksize: int = 5                 # Gaussian blur kernel (odd number)
    min_contrast: float = 25.0          # min grey std-dev inside the ROI
    min_digit_height_frac: float = 0.28  # digit height / ROI height
    max_digit_height_frac: float = 0.95
    min_aspect: float = 0.12            # digit width / height ("1" is thin)
    max_aspect: float = 1.05
    min_fill: float = 0.18              # digit pixels / bounding-box pixels
    max_fill: float = 0.92
    template_size: Tuple[int, int] = (28, 40)  # (width, height) in pixels
    min_match_score: float = 0.45       # 0-1, normalised correlation
    min_score_margin: float = 0.04      # best digit must beat the second best
    use_hole_check: bool = True         # use digit holes (0, 4, 6, 8, 9)
    use_builtin_templates: bool = True  # synthetic OpenCV-font templates


@dataclass
class SequenceConfig:
    """Sequence decoder (security system: information extraction)."""

    valid_sequence: Tuple[int, ...] = (7, 12, 4, 10)
    confirm_frames: int = 12   # identical consecutive readings to accept
    release_frames: int = 15   # empty frames needed before the next player
    allow_repeats: bool = False  # same number twice in a row is ignored
    error_hold_s: float = 3.0  # how long the error message stays on screen


@dataclass
class BallConfig:
    """Ball detector + tracker."""

    # Width (px) of the image used for detection. Smaller = faster, but the
    # ball must stay at least ~5 px in radius. 0 = use full resolution.
    proc_width: int = 960
    # "motion+color": moving AND ball-coloured (recommended).
    # "color": colour only.  "motion": movement only (e.g. white ball).
    mode: str = "motion+color"
    # List of HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255) joined with OR.
    # Our ball is red, white and green. Only the two SATURATED colours are
    # searched: white (low saturation) also appears in walls, whiteboards,
    # doors and shirts, so it is left out and the closing below fills the
    # white panels. Red needs two ranges because its hue wraps around 0/180
    # (same as red_mask_1 + red_mask_2 in Practice 1). Starting values: measure
    # yours with tools/hsv_tuner.py (one colour at a time) and adjust.
    hsv_ranges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = field(
        default_factory=lambda: [
                       ((0, 100, 60), (14, 255, 255)),    # red: our camera sees it orange-ish (H~13); wood floors are H>=15
            ((170, 100, 60), (179, 255, 255)), # red, high end; S>=100 keeps skin out
            ((60, 70, 50), (90, 255, 255)),    # green: ball H~76; wall H~40-47 stays out
        ]
    )
    # MOG2 background subtractor (Practice 5, part B).
    mog2_history: int = 300
    mog2_var_threshold: float = 25.0
    warmup_frames: int = 10
    # Shape filters, measured on the processing image.
    min_radius_px: float = 3.0
    max_radius_px: float = 40.0
    min_circularity: float = 0.45   # 1.0 = perfect circle; blur lowers it
    max_elongation: float = 3.0     # long side / short side (motion blur)
    close_ksize: int = 9            # closing kernel: fills the white panels between red and green
    # NEW (keep-ups): judge the shape on the convex hull of each blob, so a
    # ball seen as separate red/green crescents still counts as a disc. A
    # capsule smeared by motion blur (elongation 3) has hull circularity ~0.69.
    shape_on_hull: bool = False
    min_hull_circularity: float = 0.65
    min_solidity: float = 0.45      # blob area / hull area (only with shape_on_hull)    
    # NEW (keep-ups): route B checks moving discs with the normal HSV ranges
    # instead of the loose ones (skin passes the loose ones when it is close).
    color_check_strict: bool = False    
    # Route B (moving discs): fraction of red/green pixels a moving disc
    # needs to count as the ball. Too low -> white shirts or hands pass;
    # too high -> a blurred ball (colours faded) is rejected.
    min_color_fraction: float = 0.15
    # Minimum (saturation, value) used only for that check: lower than in
    # hsv_ranges because motion blur makes a fast ball look pale.
    loose_sv_min: Tuple[int, int] = (35, 40)
    # Real size of the ball: it is our ruler to convert pixels <-> metres.
    ball_diameter_m: float = 0.21   # official ball: 65-67 cm circumference
    # If you measured a fixed scale yourself (pixels per metre, full-res
    # frame, in the plane where the ball moves) put it here. None = estimate
    # it continuously from the apparent ball diameter.
    fixed_px_per_m: Optional[float] = None
    # NEW (keep-ups): measure px/m from the curvature of the free flights
    # (gravity) instead of the ball size. Works at any distance to the camera
    # and any resolution. Used when fixed_px_per_m is None; until enough clean
    # flights are seen, the ball size is used.
    gravity_scale: bool = False
    gravity_window: int = 9          # positions per parabola fit (~0.3 s at 30 fps)
    gravity_min_fits: int = 8        # clean fits needed before trusting it
    gravity_max_rms_px: float = 3.0  # proc px; a contact inside the window fits worse
    # With the scale known, keep only blobs whose radius is within these
    # fractions of the real ball radius (None = use min/max_radius_px only).
    radius_frac_range: Optional[Tuple[float, float]] = None
    # Same idea for the closing kernel of route A: size = close_frac * ball
    # radius (None = always close_ksize).
    close_frac: Optional[float] = None
    # NEW (keep-ups): a blob that MOG2 calls still is still accepted if it lies
    # within this many ball radii of the Kalman prediction (None = never).
    still_on_path_frac: Optional[float] = None
    # NEW (keep-ups): drop the track if, during stuck_window_s, everything it
    # followed stayed inside stuck_frac ball radii (a chin, a hand), so the
    # search can pick up the real ball. None = never.
    stuck_window_s: Optional[float] = None
    stuck_frac: float = 0.5
    # Trajectory continuity (gating): between two frames the ball cannot
    # travel further than max_speed * dt, wherever the prediction says.
    max_speed_mps: float = 40.0
    gate_margin_px: float = 15.0    # slack for detection noise (proc px)
    init_confirm_frames: int = 3    # consistent detections to start a track
    max_lost_s: float = 0.5         # prediction-only time before LOST
    still_grace_s: float = 3.0      # max time following a blob that shows no motion
    # A player is 'near' if this fraction of a window around the ball moves.
    player_fg_fraction: float = 0.05
    # Kalman noise (Practice 5, part D). accel_std: how violently the ball
    # may change velocity (px/s^2, proc image). Bigger = follows hits faster
    # but smooths less. measurement_noise: detection jitter in px.
    kalman_accel_std: float = 3000.0
    kalman_measurement_noise: float = 2.0


@dataclass
class SpeedConfig:
    """Ball speed estimation."""

    window_s: float = 0.10      # time window used for the velocity fit
    min_samples: int = 3        # measured samples needed inside the window
    ema_alpha: float = 0.6      # 1 = no smoothing, small = heavy smoothing
    hold_s: float = 0.20        # keep showing last value this long w/o data
    show_kmh: bool = True       # approximate, see README (hypotheses)


@dataclass
class EventConfig:
    """Keep-ups touch counter (touch / bounce / end of streak)."""

    fit_samples: int = 3            # samples on each side of a candidate
    max_fit_span_s: float = 0.45    # max duration of one side of the fit
    gravity_mps2: float = 9.81
    touch_min_dv_mps: float = 3.0   # min unexplained velocity change
    touch_rel_dv: float = 0.25      # ... and min fraction of ball speed
    min_event_interval_s: float = 0.25  # refractory time between events
    max_plausible_speed_mps: float = 12.0  # faster jumps = detector glitch (keep-ups are slow)
    rally_end_lost_s: float = 2.5   # ball unseen this long => streak over
    # Floor line (fraction of frame height; click on the window to move it).
    # A down->up change next to it is a bounce, not a touch, and a ball
    # centre below it ends the streak. None disables both rules.
    floor_y: Optional[float] = 0.95
    floor_tolerance: float = 0.04
    # After a touch the ball must leave UPWARDS at least this fast. A catch
    # (ball stops in the hands) does not pass and ends the streak.
    keepup_min_up_mps: float = 1.0
    csv_path: str = "output/events.csv"


@dataclass
class Config:
    """Root configuration object used by the whole program."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    jersey: JerseyConfig = field(default_factory=JerseyConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    events: EventConfig = field(default_factory=EventConfig)


def make_config() -> Config:
    """Return the configuration used by the program.

    The dataclass defaults above are generic. Here they are tuned for ONE
    player doing keep-ups in front of the laptop webcam (values measured on
    our recordings at home and in class).
    """
    cfg = Config()
    cfg.ball.shape_on_hull = True
    cfg.ball.color_check_strict = True
    cfg.ball.min_color_fraction = 0.08  # ball ~25% red/green; face/arms ~0%
    # Colours: two lightings seen so far.
    #  * home video (tests/WIN_20261130_23_31_46_Pro.mp4, ceiling lamp): the
    #    ball looks PALE: red H 169-177 S 43-91, green H 83-103 S 41-96.
    #  * first tuning: red seen orange-ish (H ~13), saturated.
    # Skin H 1-11 S ~46 and wood floor H 12-15 S 76-97 stay out of the low
    # red range thanks to S >= 100. Blue shirt (H >= 110) is out of green.
    cfg.ball.hsv_ranges = [
        ((0, 100, 60), (14, 255, 255)),     # red, orange-ish and saturated
        ((163, 40, 90), (179, 255, 255)),   # red/pink, also pale
        ((60, 40, 50), (105, 255, 255)),    # green, also pale
    ]
    # Scale from GRAVITY (see GravityScale in ball_tracker.py). Do NOT fix
    # px/m: it changes with the distance to the camera and the resolution
    # (home: ~690 px/m at 1920x1080; class: the player is much farther).
    # The apparent ball size is not usable either: only the red/green
    # panels are segmented (white ones vanish on a white wall/whiteboard),
    # so the radius looks ~1/3 of the real one.
    cfg.ball.gravity_scale = True
    # Keep-ups are slow (measured: at most 4-6 m/s). A small gate stops the
    # track jumping to the face, the hands or something at the bottom while
    # the ball is hidden at a contact; faster 'jumps' start a new trajectory.
    cfg.ball.max_speed_mps = 10.0
    # Once the scale is known (real ball radius r): keep blobs of radius
    # 0.28 r - 1.35 r (at a contact the hands hide part of the ball; lips
    # and fingers are smaller, the moving torso bigger), and close with a
    # kernel of 0.85 r to join the panels. Before that, generic limits.
    cfg.ball.radius_frac_range = (0.28, 1.35)
    cfg.ball.close_frac = 0.85
    cfg.ball.min_radius_px = 4.0
    cfg.ball.max_radius_px = 90.0
    cfg.ball.close_ksize = 15
    # Never follow a STILL blob: in keep-ups the ball is always moving, and
    # the lips (same pink as the ball) sit right below the contact point.
    cfg.ball.still_grace_s = 0.0
    # ... unless that still blob is exactly on the ball's predicted path:
    # in class (pale ball, whiteboard) MOG2 often calls the falling ball
    # 'still' near the hands, and the tracker jumped to the moving chin.
    # The lips at home sat ~3 ball radii from the prediction: still out.
    cfg.ball.still_on_path_frac = 1.0
    # A flying ball never stays inside half a radius for 0.4 s.
    cfg.ball.stuck_window_s = 0.4
    cfg.ball.stuck_frac = 0.5
    return cfg
