"""Classical (no deep learning) reader of 1- or 2-digit jersey numbers.

Pipeline inside the on-screen reading region (ROI):
    grey -> Gaussian blur -> Otsu threshold -> polarity fix -> morphology
    -> connected components -> geometric filters -> template matching.

Reused from the practices:
    * Practice 1: colour-space conversion and binary masks.
    * Practice 3: Gaussian smoothing before thresholding, binarisation and
      morphological opening/closing (there implemented by hand as
      custom_erode/custom_dilate; here the equivalent cv2.morphologyEx).
New: Otsu threshold, connected components and template matching, explained
where they are used.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import JerseyConfig


@dataclass
class DigitDetection:
    """One recognised digit: bounding box in frame coordinates, value, score."""

    bbox: Tuple[int, int, int, int]
    digit: int
    score: float


@dataclass
class JerseyReading:
    """Result of reading one frame."""

    number: Optional[int] = None                  # None = nothing readable
    digits: List[DigitDetection] = field(default_factory=list)
    binary: Optional[np.ndarray] = None           # ROI mask (for debugging)
    roi_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)


def normalize_digit(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Fit a binary digit into a fixed canvas keeping its aspect ratio.

    The aspect ratio is kept on purpose: a "1" must stay thin, otherwise it
    would be stretched and look like a filled block.

    Args:
        mask: binary image cropped to the digit (digit = 255).
        size: (width, height) of the output canvas.
    """
    w_out, h_out = size
    h, w = mask.shape[:2]
    scale = min(w_out / w, h_out / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h_out, w_out), np.uint8)
    x0, y0 = (w_out - new_w) // 2, (h_out - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)[1]


def build_builtin_templates(size: Tuple[int, int]) -> Dict[int, List[np.ndarray]]:
    """Draw digits 0-9 with OpenCV fonts so the reader works with no files.

    These are generic shapes: the hole check (hole_signature) makes the
    reading independent of the jersey typeface.
    """
    templates: Dict[int, List[np.ndarray]] = {d: [] for d in range(10)}
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]
    for digit in range(10):
        for font in fonts:
            for thickness in (8, 16):
                canvas = np.zeros((200, 200), np.uint8)
                cv2.putText(canvas, str(digit), (30, 160), font, 5.0, 255, thickness, cv2.LINE_AA)
                ys, xs = np.where(canvas > 127)
                crop = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                templates[digit].append(normalize_digit(crop, size))
    return templates


def hole_signature(mask: np.ndarray) -> str:
    """Describe the holes of a digit: 'none', 'top', 'middle', 'bottom', 'two'.

    NEW - topology as a font-independent clue. Whatever the typeface, an 8
    has two holes, a 6 has one in its lower half, a 9 one in its upper half,
    a 0 one in the middle and 1, 2, 3, 5, 7 have none.
    cv2.findContours with RETR_CCOMP returns the contours organised in two
    levels: outer boundaries and the boundaries of their holes. `hierarchy`
    has one row per contour [next, previous, first_child, parent]; a contour
    whose parent is not -1 is a hole.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return "none"
    h, w = mask.shape
    holes = []
    for cnt, info in zip(contours, hierarchy[0]):
        # Ignore pin-holes produced by noise (< 2 % of the digit box).
        if info[3] != -1 and cv2.contourArea(cnt) >= 0.02 * w * h:
            m = cv2.moments(cnt)
            holes.append(m["m01"] / m["m00"] / h)   # vertical centre, 0 = top
    if len(holes) >= 2:
        return "two"
    if not holes:
        return "none"
    return "top" if holes[0] < 0.42 else "bottom" if holes[0] > 0.58 else "middle"


# Digits compatible with each hole signature. 4 appears in several groups
# because closed and open "4" shapes both exist.
HOLE_GROUPS = {
    "none": (1, 2, 3, 4, 5, 7),
    "top": (9, 4),
    "middle": (0, 4),
    "bottom": (6,),
    "two": (8,),
}


class JerseyReader:
    """Find and recognise the number shown inside the reading region."""

    def __init__(self, cfg: JerseyConfig):
        """Build the digit templates."""
        self.cfg = cfg
        self.templates: Dict[int, List[np.ndarray]] = {d: [] for d in range(10)}
        if cfg.use_builtin_templates:
            for d, lst in build_builtin_templates(cfg.template_size).items():
                self.templates[d] += lst

    def roi_rect(self, frame_shape) -> Tuple[int, int, int, int]:
        """Convert the fractional ROI of the config into pixels (x, y, w, h)."""
        h, w = frame_shape[:2]
        fx, fy, fw, fh = self.cfg.roi
        return int(fx * w), int(fy * h), int(fw * w), int(fh * h)

    def binarize(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return a mask of the ROI where digit pixels are 255, or None.

        None means "not enough contrast": the region is flat (empty wall,
        plain shirt), so there is nothing to read.
        """
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        k = self.cfg.blur_ksize
        gray = cv2.GaussianBlur(gray, (k, k), 0)
        if gray.std() < self.cfg.min_contrast:
            return None

        # NEW - Otsu threshold. Problem: a fixed threshold (as in Practice 3's
        # binarize) breaks when the room lighting or the shirt colour changes.
        # Otsu looks at the grey histogram of THIS region and picks the
        # threshold that best separates it into two groups (digit / fabric)
        # by maximising the variance between both groups.
        # cv2.threshold(img, thresh, maxval, flags) -> (used threshold, mask);
        # with THRESH_OTSU the `thresh` argument (0) is ignored.
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Polarity: we need digit = white whatever the shirt colours are.
        # The player fills the ROI with the shirt, so the ROI BORDER is fabric.
        # If most border pixels are white, fabric is white -> invert the mask.
        if self.cfg.digit_polarity == "dark":
            bw = 255 - bw
        elif self.cfg.digit_polarity == "auto":
            border = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
            if border.mean() > 127:
                bw = 255 - bw

        # Opening (erode then dilate) removes specks; closing (dilate then
        # erode) fills pinholes inside the strokes. Same idea as Practice 3-B.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        return bw

    def segment(self, bw: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """Return the digit candidates as (bbox, mask) sorted left to right."""
        cfg = self.cfg
        roi_h, roi_w = bw.shape

        # NEW - connected components. Groups touching white pixels into blobs
        # and, unlike an outer contour, keeps the HOLES of 0, 4, 6, 8, 9 which
        # are essential to tell digits apart.
        # cv2.connectedComponentsWithStats(mask, connectivity) returns:
        #   n      number of labels (label 0 is the background),
        #   labels image where each pixel holds the id of its blob,
        #   stats  per blob [x, y, width, height, area],
        #   centroids (unused).
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        blobs = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            touches_border = x <= 0 or y <= 0 or x + w >= roi_w or y + h >= roi_h
            aspect = w / h
            fill = area / (w * h)
            if touches_border:
                continue  # sleeves, collar, background: not a digit
            if not (cfg.min_digit_height_frac <= h / roi_h <= cfg.max_digit_height_frac):
                continue  # too small (logo, letters) or too big
            if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
                continue  # digits are taller than wide
            if not (cfg.min_fill <= fill <= cfg.max_fill):
                continue  # thin scribbles or solid blocks
            mask = np.where(labels[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
            blobs.append(((int(x), int(y), int(w), int(h)), mask))

        if not blobs:
            return []
        # A jersey number is 1 or 2 digits of the SAME height on the SAME line.
        ref = max(blobs, key=lambda b: b[0][3])
        rx, ry, rw, rh = ref[0]
        group = [b for b in blobs
                 if b[0][3] >= 0.7 * rh and abs((b[0][1] + b[0][3] / 2) - (ry + rh / 2)) <= 0.25 * rh]
        if len(group) > 2:
            return []  # more than two "digits": cluttered view, do not guess
        group.sort(key=lambda b: b[0][0])
        if len(group) == 2:
            gap = group[1][0][0] - (group[0][0][0] + group[0][0][2])
            if gap > rh:  # too far apart to be one number
                group = [ref]
        return group

    def classify(self, mask: np.ndarray) -> Tuple[int, float]:
        """Return (digit, score) of the best matching template.

        NEW - template matching. Each candidate is resized to the template
        size and compared with every stored template using normalised
        cross-correlation: cv2.matchTemplate(image, template, method) slides
        the template over the image and returns a map of similarity values.
        Here both have the same size, so the map is a single number in
        [-1, 1]: 1 = identical shapes, 0 = unrelated. TM_CCOEFF_NORMED
        subtracts the mean of both images first, which makes the score
        independent of how thick/bright the digit is overall.
        """
        sample = normalize_digit(mask, self.cfg.template_size)
        # Only digits whose topology agrees with the blob are compared. This
        # removes the typical confusions of pure correlation (6 vs 5, 8 vs 3,
        # 9 vs 0) when the jersey font differs from the templates.
        allowed = HOLE_GROUPS[hole_signature(mask)] if self.cfg.use_hole_check else range(10)
        scores = []
        for digit in allowed:
            best = max((float(cv2.matchTemplate(sample, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                        for tpl in self.templates[digit]), default=-1.0)
            scores.append((best, digit))
        scores.sort(reverse=True)
        best_score, best_digit = scores[0]
        # Ambiguous: the two best digits are almost equally similar.
        if len(scores) > 1 and best_score - scores[1][0] < self.cfg.min_score_margin:
            return best_digit, -1.0
        return best_digit, best_score

    def read(self, frame: np.ndarray) -> JerseyReading:
        """Read the jersey number inside the ROI of a full frame."""
        x0, y0, w, h = self.roi_rect(frame.shape)
        reading = JerseyReading(roi_rect=(x0, y0, w, h))
        bw = self.binarize(frame[y0:y0 + h, x0:x0 + w])
        reading.binary = bw
        if bw is None:
            return reading
        value = ""
        for (bx, by, bwid, bh), mask in self.segment(bw):
            digit, score = self.classify(mask)
            if score < self.cfg.min_match_score:
                return reading  # one unsure digit invalidates the reading
            reading.digits.append(DigitDetection((x0 + bx, y0 + by, bwid, bh), digit, score))
            value += str(digit)
        if value:
            reading.number = int(value)
        return reading
