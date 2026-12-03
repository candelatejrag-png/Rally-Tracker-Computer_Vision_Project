"""Load the offline calibration and correct the distortion of the video.

The calibration itself is done by calibrate_camera.py (Practice 2, part A).
This module is what main.py uses afterwards. The correction follows
Practice 2, part B (question B.1): build the maps once with
initUndistortRectifyMap and apply them to every frame with cv2.remap. The
practice used the fisheye version (cv2.fisheye.initUndistortRectifyMap)
because that camera had a fisheye lens; ours is a normal camera calibrated
with cv2.calibrateCamera, so the non-fisheye cv2.initUndistortRectifyMap is
used with the same arguments.
"""

from typing import Tuple

import cv2
import numpy as np


def load_calibration(path: str) -> dict:
    """Load the file saved by calibrate_camera.py."""
    data = np.load(path)
    return {"intrinsics": data["intrinsics"], "dist_coeffs": data["dist_coeffs"],
            "image_size": tuple(int(v) for v in data["image_size"]), "rms": float(data["rms"])}


class Undistorter:
    """Remove the lens distortion from every frame."""

    def __init__(self, calibration: dict, frame_size: Tuple[int, int]):
        """Build the undistortion maps once.

        Args:
            calibration: dict returned by load_calibration().
            frame_size: (width, height) of the frames we are going to correct.
        """
        intrinsics = calibration["intrinsics"].astype(np.float64).copy()
        cal_w, cal_h = calibration["image_size"]
        w, h = frame_size

        # NEW (not in the practice): the intrinsic matrix is expressed in
        # pixels of the calibration resolution. If the video has another
        # resolution with the same aspect ratio, fx and cx scale with the
        # width and fy and cy with the height. The distortion coefficients
        # do not change. If we always record at the calibration resolution
        # this block does nothing.
        self.scaled = (w, h) != (cal_w, cal_h)
        self.aspect_mismatch = abs(w / h - cal_w / cal_h) > 0.01
        if self.scaled:
            intrinsics[0, :] *= w / cal_w
            intrinsics[1, :] *= h / cal_h

        # Same call as in Practice 2 (B.1): identity rotation and the same
        # intrinsics for the corrected image.
        dim = (w, h)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            intrinsics, calibration["dist_coeffs"], np.eye(3), intrinsics, dim, cv2.CV_16SC2)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Return the undistorted frame (cv2.remap, as in Practice 2 B.1)."""
        return cv2.remap(frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
