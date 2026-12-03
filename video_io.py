"""Video input/output: camera or file in, annotated video out, FPS meter.

Reused: the camera loop of Lab_Project/src/test.py (cv2.VideoCapture with
CAP_DSHOW on Windows, frame size request) and cv2.VideoWriter from
Practice 5 (task B.4).

Important idea of this module: there are TWO different clocks.
    * Frame time  -> WHEN each image was taken. Used for physics (speed,
                     events). For a file it is frame_index / file_fps; for a
                     camera it is the moment the frame was grabbed.
    * Processing FPS -> how fast OUR program runs. Only a performance figure.
If the program runs slower, the processing FPS drops but the frame times (and
therefore the measured ball speed) must not change.
"""

import os
import platform
import time
from typing import Optional, Tuple

import cv2
import numpy as np


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a camera, asking for a resolution (the driver may ignore it)."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # avoids slow start/warnings
    else:
        cap = cv2.VideoCapture(index)
        # NEW: ask for compressed MJPG frames. Many laptop webcams send raw
    # (YUY2) frames by default and, at 1280x720 or more, the USB link only
    # allows 5-10 fps in that format; with MJPG they reach 30 fps.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # Keep at most one frame waiting: we always process the newest image,
    # so the on-screen counter is not delayed (ignored by some drivers).
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if cap.isOpened():
        got_w, got_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera {index}: {got_w}x{got_h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps reported by the driver")
        if (got_w, got_h) != (width, height):
            print(f"WARNING: asked for {width}x{height}; the camera gave {got_w}x{got_h}")
    return cap


class FrameSource:
    """Unified reader for a live camera or a video file."""

    def __init__(self, video: Optional[str] = None, camera: int = 0,
                 width: int = 1280, height: int = 720):
        """Open the video file if given, otherwise the camera."""
        self.is_file = video is not None
        if self.is_file:
            self.cap = cv2.VideoCapture(video)
        else:
            self.cap = open_camera(camera, width, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {'video ' + video if self.is_file else 'camera ' + str(camera)}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if self.is_file and self.fps <= 1.0:
            self.fps = 30.0  # broken metadata: assume 30
        self.frame_index = -1
        self._t0 = None

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Return (ok, frame, frame_time_seconds)."""
        ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0
        self.frame_index += 1
        if self.is_file:
            # Video time: independent of how long we take to process.
            t = self.frame_index / self.fps
        else:
            # Capture time: taken right after the grab. time.perf_counter()
            # is a monotonic high-resolution clock (never jumps backwards).
            now = time.perf_counter()
            if self._t0 is None:
                self._t0 = now
            t = now - self._t0
        return True, frame, t

    def release(self) -> None:
        """Close the source."""
        self.cap.release()


class LazyVideoWriter:
    """cv2.VideoWriter that chooses the right FPS before opening the file.

    Problem it solves: a VideoWriter needs the FPS when it is created. With a
    file we know it, but with a camera the real rate is whatever our loop
    achieves (e.g. 24 fps even if the camera says 30). If we wrote with the
    wrong number the saved demo would play too fast or too slow.
    Solution: keep the first `probe_frames` frames in memory, measure the real
    rate from their timestamps and only then create the writer.
    """

    def __init__(self, path: str, fps: Optional[float] = None, probe_frames: int = 30):
        """Create the writer. If fps is None it is measured from timestamps."""
        self.path = path
        self.fps = fps
        self.probe_frames = probe_frames
        self._buffer = []
        self._times = []
        self._writer = None
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

    def _open(self, frame: np.ndarray) -> None:
        """Create the underlying cv2.VideoWriter and flush buffered frames."""
        if self.fps is None:
            span = self._times[-1] - self._times[0]
            self.fps = (len(self._times) - 1) / span if span > 0 else 30.0
        h, w = frame.shape[:2]
        # 'mp4v' = MPEG-4 codec, available in the standard OpenCV wheels.
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
        for f in self._buffer:
            self._writer.write(f)
        self._buffer = []

    def write(self, frame: np.ndarray, t: float) -> None:
        """Add one annotated frame taken at time t."""
        if self._writer is not None:
            self._writer.write(frame)
            return
        self._buffer.append(frame.copy())
        self._times.append(t)
        if self.fps is not None or len(self._buffer) >= self.probe_frames:
            self._open(frame)

    def release(self) -> None:
        """Flush and close the file."""
        if self._writer is None and self._buffer:
            if self.fps is None and len(self._buffer) < 2:
                self.fps = 30.0
            self._open(self._buffer[0])
        if self._writer is not None:
            self._writer.release()


class FpsMeter:
    """Processing FPS, smoothed so the number on screen is readable."""

    def __init__(self, alpha: float = 0.1):
        """alpha: weight of the newest frame (small = steadier number)."""
        self.alpha = alpha
        self.fps = 0.0
        self._last = None
        self.history = []

    def tick(self) -> float:
        """Call once per processed frame; returns the smoothed FPS."""
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                # Exponential moving average: new = a*inst + (1-a)*old.
                self.fps = inst if self.fps == 0 else self.alpha * inst + (1 - self.alpha) * self.fps
                self.history.append(inst)
        self._last = now
        return self.fps
