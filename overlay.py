"""Drawing of all the on-screen information (HUD).

Everything is drawn INTO the frame, so the saved demo video contains the
states, the ball box, the speed, the counters and the processing FPS.
Uses the drawing calls already seen in the practices (cv2.rectangle,
cv2.putText, cv2.circle, cv2.line).
"""

from typing import List, Optional

import cv2
import numpy as np

from ball_tracker import MEASURED, PREDICTED, TrackResult
from event_detector import STREAK_END, TOUCH, EventDetector
from jersey_reader import JerseyReading
from sequence_decoder import ERROR, UNLOCKED, SequenceDecoder
from speed_estimator import SpeedReading

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, ORANGE, RED, WHITE, YELLOW = (0, 220, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255), (0, 255, 255)


def draw_panel(frame: np.ndarray, lines: List[tuple], origin=(10, 10)) -> None:
    """Draw text lines on a darkened box so they are readable on any image.

    lines: list of (text, colour). The box is darkened by blending that
    region with black: cv2.addWeighted(a, wa, b, wb, 0) returns a*wa + b*wb.
    """
    scale = max(0.5, frame.shape[1] / 1600.0)
    line_h = int(30 * scale)
    width = int(max(cv2.getTextSize(t, FONT, scale, 2)[0][0] for t, _ in lines)) + 20
    height = line_h * len(lines) + 12
    x, y = origin
    x2, y2 = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    region = frame[y:y2, x:x2]
    frame[y:y2, x:x2] = cv2.addWeighted(region, 0.35, np.zeros_like(region), 0.65, 0)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (x + 10, y + line_h * (i + 1)), FONT, scale, color, 2, cv2.LINE_AA)


def draw_security(frame: np.ndarray, reading: JerseyReading, decoder: SequenceDecoder) -> None:
    """Draw the reading region, the recognised digits and the sequence state."""
    x, y, w, h = reading.roi_rect
    color = GREEN if reading.number is not None else WHITE
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    for d in reading.digits:
        bx, by, bw, bh = d.bbox
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), YELLOW, 2)
        cv2.putText(frame, f"{d.digit} ({d.score:.2f})", (bx, by - 6), FONT, 0.6, YELLOW, 2)
    # Confirmation bar under the region: fills while the reading is stable.
    cv2.rectangle(frame, (x, y + h + 6), (x + int(w * decoder.confirm_ratio), y + h + 16), GREEN, -1)

    done, total = decoder.progress
    slots = [str(n) for n in decoder.sequence] + ["_"] * (total - done)
    lines = [("SECURITY: show jersey numbers", WHITE), ("Sequence: " + " ".join(slots), YELLOW)]
    if decoder.state == ERROR:
        lines.append(("WRONG SEQUENCE - resetting ('r' = reset now)", RED))
    elif decoder.state == UNLOCKED:
        lines.append(("UNLOCKED - tracker enabled", GREEN))
    elif decoder.waiting_release:
        lines.append((f"Read {decoder.sequence[-1]} OK - next player, please", GREEN))
    else:
        current = "--" if reading.number is None else str(reading.number)
        lines.append((f"Player {done + 1}/{total}  reading: {current}", WHITE))
    draw_panel(frame, lines)


def draw_tracking(frame: np.ndarray, result: TrackResult, speed: SpeedReading,
                  events: EventDetector, t: float) -> None:
    """Draw the ball box, the speed, the counters and the last event."""
    if result.bbox is not None:
        x, y, w, h = result.bbox
        if result.status == MEASURED:
            # Real detection: thick green box.
            cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 3)
            cv2.putText(frame, "BALL", (x, y - 8), FONT, 0.6, GREEN, 2)
        elif result.status == PREDICTED:
            # Kalman prediction only: thin orange box + explicit label, so
            # nobody mistakes an extrapolation for a detection.
            cv2.rectangle(frame, (x, y), (x + w, y + h), ORANGE, 1)
            cv2.putText(frame, "PREDICTED", (x, y - 8), FONT, 0.6, ORANGE, 2)

    status_color = {MEASURED: GREEN, PREDICTED: ORANGE}.get(result.status, RED)
    if speed.px_per_s is None:
        speed_text = "Speed: -- (not enough data)"
    else:
        speed_text = f"Speed: {speed.px_per_s:.0f} px/s"
        if speed.kmh is not None:
            speed_text += f"  (~{speed.kmh:.0f} km/h approx, image plane)"
    c = events.counts
    draw_keepup_counter(frame, events)
    lines = [(f"TRACKER: {result.status}", status_color), (speed_text, WHITE),
             (f"total touches {c[TOUCH]} | streaks ended {c[STREAK_END]}", YELLOW)]
    e = events.last_event
    if e is not None:
        fresh = t - e.t < 1.5
        lines.append((f"Last event: {e.type} @ {e.t:.2f} s", GREEN if fresh else WHITE))
        if fresh:
            cv2.circle(frame, (int(e.x), int(e.y)), 22, YELLOW, 2)
    draw_panel(frame, lines)


def draw_keepup_counter(frame: np.ndarray, events: EventDetector) -> None:
    """Big touch counter (top-right), best streak and floor line."""
    h, w = frame.shape[:2]
    scale = max(1.0, w / 640.0)
    text, best = f"{events.streak}", f"best {events.best_streak}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 2.2 * scale, int(4 * scale))
    (bw, bh), _ = cv2.getTextSize(best, FONT, 0.7 * scale, 2)
    box_w = max(tw, bw) + int(40 * scale)
    x0, y0 = w - box_w - 10, 10
    y1 = y0 + th + bh + int(45 * scale)
    region = frame[y0:y1, x0:w - 10]
    frame[y0:y1, x0:w - 10] = cv2.addWeighted(region, 0.35, np.zeros_like(region), 0.65, 0)
    cv2.putText(frame, "TOQUES", (x0 + 10, y0 + int(22 * scale)), FONT, 0.6 * scale, WHITE, 2, cv2.LINE_AA)
    # The number flashes green right after a touch.
    e = events.last_event
    fresh = e is not None and e.type == TOUCH and events.samples and events.samples[-1].t - e.t < 0.3
    cv2.putText(frame, text, (x0 + 15, y0 + th + int(30 * scale)), cv2.FONT_HERSHEY_DUPLEX,
                2.2 * scale, GREEN if fresh else WHITE, int(4 * scale), cv2.LINE_AA)
    cv2.putText(frame, best, (x0 + 15, y1 - int(10 * scale)), FONT, 0.7 * scale, YELLOW, 2, cv2.LINE_AA)
    if events.cfg.floor_y is not None:
        fy = int(events.cfg.floor_y * h)
        cv2.line(frame, (0, fy), (w, fy), RED, 2)
        cv2.putText(frame, "floor (click to move)", (10, fy - 8), FONT, 0.5 * scale, RED, 1, cv2.LINE_AA)


def draw_footer(frame: np.ndarray, fps: float, t: float, undistorted: bool) -> None:
    """Draw processing FPS and frame time at the bottom-left corner."""
    text = f"Processing FPS: {fps:5.1f} | frame time: {t:7.2f} s | undistort: {'ON' if undistorted else 'OFF'}"
    h = frame.shape[0]
    scale = max(0.5, frame.shape[1] / 1600.0)
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
    cv2.rectangle(frame, (0, h - th - 16), (tw + 20, h), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, h - 8), FONT, scale, WHITE, 2, cv2.LINE_AA)


def draw_zones(frame: np.ndarray, events: EventDetector) -> None:
    """Debug view: floor line from the config."""
    h, w = frame.shape[:2]
    if events.cfg.floor_y is not None:
        cv2.line(frame, (0, int(events.cfg.floor_y * h)), (w, int(events.cfg.floor_y * h)), (255, 0, 255), 1)
