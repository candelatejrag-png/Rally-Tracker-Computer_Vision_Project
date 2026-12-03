"""Volleyball vision system - main program.

Flow:  frame -> undistort -> [SECURITY: read 4 jersey numbers in order]
                          -> [TRACKING: ball box + speed + keep-up touches]
                          -> HUD -> screen + recorded video + events CSV

Examples:
    python main.py                                   (webcam 0, keep-ups counter)
    python main.py --skip-security                   (straight to the counter)
    python main.py --video clips/toques.mp4          (repeatable test with a recorded video)
    python main.py --sequence 7 12 4 10

Keys: q/ESC quit | r reset sequence | d debug masks + floor line |
      p save pipeline stage images | SPACE pause |
      n new keep-ups session (counters to 0) | mouse click: move floor line
"""

import argparse
import os
from typing import Optional

import cv2

from ball_tracker import BallTracker, TrackResult
from calibration_utils import Undistorter, load_calibration
from config import Config, make_config
from event_detector import EventDetector, EventLogger
from jersey_reader import JerseyReader
from overlay import draw_footer, draw_security, draw_tracking, draw_zones
from sequence_decoder import ERROR, UNLOCKED, SequenceDecoder
from speed_estimator import SpeedEstimator, SpeedReading
from video_io import FpsMeter, FrameSource, LazyVideoWriter


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description="Volleyball vision system")
    p.add_argument("--video", help="video file instead of the camera")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--sequence", type=int, nargs="+", help="valid jersey sequence, e.g. 7 12 4 10")
    p.add_argument("--calibration", help="path to calibration .npz")
    p.add_argument("--no-undistort", action="store_true")
    p.add_argument("--skip-security", action="store_true", help="start directly in tracking (tests)")
    p.add_argument("--record", default="output/demo.mp4", help="annotated output video")
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--events", help="events CSV path")
    p.add_argument("--no-display", action="store_true", help="run without windows (tests)")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def save_stages(folder: str, raw, frame, reading, tracker: Optional[BallTracker], annotated) -> None:
    """Save every transformation of the current frame (figures for the report)."""
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, "1_raw.png"), raw)
    cv2.imwrite(os.path.join(folder, "2_undistorted.png"), frame)
    if reading is not None and reading.binary is not None:
        cv2.imwrite(os.path.join(folder, "3_jersey_binary.png"), reading.binary)
    if tracker is not None:
        for i, (name, img) in enumerate(tracker.debug.items()):
            if img is not None:
                cv2.imwrite(os.path.join(folder, f"{3 + i}_ball_{name}.png"), img)
    cv2.imwrite(os.path.join(folder, "9_output.png"), annotated)
    print("Stage images saved in", folder)


def run(args: argparse.Namespace, cfg: Optional[Config] = None) -> dict:
    """Run the whole system. Returns a summary dict (used by the tests)."""
    cfg = cfg or make_config()
    if args.sequence:
        cfg.sequence.valid_sequence = tuple(args.sequence)
    if args.calibration:
        cfg.calibration.file = args.calibration
    if args.events:
        cfg.events.csv_path = args.events

    source = FrameSource(args.video, args.camera, args.width, args.height)
    ok, raw, t = source.read()
    if not ok:
        raise RuntimeError("The source returned no frames.")
    h, w = raw.shape[:2]

    # --- Calibration: loaded from disk (computed offline) ----------------
    undistorter = None
    if not args.no_undistort:
        if os.path.exists(cfg.calibration.file):
            calib = load_calibration(cfg.calibration.file)
            undistorter = Undistorter(calib, (w, h))
            print(f"Calibration loaded (RMS {calib['rms']:.3f} px, calibrated at {calib['image_size']}).")
            if undistorter.aspect_mismatch:
                print("WARNING: video aspect ratio differs from the calibration one; "
                      "recalibrate at the recording resolution.")
        else:
            print(f"WARNING: {cfg.calibration.file} not found -> running WITHOUT undistortion. "
                  "Run calibrate_camera.py first.")

    reader = JerseyReader(cfg.jersey)
    decoder = SequenceDecoder(cfg.sequence)
    tracker = BallTracker(cfg.ball)
    speed_est = SpeedEstimator(cfg.speed)
    logger = EventLogger(cfg.events.csv_path)
    events = EventDetector(cfg.events, (w, h), logger)
    fps_meter = FpsMeter()
    writer = None
    if not args.no_record:
        # File: we know its FPS. Camera: measured from the first frames.
        writer = LazyVideoWriter(args.record, fps=source.fps if source.is_file else None)

    window = "Volleyball vision"
    if not args.no_display:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, flags, param):
            """NEW: left click sets the floor line at that height (fraction of the frame)."""
            if event == cv2.EVENT_LBUTTONDOWN:
                cfg.events.floor_y = y / float(h)
                print(f"Floor line set at {cfg.events.floor_y:.2f} of the frame height")
        cv2.setMouseCallback(window, on_mouse)

    unlocked = args.skip_security
    debug, paused = False, False
    stats = {"frames": 0, "tracking_frames": 0, "measured": 0, "predicted": 0, "unlock_time": None, "errors": 0}
    print(f"Valid sequence: {cfg.sequence.valid_sequence}")

    while ok:
        frame = undistorter(raw) if undistorter is not None else raw
        view = frame.copy()
        reading = None

        if not unlocked:
            # ---------------- SECURITY STATE ----------------------------
            reading = reader.read(frame)
            was_error = decoder.state == ERROR
            decoder.update(reading.number, t)
            stats["errors"] += decoder.state == ERROR and not was_error
            draw_security(view, reading, decoder)
            if decoder.state == UNLOCKED:
                unlocked = True
                stats["unlock_time"] = t
        else:
            # ---------------- TRACKING STATE ----------------------------
            result: TrackResult = tracker.update(frame, t)
            speed: SpeedReading = speed_est.update(result, t)
            events.update(result, t, source.frame_index)
            if debug:
                draw_zones(view, events)
            draw_tracking(view, result, speed, events, t)
            stats["tracking_frames"] += 1
            stats["measured"] += result.status == "MEASURED"
            stats["predicted"] += result.status == "PREDICTED"

        draw_footer(view, fps_meter.tick(), t, undistorter is not None)
        if writer is not None:
            writer.write(view, t)
        stats["frames"] += 1

        if not args.no_display:
            cv2.imshow(window, view)
            if debug and unlocked:
                for name, img in tracker.debug.items():
                    if img is not None:
                        cv2.imshow(name, img)
            while True:
                key = cv2.waitKey(1 if not paused else 50) & 0xFF
                if key == ord(" "):
                    paused = not paused
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("p"):
                    save_stages("output/stages", raw, frame, reading, tracker if unlocked else None, view)
                elif key == ord("r"):
                    # Full reset: forget the sequence and lock the tracker.
                    decoder.reset()
                    unlocked = False
                    tracker = BallTracker(cfg.ball)
                    speed_est = SpeedEstimator(cfg.speed)
                elif key == ord("n"):
                    events.reset_counts()   # start a new session (counters to 0)
                if not paused or key in (ord("q"), 27):
                    break
            if key in (ord("q"), 27):
                break
        if args.max_frames and stats["frames"] >= args.max_frames:
            break
        ok, raw, t = source.read()

    source.release()
    logger.close()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    hist = fps_meter.history
    stats.update({
        "fps_mean": sum(hist) / len(hist) if hist else 0.0,
        "fps_min": min(hist) if hist else 0.0,
        "counts": dict(events.counts),
        "best_streak": max(events.best_streak, events.streak),
        "sequence": list(decoder.sequence),
        "decoder_state": decoder.state,
        "unlocked": unlocked,
    })
    print(f"Frames: {stats['frames']} | mean processing FPS: {stats['fps_mean']:.1f} | events: {stats['counts']}")
    print(f"Best keep-up streak: {stats['best_streak']} touches")
    print(f"Events CSV: {cfg.events.csv_path}" + ("" if args.no_record else f" | video: {args.record}"))
    return stats


if __name__ == "__main__":
    run(parse_args())
