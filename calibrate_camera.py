"""Offline camera calibration, following Practice 2 (part A) step by step.

Run it BEFORE the main program:

    python calibrate_camera.py

It uses the chessboard photos stored in the project folder
``calibration/images/`` (jpg, jpeg or png). The steps are the ones of the
practice:

    A.1 load_images()                     -> load the photos
    A.2 cv2.findChessboardCorners()       -> detect the corners
        cv2.cornerSubPix()                -> refine them
    A.3 cv2.drawChessboardCorners()       -> check the detections
    A.4 get_chessboard_points()           -> 3D coordinates of the corners
    A.5 cv2.calibrateCamera()             -> intrinsics, distortion, RMS

The only addition with respect to the practice is the last step: the result
(intrinsic matrix, distortion coefficients, RMS and calibration resolution)
is saved to ``calibration/calibration.npz`` so that main.py can load it.
"""

import argparse
import copy
import glob
import json
import os
from typing import List

import cv2
import numpy as np

from config import Config


def sanity_check(intrinsics, dist_coeffs, rvecs, tvecs, valid_corners, image_size, rms) -> list:
    """Check whether the calibration makes physical sense (not in the practice).

    A low RMS alone does NOT prove the calibration is right: if all the
    photos show the board from the same angle, the optimisation can fit the
    corners perfectly with absurd parameters (e.g. a huge focal length that
    is compensated by a huge board distance). These checks compare the result
    with what a real webcam or phone camera looks like.

    Returns the list of warning messages (empty = everything looks fine).
    """
    w, h = image_size
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    k1, k2 = dist_coeffs.ravel()[:2]
    warnings = []

    # 1) Field of view. fx is the focal length in pixels; the horizontal
    #    angle the camera sees is 2*atan((w/2)/fx). Webcams and phone main
    #    cameras see roughly 50-90 degrees.
    hfov = 2 * np.degrees(np.arctan(w / 2 / fx))
    vfov = 2 * np.degrees(np.arctan(h / 2 / fy))
    print(f"  Field of view: {hfov:.1f} x {vfov:.1f} degrees (typical: 50-90 horizontal)")
    if not 35 <= hfov <= 120:
        warnings.append(f"Field of view {hfov:.1f} deg is not a real webcam/phone value.")

    # 2) Square pixels: fx and fy should be almost equal.
    print(f"  fx / fy = {fx / fy:.3f} (expected ~1.00)")
    if abs(fx / fy - 1) > 0.05:
        warnings.append("fx and fy differ by more than 5%.")

    # 3) Principal point near the image centre.
    off_x, off_y = abs(cx - w / 2) / w, abs(cy - h / 2) / h
    print(f"  Principal point offset from centre: {100 * off_x:.1f}% x, {100 * off_y:.1f}% y (expected < 10%)")
    if off_x > 0.10 or off_y > 0.10:
        warnings.append("Principal point is far from the image centre.")

    # 4) Distortion coefficients of a normal (non-fisheye) lens are small.
    print(f"  k1 = {k1:.3f}, k2 = {k2:.3f} (expected |k1| < 1, |k2| < 5)")
    if abs(k1) > 1 or abs(k2) > 5:
        warnings.append("Distortion coefficients are huge: the model is fitting noise.")

    # 5) Board distance (tz of the extrinsics, in mm): compare with reality.
    distances = [float(t[2, 0]) for t in tvecs]
    print(f"  Board distance to camera: {min(distances) / 10:.0f}-{max(distances) / 10:.0f} cm "
          "(compare with the real distance when the photos were taken)")

    # 6) Variety of views: tilt of the board with respect to the image plane.
    tilts = [np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rvecs]
    print(f"  Board tilt: {min(tilts):.0f}-{max(tilts):.0f} degrees (want several views at 20-45)")
    if max(tilts) < 15:
        warnings.append("Every photo shows the board almost face-on: tilt it in some photos.")

    # 7) Coverage: which part of the image the corners reach (3x3 grid).
    pts = np.concatenate([c.reshape(-1, 2) for c in valid_corners])
    grid, _, _ = np.histogram2d(pts[:, 1] / h, pts[:, 0] / w, bins=3, range=[[0, 1], [0, 1]])
    covered = int((grid > 0).sum())
    print(f"  Image coverage: corners seen in {covered}/9 zones of a 3x3 grid")
    for row in grid:
        print("   ", " ".join("X" if v > 0 else "." for v in row))
    if covered < 7:
        warnings.append("The board never reaches the edges/corners of the image.")

    # 8) RMS
    if rms > 1.0:
        warnings.append(f"RMS {rms:.2f} px is high: remove blurred photos and repeat.")
    return warnings


def load_images(filenames: List) -> List:
    """Load a list of images from disk (Practice 2, task A.1)."""
    return [cv2.imread(filename) for filename in filenames]


def show_image(image: np.ndarray) -> None:
    """Show an image until a key is pressed (Practice 2, task A.3)."""
    cv2.imshow("Chessboard corners", image)
    cv2.waitKey()
    cv2.destroyAllWindows()


def write_image(filename: str, image: np.ndarray) -> None:
    """Save an image to disk (Practice 2, task A.3)."""
    cv2.imwrite(filename, image)


def get_chessboard_points(chessboard_shape, dx, dy) -> np.ndarray:
    """Return the 3D coordinates of the board corners (Practice 2, task A.4).

    The reference system is fixed to the board, so every corner has Z = 0.
    """
    points = []

    for y in range(chessboard_shape[1]):
        for x in range(chessboard_shape[0]):
            points.append([x * dx, y * dy, 0])

    return np.array(points, dtype=np.float32)


def main() -> None:
    """Calibrate the camera with the photos of the calibration folder."""
    cfg = Config().calibration
    parser = argparse.ArgumentParser(description="Chessboard calibration (Practice 2)")
    parser.add_argument("--images", default=cfg.images_dir, help="folder with the chessboard photos")
    parser.add_argument("--out", default=cfg.file, help="output .npz file")
    parser.add_argument("--show", action="store_true", help="show the detected corners on screen")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # A.1 Load the images of the calibration folder
    # ------------------------------------------------------------------
    # A relative folder is looked up from the current directory first and,
    # if it does not exist there, next to this script. This way the script
    # works whatever folder it is launched from.
    folder = args.images
    if not os.path.isdir(folder) and not os.path.isabs(folder):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    folder = os.path.abspath(folder)
    print(f"Looking for photos in: {folder}")
    if not os.path.isdir(folder):
        raise SystemExit("That folder does not exist. Create it and put the chessboard photos inside.")

    # Every file in the folder or its subfolders whose extension (in any
    # upper/lower case) is a picture format OpenCV can read.
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".jfif", ".tif", ".tiff")
    imgs_path = sorted(
        os.path.join(root, name)
        for root, _, files in os.walk(folder)
        for name in files
        if name.lower().endswith(extensions))
    imgs = load_images(imgs_path)
    # cv2.imread returns None for files it cannot decode: drop them.
    unreadable = [p for p, img in zip(imgs_path, imgs) if img is None]
    imgs_path = [p for p, img in zip(imgs_path, imgs) if img is not None]
    imgs = [img for img in imgs if img is not None]
    print(f"Number of images: {len(imgs)}")
    for p in unreadable:
        print(f"  Could not read (skipped): {p}")
    if len(imgs) == 0:
        found = []
        for root, _, files in os.walk(folder):
            found += [os.path.relpath(os.path.join(root, f), folder) for f in files]
        print("Files in that folder:", found[:20] if found else "(none)")
        raise SystemExit("No chessboard images found.")
    sizes = {img.shape[:2] for img in imgs}
    if len(sizes) > 1:
        raise SystemExit(f"The photos have different sizes {sizes}: they must all be "
                         "taken with the same camera and resolution.")

    # ------------------------------------------------------------------
    # A.2 Find the corners and refine them
    # ------------------------------------------------------------------
    chessboard_shape = cfg.chessboard_shape      # inner corners of the board
    # For each image it returns a success flag and the detected corner coordinates.
    corners = [cv2.findChessboardCorners(img, chessboard_shape) for img in imgs]
    print(f"Successful detections: {sum(found for found, points in corners)}")

    corners_copy = copy.deepcopy(corners)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

    # cv2.cornerSubPix() needs grayscale images.
    imgs_gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]

    corners_refined = []
    for i in range(len(imgs)):
        found, points = corners_copy[i]
        # Not every detection has to be successful, so we add a condition.
        if found:
            # cv2.cornerSubPix(gray_img, corners, window_size, excluded_area, criteria)
            refined_points = cv2.cornerSubPix(imgs_gray[i], points, (5, 5), (-1, -1), criteria)
            corners_refined.append((found, refined_points))
        else:
            corners_refined.append((found, points))

    # ------------------------------------------------------------------
    # A.3 Check the detections by drawing them
    # ------------------------------------------------------------------
    results_folder = os.path.join(os.path.dirname(args.out) or ".", "results")
    os.makedirs(results_folder, exist_ok=True)
    imgs_refined = copy.deepcopy(imgs)
    saved = 0
    for i in range(len(imgs)):
        found, refined_points = corners_refined[i]
        if found:
            cv2.drawChessboardCorners(imgs_refined[i], chessboard_shape, refined_points, found)
            if saved < 2:   # two examples are enough for the report
                write_image(os.path.join(results_folder, f"corners_{saved}.png"), imgs_refined[i])
                if args.show:
                    show_image(imgs_refined[i])
                saved += 1

    # ------------------------------------------------------------------
    # A.4 3D coordinates of the corners (one set per valid image)
    # ------------------------------------------------------------------
    dx = cfg.square_size_mm   # mm
    dy = cfg.square_size_mm   # mm
    chessboard_points = [get_chessboard_points(chessboard_shape, dx, dy)
                         for found, points in corners_refined if found]

    # ------------------------------------------------------------------
    # A.5 Calibrate
    # ------------------------------------------------------------------
    # Filter data and get only those with adequate detections.
    # The 3D and 2D points must correspond to exactly the same images.
    valid_corners = [points.astype(np.float32) for found, points in corners_refined if found]
    if len(valid_corners) < 3:
        raise SystemExit("At least 3 images with a detected chessboard are needed.")

    # OpenCV needs size as (width, height)
    image_size = (imgs[0].shape[1], imgs[0].shape[0])

    rms, intrinsics, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        chessboard_points, valid_corners, image_size, None, None)

    # Obtain extrinsics
    extrinsics = list(map(lambda rvec, tvec: np.hstack((cv2.Rodrigues(rvec)[0], tvec)), rvecs, tvecs))

    # Print outputs
    print("Intrinsics:\n", intrinsics)
    print("Distortion coefficients:\n", dist_coeffs)
    print("Root mean squared reprojection error:\n", rms)
    print("Extrinsics, first valid image:\n", extrinsics[0])
    print("Calibration resolution (width, height):\n", image_size)

    # ------------------------------------------------------------------
    # Extra step (not in the practice): error of each photo
    # ------------------------------------------------------------------
    # cv2.projectPoints(3D points, rvec, tvec, K, dist) returns where the
    # board corners SHOULD appear with the calibrated model; the distance to
    # the detected corners is the error of that photo. A photo much worse
    # than the rest (blurred, paper not flat) should be removed and the
    # calibration repeated.
    valid_names = [os.path.basename(p) for p, (found, _) in zip(imgs_path, corners_refined) if found]
    print("\nError per photo (px):")
    for name, obj_pts, img_pts, rvec, tvec in zip(valid_names, chessboard_points, valid_corners, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj_pts, rvec, tvec, intrinsics, dist_coeffs)
        err = np.sqrt(((projected.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2).sum(axis=1).mean())
        flag = "  <- much worse than the rest: consider removing it" if err > 2 * rms else ""
        print(f"  {name}: {err:.2f}{flag}")

    # ------------------------------------------------------------------
    # Extra step (not in the practice): does the result make sense?
    # ------------------------------------------------------------------
    print("\nSanity checks:")
    warnings = sanity_check(intrinsics, dist_coeffs, rvecs, tvecs, valid_corners, image_size, rms)
    if warnings:
        print("\nWARNING - the calibration is probably NOT valid:")
        for w in warnings:
            print("  -", w)
    else:
        print("\nAll checks passed: the parameters look physically plausible.")

    # Visual check: the first photo corrected. Straight lines of the board
    # and of the scene must look straight, and the image must not be warped.
    undistorted = cv2.undistort(imgs[0], intrinsics, dist_coeffs)
    write_image(os.path.join(results_folder, "undistorted_0.png"), np.hstack([imgs[0], undistorted]))

    # ------------------------------------------------------------------
    # Extra step (not in the practice): save the result for main.py
    # ------------------------------------------------------------------
    # np.savez(path, name=array, ...) stores several arrays in one file;
    # np.load(path) gives them back by name.
    np.savez(args.out, intrinsics=intrinsics, dist_coeffs=dist_coeffs,
             image_size=np.array(image_size), rms=rms)
    # The same values in a readable file, to copy them into the report.
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({"rms": float(rms), "image_size_wh": list(image_size),
                   "warnings": warnings,
                   "valid_images": len(valid_corners), "total_images": len(imgs),
                   "intrinsics": intrinsics.tolist(),
                   "dist_coeffs": dist_coeffs.ravel().tolist()}, f, indent=2)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
