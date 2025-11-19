#!/usr/bin/env python3

"""

calibration_intrinsics.py

------------------------

Auto‑captures ArUco GridBoard frames, then solves for camera intrinsics

(K matrix + distortion coefficients) entirely automatically.



Example:

  python3 calibration_intrinsics.py \

      --rows 10 --cols 8 --square-mm 30 --marker-mm 21 \

      --cam 2 --min-frames 25 --out aruco_intrinsics.yaml



Requires OpenCV‑contrib ≥ 4.6.0.

"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

# ───────────── user‑tuneables ───────────────────────────────────────────────

MIN_MARKERS = 8  # accept frame if ≥ this many markers

CAPTURE_COOLDOWN = 0.6  # seconds between auto‑captures

OUT_YAML = "aruco_intrinsics.yaml"

# ─────────────────────────────────────────────────────────────────────────────


def aruco_dict():
    """Return the dictionary used by both board & detector"""

    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def detector_params():
    return cv2.aruco.DetectorParameters()


def draw_txt(img, txt, y, color=(0, 255, 0)):
    """Utility: put text onto an image with a uniform style"""

    cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def save_yaml(path, K, dist, img_size):
    """Write intrinsics to a vision‑lib‑friendly YAML file"""

    data = {
        "camera_matrix": {"rows": 3, "cols": 3, "data": K.flatten().tolist()},
        "dist_coeffs": {
            "rows": 1,
            "cols": len(dist[0]),
            "data": dist.flatten().tolist(),
        },
        "image_width": int(img_size[0]),
        "image_height": int(img_size[1]),
    }

    with open(path, "w") as f:
        yaml.safe_dump(data, f)

    print(f"[ok] wrote {path}")


def make_grid_board(cols: int, rows: int, marker_mm: float, square_mm: float):
    """Construct an OpenCV GridBoard with correct physical units"""

    marker_length = marker_mm / 1000.0  # convert mm→m for consistency

    marker_separation = (square_mm - marker_mm) / 1000.0

    if marker_separation <= 0:
        raise ValueError("square-mm must exceed marker-mm")

    total_markers = cols * rows

    marker_ids = np.arange(total_markers, dtype=np.int32)

    return cv2.aruco.GridBoard(
        (cols, rows), marker_length, marker_separation, aruco_dict(), marker_ids
    )


# ─────────────────────────── auto‑capture loop ──────────────────────────────


def auto_collect(cap, rows, cols, sq_mm, mk_mm, target_frames):
    board = make_grid_board(cols, rows, mk_mm, sq_mm)

    detector = cv2.aruco.ArucoDetector(aruco_dict(), detector_params())

    # flat lists expected by OpenCV's calibrateCameraAruco()

    all_corners = []  # list[ np.ndarray(Ni,1,2) ] – one per *marker*

    all_ids = []  # list[ int ] – id per marker

    marker_counter = []  # list[ int ] – markers captured in each frame

    image_size = None

    last_cap = 0.0

    while True:
        ok, frame = cap.read()

        if not ok:
            print("[err] camera read failed")

            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = detector.detectMarkers(gray)

        num_ids = 0 if ids is None else len(ids)

        if num_ids:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        draw_txt(frame, f"IDs: {num_ids}", 25, (0, 255, 255))

        draw_txt(frame, f"Captures: {len(marker_counter)}/{target_frames}", 50)

        draw_txt(frame, "ESC to abort", 75, (0, 200, 200))

        now = time.time()

        valid = num_ids >= MIN_MARKERS

        if (
            valid
            and now - last_cap > CAPTURE_COOLDOWN
            and len(marker_counter) < target_frames
        ):
            # ─── flatten the per‑frame results ─────────────────────────────

            all_corners.extend(corners)  # one entry per marker

            all_ids.extend(ids.flatten().tolist())  # id per marker

            marker_counter.append(len(ids))  # markers this frame

            image_size = gray.shape[::-1]  # (w, h)

            last_cap = now

            print(f"[auto] captured frame #{len(marker_counter):02d}")

        cv2.imshow("ArUco AutoCalib", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC key
            sys.exit("[abort] user cancelled")

        if len(marker_counter) >= target_frames:
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(marker_counter) < target_frames:
        raise RuntimeError("Not enough valid frames captured")

    print("[solve] running calibrateCameraAruco …")

    # ─── provide sensible initial guesses ──────────────────────────────────

    fx = fy = max(image_size) * 1.2

    cx, cy = image_size[0] / 2, image_size[1] / 2

    K_init = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    dist_init = np.zeros((4, 1), dtype=np.float64)

    # ─── build numpy inputs exactly as the C++ API expects ─────────────────

    ids_np = np.asarray(all_ids, dtype=np.int32).reshape(-1, 1)

    marker_counter = np.asarray(marker_counter, dtype=np.int32)

    rms, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraAruco(
        all_corners, ids_np, marker_counter, board, image_size, K_init, dist_init
    )

    print(f"[result] RMS reprojection error: {rms:.4f}")

    return K, dist, image_size


# ──────────────────────────── command‑line entry ────────────────────────────


def main():
    ap = argparse.ArgumentParser(description="Auto‑capture ArUco intrinsics")

    ap.add_argument(
        "--rows", type=int, required=True, help="markers vertically on the board"
    )

    ap.add_argument(
        "--cols", type=int, required=True, help="markers horizontally on the board"
    )

    ap.add_argument(
        "--square-mm",
        type=float,
        required=True,
        help="full square size (white+black) in mm",
    )

    ap.add_argument(
        "--marker-mm", type=float, required=True, help="black marker size in mm"
    )

    ap.add_argument("--cam", type=int, default=0, help="camera index (OpenCV) or ID")

    ap.add_argument(
        "--min-frames", type=int, default=25, help="frames to capture before solving"
    )

    ap.add_argument("--out", default=OUT_YAML, help="output YAML path")

    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW if os.name == "nt" else 0)

    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.cam}")

    K, dist, img_sz = auto_collect(
        cap, args.rows, args.cols, args.square_mm, args.marker_mm, args.min_frames
    )

    save_yaml(args.out, K, dist, img_sz)

    np.set_printoptions(precision=4, suppress=True)

    print(
        "\n=== Camera Matrix K ===\n", K, "\n=== Distortion Coeffs ===\n", dist.ravel()
    )


if __name__ == "__main__":
    main()
