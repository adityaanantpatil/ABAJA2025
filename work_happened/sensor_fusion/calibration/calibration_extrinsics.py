import argparse

import cv2
import cv2.aruco as aruco
import numpy as np
import yaml


def load_intrinsics(yaml_path):
    with open(yaml_path, "r") as file:
        doc = yaml.safe_load(file)

    K = np.array(doc["camera_matrix"]["data"]).reshape(3, 3)
    dist = np.array(doc["distortion_coefficients"]["data"])
    return K, dist


def create_board(rows, cols, square_len, marker_len, dict_name):
    aruco_dict = aruco.getPredefinedDictionary(getattr(aruco, f"DICT_{dict_name}"))

    # FIXED: Use modern GridBoard constructor instead of GridBoard_create
    board = aruco.GridBoard((cols, rows), square_len, marker_len, aruco_dict)

    return board, aruco_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows", type=int, required=True, help="Number of rows (vertical markers)"
    )
    parser.add_argument(
        "--cols", type=int, required=True, help="Number of cols (horizontal markers)"
    )
    parser.add_argument(
        "--square-mm", type=float, required=True, help="Square size in mm"
    )
    parser.add_argument(
        "--marker-mm", type=float, required=True, help="Marker size in mm"
    )
    parser.add_argument(
        "--dict",
        type=str,
        default="4X4_50",
        help="ArUco dictionary name (e.g., 4X4_50)",
    )
    parser.add_argument("--cam", type=int, default=0, help="Camera index")
    parser.add_argument(
        "--intrinsics",
        type=str,
        required=True,
        help="Path to camera intrinsics YAML file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="aruco_extrinsics.yaml",
        help="Output extrinsics YAML path",
    )
    parser.add_argument(
        "--display", action="store_true", help="Show OpenCV window with detection"
    )
    args = parser.parse_args()

    # Load intrinsics
    K, dist = load_intrinsics(args.intrinsics)

    # Create board and dictionary
    board, aruco_dict = create_board(
        args.rows,
        args.cols,
        args.square_mm / 1000.0,
        args.marker_mm / 1000.0,
        args.dict,
    )

    parameters = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(aruco_dict, parameters)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"[error] Could not open camera {args.cam}")
        return

    print("[info] Press 'q' to quit and save.")
    rvecs_list = []
    tvecs_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[warn] Failed to capture frame.")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            ret, rvec, tvec = aruco.estimatePoseBoard(
                corners, ids, board, K, dist, None, None
            )
            if ret:
                rvecs_list.append(rvec)
                tvecs_list.append(tvec)

                aruco.drawDetectedMarkers(frame, corners, ids)
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, 0.1)

        if args.display:
            cv2.imshow("Extrinsic Calibration", frame)
            key = cv2.waitKey(1)
            if key & 0xFF == ord("q"):
                break

    cap.release()
    if args.display:
        cv2.destroyAllWindows()

    if len(rvecs_list) == 0:
        print("[error] No valid frames captured for calibration.")
        return

    avg_rvec = np.mean(np.array(rvecs_list), axis=0)
    avg_tvec = np.mean(np.array(tvecs_list), axis=0)

    # Save to YAML
    extrinsics = {
        "rotation_vector": avg_rvec.tolist(),
        "translation_vector": avg_tvec.tolist(),
    }

    with open(args.out, "w") as f:
        yaml.dump(extrinsics, f)

    print(f"[done] Saved extrinsics to {args.out}")


if __name__ == "__main__":
    main()
