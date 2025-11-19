# aeb_vision_only.py
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import serial
import torch
import yaml  # --- ADDED ---
from ultralytics import YOLO

from can_communication import enqueue_cmd

# Set environment variables
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"


@dataclass
class FusedTarget:
    """Simplified target structure for vision-only AEB"""

    object_type: str
    distance: float
    confidence: float
    threat_level: int
    bbox: Optional[Tuple[int, int, int, int]]
    timestamp: float


class VisionAEBSystem:
    def __init__(self, gnss_port="/dev/ttyTHS1", gnss_baud=115200):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # --- MODIFIED: Load calibration and models on init ---
        self._load_calibration("camera_intrinsics.yaml")
        self._load_models()

        # Initialize camera
        self.cap = cv2.VideoCapture(0)  # Make sure camera index is correct
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # GNSS parameters
        self.gnss_port = gnss_port
        self.gnss_baud = gnss_baud

        # Data storage
        self.vision_targets = deque(maxlen=20)

        # AEB parameters from competition rules
        self.AEB_DISTANCE_THRESHOLD = 4.0  # Stop before this distance
        self.TARGET_SPEED = 25.0  # km/h
        self.SPEED_TOLERANCE = 3.0  # km/h
        self.ACCELERATION_DISTANCE_LIMIT = 40.0  # meters for Zone 1

        # Competition state variables
        self.competition_state = "IDLE"
        self.longitudinal_switch_active = False
        self.zone1_distance_traveled = 0.0
        self.last_position_update = None
        self.zone1_start_time = 0

        # Vehicle state
        self.current_speed = 0.0
        self.brake_active = False
        self.brake_timestamp = 0
        self.current_frame = None

        # Actuator command payloads
        self.current_throttle_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
        self.current_brake_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]

        # Object classes relevant for AEB
        self.RELEVANT_CLASSES = {"car", "truck", "bus", "person", "bicycle"}

        # Threading
        self.running = True
        self.vision_thread = None
        self.control_thread = None
        self.gnss_thread = None
        self.sender_thread = None

    # --- ADDED: Load camera intrinsics ---
    def _load_calibration(self, file_path):
        """Loads camera matrix and distortion coefficients."""
        try:
            with open(file_path, "r") as f:
                calib_data = yaml.safe_load(f)
            self.camera_matrix = np.array(calib_data["camera_matrix"]["data"]).reshape(
                3, 3
            )
            self.dist_coeffs = np.array(calib_data["distortion_coefficients"]["data"])
            print("✅ Camera intrinsics loaded successfully.")
        except Exception as e:
            print(
                f"❌ Error loading camera_intrinsics.yaml: {e}. Running without undistortion."
            )
            self.camera_matrix = None
            self.dist_coeffs = None

    def _load_models(self):
        """Load depth and object detection models"""
        print("Loading models...")
        self.midas = torch.hub.load(
            "intel-isl/MiDaS", "MiDaS_small", trust_repo=True
        ).to(self.device)
        self.midas.eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self.transform = transforms.small_transform
        self.detector = YOLO("yolov8s.pt")
        print("✅ MiDaS and YOLOv8 models loaded.")

    # --- REPLACED: Original radar-based control loop with this vision-based one ---
    def _control_loop(self):
        """Main control loop using vision data for AEB decisions."""
        while self.running:
            # Get the most recent targets detected by the vision thread
            recent_targets = list(self.vision_targets)

            # AEB evaluation is now the primary logic
            self._evaluate_aeb(recent_targets)

            # Simple state-based throttle control for Zone 1
            if self.competition_state == "ZONE1":
                self._handle_zone1_control()

            time.sleep(0.05)  # Control loop at 20 Hz

    def _vision_loop(self):
        """Vision processing thread to detect objects and calculate distance."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            # Undistort frame if calibration is available
            if self.camera_matrix is not None:
                undistorted_frame = cv2.undistort(
                    frame, self.camera_matrix, self.dist_coeffs
                )
            else:
                undistorted_frame = frame.copy()

            self.current_frame = undistorted_frame.copy()

            # --- MiDaS Depth Estimation ---
            img_rgb = cv2.cvtColor(undistorted_frame, cv2.COLOR_BGR2RGB)
            image_batch = self.transform(img_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(image_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            depth_map = prediction.cpu().numpy()

            # --- YOLO Detection and Distance Calculation ---
            results = self.detector(undistorted_frame, verbose=False)
            new_targets = []
            current_time = time.time()

            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    confidence = float(box.conf[0])

                    if class_name in self.RELEVANT_CLASSES and confidence > 0.5:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        roi_depth = depth_map[y1:y2, x1:x2]
                        if roi_depth.size > 0:
                            median_depth = np.median(roi_depth)
                            distance = self._depth_to_distance(median_depth)

                            threat_level = self._calculate_threat_level_from_distance(
                                distance
                            )

                            new_targets.append(
                                FusedTarget(
                                    object_type=class_name,
                                    distance=distance,
                                    confidence=confidence,
                                    threat_level=threat_level,
                                    bbox=(x1, y1, x2, y2),
                                    timestamp=current_time,
                                )
                            )
            # Update the shared list of targets
            self.vision_targets.clear()
            self.vision_targets.extend(new_targets)

    # --- MODIFIED: The CALIBRATED distance function ---
    def _depth_to_distance(self, depth_value):
        """
        Converts a raw depth value from MiDaS to a distance in meters.
        !!! IMPORTANT: YOU MUST RE-CALIBRATE THIS CONSTANT !!!
        """
        if depth_value == 0:
            return float("inf")

        # This constant was derived from your sample data (raw depth ~447 at 1.0m)
        # You need to collect more data points for better accuracy.
        calibration_constant = 447.0
        distance = calibration_constant / depth_value
        return distance

    # --- ADDED: Simplified threat assessment based only on distance ---
    def _calculate_threat_level_from_distance(self, distance):
        if distance < self.AEB_DISTANCE_THRESHOLD:
            return 3  # Highest threat
        elif distance < self.AEB_DISTANCE_THRESHOLD + 5:  # 13m
            return 2  # Medium threat
        elif distance < self.AEB_DISTANCE_THRESHOLD + 12:  # 20m
            return 1  # Low threat
        return 0  # No threat

    def _evaluate_aeb(self, targets):
        """AEB evaluation using vision targets."""
        current_time = time.time()

        # Find the closest, highest-threat target
        critical_targets = [t for t in targets if t.threat_level > 1]

        if critical_targets:
            # Sort by distance (closest first)
            critical_targets.sort(key=lambda x: x.distance)
            highest_threat = critical_targets[0]

            # Braking condition based on competition rulebook
            should_brake = highest_threat.distance <= self.AEB_DISTANCE_THRESHOLD

            if should_brake and not self.brake_active:
                print(
                    f"\n🛑 BRAKING FOR {highest_threat.object_type.upper()} at {highest_threat.distance:.1f}m"
                )
                self._activate_aeb()

        # Logic to deactivate brakes if path becomes clear (optional, be careful)
        elif not critical_targets and self.brake_active:
            if current_time - self.brake_timestamp > 1.0:  # Hold brake for 1s
                self._deactivate_aeb()

    def _activate_aeb(self):
        self.brake_active = True
        self.brake_timestamp = time.time()
        print("🚨 AEB ACTIVATED! 🚨")
        # Send a full brake command
        self._send_brake_command(True)
        # Cut throttle to zero
        self._send_throttle_command(0)

    def _deactivate_aeb(self):
        self.brake_active = False
        print("✅ AEB deactivated.")
        self._send_brake_command(False)

    def _send_brake_command(self, activate):
        if activate:
            # Full brake command (example value)
            brake_data = [0x00, 0x00, 0x64, 0x00, 0x33, 0x00, 0x00, 0x00]
        else:
            # Release brake command
            brake_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
        self.current_brake_data = brake_data

    def _send_throttle_command(self, throttle_percent):
        throttle_raw = int(max(0, min(100, throttle_percent)) / 100.0 * 255)
        self.current_throttle_data = [
            throttle_raw,
            0x00,
            0x00,
            0x00,
            0x33,
            0x00,
            0x00,
            0x00,
        ]

    def set_longitudinal_switch(self, active):
        if active and not self.longitudinal_switch_active:
            print("Longitudinal switch ON -> Starting competition sequence")
            self.longitudinal_switch_active = True
            self.competition_state = "ZONE1"
            self.zone1_start_time = time.time()
        elif not active and self.longitudinal_switch_active:
            self.longitudinal_switch_active = False
            self.competition_state = "IDLE"

    def _handle_zone1_control(self):
        """Placeholder for Zone 1 acceleration logic."""
        # This logic should accelerate the car to TARGET_SPEED.
        # For now, it's a simple placeholder. A PID controller would be better.
        if self.current_speed < self.TARGET_SPEED:
            self._send_throttle_command(40)  # Send 40% throttle
        else:
            self._send_throttle_command(20)  # Maintain speed

    # --- GNSS and Actuator sender threads are kept as they are essential ---
    def _actuator_sender(self):
        while self.running:
            enqueue_cmd(self.current_throttle_data)
            enqueue_cmd(self.current_brake_data)
            time.sleep(0.05)  # 20 Hz

    def _parse_rmc(self, sentence: str):
        parts = sentence.split(",")
        if len(parts) > 7 and parts[7]:
            return float(parts[7]) * 1.852  # Knots to km/h
        return None

    def update_speed(self, speed_kmh):
        self.current_speed = speed_kmh
        if self.last_position_update and self.competition_state == "ZONE1":
            dt = time.time() - self.last_position_update
            self.zone1_distance_traveled += (speed_kmh / 3.6) * dt
        self.last_position_update = time.time()

    def _gnss_loop(self):
        try:
            with serial.Serial(self.gnss_port, self.gnss_baud, timeout=1) as ser:
                print(f"Listening for GNSS on {self.gnss_port}...")
                while self.running:
                    line = ser.readline().decode(errors="ignore").strip()
                    if line.startswith(("$GNRMC", "$GPRMC")):
                        speed = self._parse_rmc(line)
                        if speed is not None:
                            self.update_speed(speed)
        except serial.SerialException as e:
            print(f"FATAL: Failed to open GNSS port {self.gnss_port}: {e}")

    def start(self):
        """Start the vision-based AEB system."""
        print("Starting Vision-Only AEB System...")
        self.running = True

        self.vision_thread = threading.Thread(target=self._vision_loop)
        self.control_thread = threading.Thread(target=self._control_loop)
        self.gnss_thread = threading.Thread(target=self._gnss_loop)
        self.sender_thread = threading.Thread(target=self._actuator_sender, daemon=True)

        self.vision_thread.start()
        self.control_thread.start()
        self.gnss_thread.start()
        self.sender_thread.start()

        print("All systems active. Press 'q' in the OpenCV window to quit.")

        while self.running:
            if self.current_frame is not None:
                vis_frame = self.current_frame.copy()
                # Draw detections on the frame for visualization
                for target in list(self.vision_targets):
                    x1, y1, x2, y2 = target.bbox
                    label = f"{target.object_type}: {target.distance:.2f}m"
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        vis_frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                # Display status on frame
                status_text = f"State: {self.competition_state} | Speed: {self.current_speed:.1f}km/h | Brake: {'ON' if self.brake_active else 'OFF'}"
                cv2.putText(
                    vis_frame,
                    status_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

                cv2.imshow("Vision AEB System", vis_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.running = False
                break
            elif key == ord("s"):  # 's' for Start
                print("--- [S] key pressed: Activating longitudinal switch ---")
                self.set_longitudinal_switch(True)
            elif key == ord("x"):  # 'x' for Stop/Reset
                print("--- [X] key pressed: Deactivating longitudinal switch ---")
                self.set_longitudinal_switch(False)

        self.stop()

    def stop(self):
        """Cleanup and stop all threads."""
        print("\nShutting down...")
        self.running = False  # Signal threads to exit

        # Wait for threads to finish
        if self.vision_thread:
            self.vision_thread.join()
        if self.control_thread:
            self.control_thread.join()
        if self.gnss_thread:
            self.gnss_thread.join()
        if self.sender_thread:
            self.sender_thread.join()

        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("System shutdown complete.")


if __name__ == "__main__":
    # Ensure you have a 'can_communication.py' file with an 'enqueue_cmd' function
    # and a 'camera_intrinsics.yaml' file in the same directory.
    aeb_system = VisionAEBSystem(gnss_port="/dev/ttyTHS1")
    aeb_system.start()
