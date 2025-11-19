import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import serial  # <-- Added import for GNSS
import torch
from can_communication import enqueue_cmd
from canlib import Frame, canlib
from canlib.canlib import ChannelData

# Set environment variables
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"


@dataclass
class DetectedObject:
    """Object detection result"""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[float, float]
    depth: float
    distance: float
    timestamp: float
    is_relevant: bool  # Relevant for AEB (cars, pedestrians, etc.)


@dataclass
class RadarTarget:
    """Radar detected object"""

    x_distance: float
    y_distance: float
    vx: float
    vy: float
    static_object_id: int  # Changed from tracking_id to static_object_id
    timestamp: float
    ttc: float = float("inf")


@dataclass
class FusedTarget:
    """Enhanced fused target with object classification"""

    object_type: str
    distance: float
    lateral_offset: float
    velocity: float
    confidence: float
    threat_level: int
    ttc: float
    bbox: Optional[Tuple[int, int, int, int]]
    timestamp: float


class EnhancedSensorFusionAEB:
    def __init__(
        self,
        radar_channel=1,
        use_yolo=True,
        gnss_port="/dev/ttyTHS1",
        gnss_baud=115200,
    ):
        # Initialize device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load models
        self._load_models(use_yolo)

        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # Initialize radar
        self.radar_channel = self._setup_radar_channel(radar_channel)

        # <-- GNSS parameters
        self.gnss_port = gnss_port
        self.gnss_baud = gnss_baud

        # Data storage
        self.radar_targets = deque(maxlen=50)
        self.detected_objects = deque(maxlen=20)
        self.fused_targets = deque(maxlen=20)

        # AEB parameters
        self.AEB_DISTANCE_THRESHOLD = 10.0
        self.AEB_TTC_THRESHOLD = 2.0
        self.VEHICLE_WIDTH = 1.8
        # km/h - Reduced from whatever it was before (likely 50+ km/h)
        self.TARGET_SPEED = 10.0
        self.SPEED_TOLERANCE = 2.0  # km/h - Acceptable speed range around target
        self.ACCELERATION_DISTANCE_LIMIT = 5.0  # meters - Distance limit for Zone 1

        # PID controller parameters for speed control
        self.kp_speed = 0.2  # Proportional gain
        self.ki_speed = 0.05  # Integral gain
        self.kd_speed = 0.02  # Derivative gain

        # Competition state variables
        self.competition_state = "IDLE"
        self.longitudinal_switch_active = False
        self.zone1_active = False
        self.zone1_start_time = 0
        self.zone1_distance_traveled = 0.0
        self.last_position_update = None

        # PID controller state
        self.speed_error_integral = 0.0
        self.speed_error_previous = 0.0

        # Vehicle speed from GNSS
        self.current_speed = 0.0
        # Actuator command payloads (updated by helper methods)
        self.current_throttle_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
        self.current_brake_data = [0x20, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
        self.sender_thread = None  # continuous CAN sender thread

        # Object classes relevant for AEB (COCO format)
        self.RELEVANT_CLASSES = {
            "car",
            "truck",
            "bus",
            "motorcycle",
            "bicycle",
            "person",
            "traffic light",
            "stop sign",  # For competition
        }

        # Threading
        self.running = True
        self.radar_thread = None
        self.vision_thread = None
        self.fusion_thread = None
        self.gnss_thread = None  # <-- Added thread for GNSS

        # Braking state
        self.brake_active = False
        self.brake_timestamp = 0

        # Current frame for visualization
        self.current_frame = None
        self.current_depth = None

    def _load_models(self, use_yolo):
        """Load depth and object detection models"""
        print("Loading models...")

        # Load MiDaS
        self.midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        self.midas.to(self.device)
        self.midas.eval()

        self.transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )
        self.transform = self.transforms.small_transform

        # Load object detection model
        if use_yolo:
            try:
                # Using YOLOv8 instead of v5
                from ultralytics import YOLO

                # or yolov8n.pt for smaller model
                self.detector = YOLO("yolov8s.pt")
                print("YOLOv8s loaded successfully")
                self.use_detector = True
            except Exception as e:
                print(f"Failed to load YOLOv8: {e}")
                print("Falling back to basic depth detection")
                self.use_detector = False

    def _setup_radar_channel(self, channel):
        """Setup CAN channel for radar"""
        try:
            ch = canlib.openChannel(channel, canlib.canOPEN_ACCEPT_VIRTUAL)
            print(f"Using radar channel: {ChannelData(channel).channel_name}")
            ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
            ch.setBusParams(canlib.canBITRATE_500K)
            ch.busOn()
            return ch
        except Exception as e:
            print(f"Radar initialization failed: {e}")
            return None

    def _actuator_sender(self):
        """Background thread that continuously sends throttle and brake frames"""
        while self.running:
            enqueue_cmd(self.current_throttle_data)
            enqueue_cmd(self.current_brake_data)
            time.sleep(0.05)  # 20 Hz

    def _parse_radar_data(self, data, can_id):
        """Parse CAN radar data for static objects (0x590-0x5AF)"""
        if len(data) != 8:
            return None

        raw_data = struct.unpack("<Q", data)[0]
        x_distance_raw = raw_data & 0x1FFF
        y_distance_raw = (raw_data >> 13) & 0xFFF
        vx_raw = (raw_data >> 25) & 0x7FF
        vy_raw = (raw_data >> 36) & 0x7FF

        # Calculate static object ID from CAN ID
        static_object_id = can_id - 0x590

        x_distance = x_distance_raw * 0.032 + (-60.8)
        y_distance = y_distance_raw * 0.064 + (-131.072)
        vx = vx_raw * 0.1 + (-102.4)
        vy = vy_raw * 0.1 + (-102.4)

        # Calculate TTC using vehicle speed from GNSS
        ttc = float("inf")
        if self.current_speed > 0.1:  # Vehicle is moving
            # Convert current_speed from km/h to m/s
            ego_velocity_ms = self.current_speed / 3.6
            # Relative velocity (if target moving towards us, vx is negative)
            relative_velocity = (
                ego_velocity_ms + abs(vx) if vx < 0 else ego_velocity_ms - vx
            )
            if relative_velocity > 0.1:  # Objects are approaching each other
                ttc = abs(x_distance / relative_velocity)

        return RadarTarget(
            x_distance=x_distance,
            y_distance=y_distance,
            vx=vx,
            vy=vy,
            static_object_id=static_object_id,  # Changed from tracking_id
            timestamp=time.time(),
            ttc=ttc,
        )

    def _send_vehicle_speed_to_radar(self, speed_kmh):
        """Send vehicle speed to radar via CAN ID 0x3F5"""
        # For Starkenn: 15 bits, factor 0.01, offset 0 (0-327.67 km/h)
        speed_raw = int(speed_kmh / 0.01)
        speed_raw = max(0, min(speed_raw, 0x7FFF))  # 0x7FFF = 32767 (15 bits)

        # Place speed_raw in 2 bytes (little endian). Remaining 6 bytes zero.
        speed_data = struct.pack("<H6B", speed_raw, 0, 0, 0, 0, 0, 0)

        # Send to radar on CAN ID 0x3F5
        if self.radar_channel:
            try:
                frame = Frame(id_=0x3F5, data=speed_data, flags=0)
                self.radar_channel.write(frame)
            except Exception as e:
                print(f"Failed to send speed to radar: {e}")

    def update_speed(self, speed_kmh):
        """Update current vehicle speed from GNSS and handle odometry"""
        current_time = time.time()

        # Update speed
        self.current_speed = speed_kmh
        self._send_vehicle_speed_to_radar(speed_kmh)

        # Calculate distance traveled for Zone 1 tracking
        if self.last_position_update and self.zone1_active:
            dt = current_time - self.last_position_update
            # Convert speed to m/s and calculate distance
            speed_ms = speed_kmh / 3.6
            distance_increment = speed_ms * dt
            self.zone1_distance_traveled += distance_increment

        self.last_position_update = current_time

    def set_longitudinal_switch(self, active):
        """Set longitudinal switch state (called externally)"""
        if active and not self.longitudinal_switch_active:
            print("Longitudinal switch activated - starting competition sequence")
            self.longitudinal_switch_active = True
            self._start_zone1()
        elif not active and self.longitudinal_switch_active:
            print("Longitudinal switch deactivated")
            self.longitudinal_switch_active = False
            self._stop_all_control()

    def _start_zone1(self):
        """Initialize Zone 1 acceleration phase"""
        self.competition_state = "ZONE1"
        self.zone1_active = True
        self.zone1_start_time = time.time()
        self.zone1_distance_traveled = 0.0
        self.speed_error_integral = 0.0  # Reset PID
        self.speed_error_previous = 0.0
        print(
            f"Zone 1 started - accelerating to {self.TARGET_SPEED} ± {self.SPEED_TOLERANCE} km/h"
        )

    def _calculate_throttle_command(self, target_speed_kmh):
        """
        This method is kept for backward compatibility but no longer uses PID.
        It now returns a fixed value based on speed difference.
        """
        speed_diff = target_speed_kmh - self.current_speed

        # Simple proportional throttle mapping
        if speed_diff > 5.0:
            return 50.0
        elif speed_diff > 2.0:
            return 30.0
        elif speed_diff > 0:
            return 20.0
        else:
            return 10.0  # Maintain speed with minimal throttle

    def _send_throttle_command(self, throttle_percent):
        """Send throttle command via CAN"""
        # Convert throttle percentage to appropriate CAN format
        throttle_raw = int((throttle_percent / 100.0) * 255)  # 8-bit resolution
        throttle_data = [throttle_raw, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
        self.current_throttle_data = throttle_data  # update shared payload

        enqueue_cmd(throttle_data)

    def _stop_all_control(self):
        """Emergency stop all control systems"""
        self.competition_state = "IDLE"
        self.zone1_active = False
        self.brake_active = False

        # Send zero throttle
        self._send_throttle_command(0)
        # Ensure brake is off
        self._send_brake_command(False)

    def _detect_objects_yolo(self, frame, depth_map):
        """Detect objects using YOLOv8 + depth"""
        detected_objects = []

        # Run YOLOv8 detection - API is different from v5
        results = self.detector(frame)

        for result in results:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                class_id = int(box.cls[0].item())
                class_name = result.names[class_id]
                confidence = box.conf[0].item()

                # Only process relevant objects with sufficient confidence
                if class_name in self.RELEVANT_CLASSES and confidence > 0.5:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Calculate object center and depth
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Get depth from depth map
                    roi_depth = depth_map[y1:y2, x1:x2]
                    if roi_depth.size > 0:
                        # Use median depth to avoid outliers
                        avg_depth = np.median(roi_depth)
                        distance = self._depth_to_distance(avg_depth)

                        # Filter out very far objects (likely noise)
                        if distance < 50.0:
                            detected_obj = DetectedObject(
                                class_name=class_name,
                                confidence=confidence,
                                bbox=(x1, y1, x2 - x1, y2 - y1),
                                center=(center_x, center_y),
                                depth=avg_depth,
                                distance=distance,
                                timestamp=time.time(),
                                is_relevant=True,
                            )
                            detected_objects.append(detected_obj)

        return detected_objects

    def _detect_objects_basic(self, frame, depth_map):
        """Basic obstacle detection using depth only (fallback)"""
        detected_objects = []
        h, w = depth_map.shape

        # Focus on forward driving area
        roi_y_start = int(h * 0.4)
        roi_y_end = h
        roi_x_start = int(w * 0.25)
        roi_x_end = int(w * 0.75)

        roi_depth = depth_map[roi_y_start:roi_y_end, roi_x_start:roi_x_end]

        # Find close objects
        depth_threshold = np.percentile(roi_depth, 85)
        mask = (roi_depth > depth_threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Minimum size threshold
                x, y, w_box, h_box = cv2.boundingRect(contour)
                x += roi_x_start
                y += roi_y_start

                center_x = x + w_box // 2
                center_y = y + h_box // 2

                obj_depth = depth_map[y : y + h_box, x : x + w_box]
                avg_depth = np.median(obj_depth)
                distance = self._depth_to_distance(avg_depth)

                if distance < 30.0:  # Reasonable range
                    detected_obj = DetectedObject(
                        class_name="obstacle",
                        confidence=min(area / 2000.0, 0.8),
                        bbox=(x, y, w_box, h_box),
                        center=(center_x, center_y),
                        depth=avg_depth,
                        distance=distance,
                        timestamp=time.time(),
                        is_relevant=True,
                    )
                    detected_objects.append(detected_obj)

        return detected_objects

    def _depth_to_distance(self, depth_value):
        """Convert MiDaS depth to real-world distance"""
        # Improved calibration function
        normalized_depth = depth_value / 255.0
        # Better approximation based on MiDaS characteristics
        distance = 30.0 / (normalized_depth * 2.0 + 0.1)
        return max(0.5, min(distance, 100.0))

    def _radar_loop(self):
        """Radar acquisition thread - modified for static objects"""
        if not self.radar_channel:
            return

        while self.running:
            try:
                frame = self.radar_channel.read(timeout=50)
                # Changed from 0x710-0x71F to 0x590-0x5AF for static objects
                if 0x590 <= frame.id <= 0x5AF:
                    target = self._parse_radar_data(frame.data, frame.id)
                    if target and target.x_distance > 0:
                        self.radar_targets.append(target)
            except canlib.canNoMsg:
                continue
            except Exception as e:
                print(f"Radar error: {e}")
                time.sleep(0.1)

    def _vision_loop(self):
        """Enhanced vision processing thread"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            self.current_frame = frame.copy()

            # Generate depth map
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_batch = self.transform(image_rgb).to(self.device)

            with torch.no_grad():
                prediction = self.midas(image_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=image_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

                depth_map = prediction.cpu().numpy()
                self.current_depth = depth_map

            # Object detection
            if self.use_detector:
                detected_objects = self._detect_objects_yolo(frame, depth_map)
            else:
                detected_objects = self._detect_objects_basic(frame, depth_map)

            self.detected_objects.extend(detected_objects)

            time.sleep(0.033)  # ~30 FPS

    # <-- START: New GNSS methods
    def _parse_rmc(self, sentence: str):
        """Extracts speed over ground from RMC sentence"""
        parts = sentence.split(",")
        if len(parts) < 8:
            return None

        # parts[7] contains speed over ground in knots
        speed_knots = parts[7]
        try:
            speed_knots_val = float(speed_knots) if speed_knots else 0.0
            # Convert knots to km/h (1 knot = 1.852 km/h)
            speed_kmh = speed_knots_val * 1.852
            return speed_kmh
        except ValueError:
            return 0.0

    def _gnss_loop(self):
        """GNSS acquisition thread"""
        try:
            with serial.Serial(self.gnss_port, self.gnss_baud, timeout=1) as ser:
                print(f"Listening for GNSS on {self.gnss_port}...")
                while self.running:
                    try:
                        line = ser.readline().decode(errors="ignore").strip()
                        if line.startswith("$GNRMC"):
                            speed_kmh = self._parse_rmc(line)
                            if speed_kmh is not None:
                                self.update_speed(speed_kmh)
                    except serial.SerialException as e:
                        print(f"GNSS serial error: {e}")
                        time.sleep(5)  # Wait before retrying
                    except Exception as e:
                        # Catch other potential errors in the loop
                        print(f"Error in GNSS loop: {e}")
        except serial.SerialException as e:
            print(f"FATAL: Failed to open GNSS port {self.gnss_port}: {e}")
            print("GNSS thread will not run. Speed will remain 0.")

    # <-- END: New GNSS methods

    def _associate_targets(self):
        """Advanced sensor fusion with object classification"""
        current_time = time.time()
        fused_targets = []

        # Get recent data
        recent_radar = [
            t for t in self.radar_targets if current_time - t.timestamp < 0.2
        ]
        recent_objects = [
            o for o in self.detected_objects if current_time - o.timestamp < 0.5
        ]

        # Associate radar targets with detected objects
        for radar_target in recent_radar:
            if (
                radar_target.x_distance > 0
                and abs(radar_target.y_distance) < self.VEHICLE_WIDTH
            ):
                # Find best matching object
                best_match = None
                best_score = float("inf")

                for obj in recent_objects:
                    # Distance-based association
                    distance_diff = abs(radar_target.x_distance - obj.distance)

                    # Lateral position check (if radar provides lateral info)
                    lateral_penalty = 0
                    if abs(radar_target.y_distance) > 0.5:  # Significant lateral offset
                        lateral_penalty = 2.0

                    total_score = distance_diff + lateral_penalty

                    if total_score < best_score and distance_diff < 3.0:
                        best_score = total_score
                        best_match = obj

                # Create fused target
                if best_match:
                    # High-confidence fusion
                    confidence = min(0.9, 0.6 + 0.3 * best_match.confidence)
                    distance = radar_target.x_distance * 0.7 + best_match.distance * 0.3
                    object_type = best_match.class_name
                    bbox = best_match.bbox

                    # Enhanced threat assessment based on object type
                    threat_multiplier = self._get_threat_multiplier(object_type)
                else:
                    # Radar-only detection
                    confidence = 0.6
                    distance = radar_target.x_distance
                    object_type = "static_radar_target"  # Updated naming
                    bbox = None
                    threat_multiplier = 1.0

                # Calculate threat level with object type consideration
                base_threat = self._calculate_threat_level(
                    distance, radar_target.vx, radar_target.ttc
                )
                threat_level = min(3, int(base_threat * threat_multiplier))

                fused_target = FusedTarget(
                    object_type=object_type,
                    distance=distance,
                    lateral_offset=radar_target.y_distance,
                    velocity=radar_target.vx,
                    confidence=confidence,
                    threat_level=threat_level,
                    ttc=radar_target.ttc,
                    bbox=bbox,
                    timestamp=current_time,
                )

                fused_targets.append(fused_target)

        # Add vision-only detections for close, high-priority objects
        for obj in recent_objects:
            # Check if already fused
            already_fused = any(
                abs(f.distance - obj.distance) < 2.0 for f in fused_targets
            )

            # Special handling for pedestrians - higher confidence and priority
            confidence_multiplier = 0.8 if obj.class_name == "person" else 0.5

            if (
                not already_fused
                and obj.distance < 20.0  # Extended range from 15.0
                and obj.class_name in ["person", "car", "truck", "bus"]
            ):  # High priority objects
                threat_multiplier = self._get_threat_multiplier(obj.class_name)

                # Higher base threat for pedestrians at close range
                if obj.class_name == "person" and obj.distance < 10.0:
                    base_threat = max(
                        2, self._calculate_threat_level(obj.distance, 0, float("inf"))
                    )
                else:
                    base_threat = self._calculate_threat_level(
                        obj.distance, 0, float("inf")
                    )

                threat_level = min(3, int(base_threat * threat_multiplier))

                fused_target = FusedTarget(
                    object_type=obj.class_name,
                    distance=obj.distance,
                    lateral_offset=0,
                    velocity=0,
                    confidence=obj.confidence * confidence_multiplier,
                    threat_level=threat_level,
                    ttc=float("inf"),
                    bbox=obj.bbox,
                    timestamp=current_time,
                )

                fused_targets.append(fused_target)

        # Return the list of fused targets
        return fused_targets

    def _get_threat_multiplier(self, object_type):
        """Get threat multiplier based on object type"""
        multipliers = {
            "person": 2.0,  # Increased from 1.5 - highest priority
            "car": 1.2,
            "truck": 1.3,
            "bus": 1.3,
            "motorcycle": 1.1,
            "bicycle": 1.1,
            "obstacle": 1.0,
            "static_radar_target": 1.0,
        }
        return multipliers.get(object_type, 1.0)

    def _calculate_threat_level(self, distance, velocity, ttc):
        """Enhanced threat level calculation"""
        if distance > 15.0:
            distance_threat = 0
        elif distance > 10.0:
            distance_threat = 1
        elif distance > self.AEB_DISTANCE_THRESHOLD:
            distance_threat = 2
        else:
            distance_threat = 3

        if ttc > 5.0:
            ttc_threat = 0
        elif ttc > 3.0:
            ttc_threat = 1
        elif ttc > self.AEB_TTC_THRESHOLD:
            ttc_threat = 2
        else:
            ttc_threat = 3

        if velocity > -1.0:
            vel_threat = 0
        elif velocity > -5.0:
            vel_threat = 1
        elif velocity > -10.0:
            vel_threat = 2
        else:
            vel_threat = 3

        return max(distance_threat, ttc_threat, vel_threat)

    def _fusion_loop(self):
        """Main fusion and AEB loop with competition state management"""
        while self.running:
            current_time = time.time()

            # Handle competition state machine
            self._update_competition_state()

            # Perform sensor fusion
            fused_targets = self._associate_targets()
            self.fused_targets.extend(fused_targets)

            # Handle Zone 1 speed control or Zone 2/3 AEB
            if self.competition_state == "ZONE1":
                self._handle_zone1_control()
                self._evaluate_aeb(fused_targets)
            elif self.competition_state in ["ZONE2", "ZONE3"]:
                self._evaluate_aeb(fused_targets)

            time.sleep(0.05)  # 20 Hz

    def _update_competition_state(self):
        """Update competition state based on conditions"""
        if not self.longitudinal_switch_active:
            return

        current_time = time.time()

        if self.competition_state == "ZONE1":
            # Check Zone 1 completion conditions
            speed_in_range = (
                self.TARGET_SPEED - self.SPEED_TOLERANCE
                <= self.current_speed
                <= self.TARGET_SPEED + self.SPEED_TOLERANCE
            )
            distance_exceeded = (
                self.zone1_distance_traveled >= self.ACCELERATION_DISTANCE_LIMIT
            )

            if (
                speed_in_range and self.zone1_distance_traveled > 10.0
            ):  # Minimum 10m travel
                print(
                    f"Zone 1 completed - speed achieved: {self.current_speed:.1f} km/h, distance: {self.zone1_distance_traveled:.1f}m"
                )
                self._transition_to_zone2()
            elif distance_exceeded:
                print(
                    f"Zone 1 distance limit exceeded ({self.zone1_distance_traveled:.1f}m) - transitioning to Zone 2"
                )
                self._transition_to_zone2()

        elif self.competition_state == "ZONE2":
            # Check for nearby obstacles to determine Zone 3 transition
            recent_targets = [
                t for t in self.fused_targets if current_time - t.timestamp < 0.5
            ]
            critical_targets = [
                t for t in recent_targets if t.threat_level >= 2 and t.distance <= 15.0
            ]

            if critical_targets:
                print("Obstacle detected - transitioning to Zone 3 (AEB)")
                self.competition_state = "ZONE3"

    def _transition_to_zone2(self):
        """Transition from Zone 1 to Zone 2"""
        self.competition_state = "ZONE2"
        self.zone1_active = False
        print("Entered Zone 2 - monitoring for obstacles")

    def _handle_zone1_control(self):
        """Simplified speed control with stepped acceleration profile without PID"""
        if not self.zone1_active:
            return

        # Calculate time-based throttle percentage using steps
        elapsed_time = time.time() - self.zone1_start_time

        # Stepped throttle increase based on elapsed time
        if elapsed_time < 2.0:
            throttle_percent = 0.0
        else:
            throttle_percent = 50.0
        #elif elapsed_time < 6.0:
        #    throttle_percent = 15.0
        #elif elapsed_time < 8.0:
        #    throttle_percent = 20.0
        #else:
        #    throttle_percent = 25.0

        # Apply throttle command directly
        self._send_throttle_command(throttle_percent)

        # Check if target speed reached
        if self.current_speed >= self.TARGET_SPEED:
            # Cap throttle to maintain speed
            # Slightly lower to avoid overshoot
            self._send_throttle_command(40.0)

    def _evaluate_aeb(self, targets):
        """Enhanced AEB evaluation with object classification"""
        current_time = time.time()

        # Filter for high-threat targets
        critical_targets = [
            t
            for t in targets
            if (t.threat_level >= 2 and t.confidence > 0.4)
            or (
                t.object_type == "person" and t.distance <= 10.0 and t.confidence > 0.5
            )  # Special case for pedestrians
        ]

        if critical_targets:
            # Sort by combined threat score, prioritizing pedestrians
            critical_targets.sort(
                key=lambda x: (
                    -(2 if x.object_type == "person" else 0),
                    x.threat_level,
                    -x.distance,
                    -x.confidence,
                )
            )
            highest_threat = critical_targets[0]

            # Enhanced AEB decision with object type consideration and static object handling
            should_brake = (
                highest_threat.distance <= self.AEB_DISTANCE_THRESHOLD
                and highest_threat.confidence > 0.5
            ) and (
                highest_threat.ttc <= self.AEB_TTC_THRESHOLD
                or highest_threat.distance <= 5.0  # Reduced from 4.0
                or
                # Extended range for people
                (
                    highest_threat.object_type == "person"
                    and highest_threat.distance <= 10.0
                )
                or
                # Special case for very slow speeds
                (self.current_speed <= 2.0 and highest_threat.distance <= 8.0)
            )

            if should_brake and not self.brake_active:
                self._activate_aeb(highest_threat)
            elif not should_brake and self.brake_active:
                # More conservative deactivation for pedestrians
                if current_time - self.brake_timestamp > 2.0 and (
                    highest_threat.object_type != "person"
                    or highest_threat.distance > self.AEB_DISTANCE_THRESHOLD + 4.0
                ):
                    self._deactivate_aeb()
        else:
            if self.brake_active and current_time - self.brake_timestamp > 1.0:
                self._deactivate_aeb()

    def _activate_aeb(self, target):
        """Enhanced AEB activation with object info"""
        self.brake_active = True
        self.brake_timestamp = time.time()

        print("\n🚨 AEB ACTIVATED! 🚨")
        print(f"Object type: {target.object_type}")
        print(f"Distance: {target.distance:.2f}m")
        print(f"Velocity: {target.velocity:.2f}m/s")
        print(f"TTC: {target.ttc:.2f}s")
        print(f"Confidence: {target.confidence:.2f}")
        print(f"Threat level: {target.threat_level}/3")

        self._send_brake_command(True)

    def _deactivate_aeb(self):
        """Deactivate AEB"""
        self.brake_active = False
        print("✅ AEB deactivated - path clear")
        self._send_brake_command(False)

    def _send_brake_command(self, activate):
        """Send brake command via CAN - using enqueue_cmd for consistency"""
        if activate:
            brake_data = [0x00, 0x00, 0x64, 0x00, 0x33, 0x00, 0x00, 0x00]
        else:
            brake_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]

        self.current_brake_data = brake_data  # update shared payload
        # Use the same enqueue_cmd mechanism as throttle
        enqueue_cmd(brake_data)

    def get_visualization_frame(self):
        """Get current frame with detections overlaid"""
        if self.current_frame is None:
            return None

        vis_frame = self.current_frame.copy()
        current_time = time.time()

        # Draw recent fused targets
        recent_targets = [
            t for t in self.fused_targets if current_time - t.timestamp < 1.0
        ]

        for target in recent_targets:
            if target.bbox:
                x, y, w, h = target.bbox

                # Color based on threat level
                colors = [
                    (0, 255, 0),
                    (0, 255, 255),
                    (0, 165, 255),
                    (0, 0, 255),
                ]  # Green to Red
                color = colors[min(target.threat_level, 3)]

                # Draw bounding box
                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2)

                # Draw label
                label = f"{target.object_type} {target.distance:.1f}m"
                if target.velocity != 0:
                    label += f" {target.velocity:.1f}m/s"

                cv2.putText(
                    vis_frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        # Draw AEB status
        status_color = (0, 0, 255) if self.brake_active else (0, 255, 0)
        status_text = "BRAKING" if self.brake_active else "MONITORING"
        cv2.putText(
            vis_frame,
            f"AEB: {status_text}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            status_color,
            2,
        )

        # Draw vehicle speed from GNSS
        cv2.putText(
            vis_frame,
            f"Speed: {self.current_speed:.1f} km/h",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        # Draw competition state info
        state_color = {
            "IDLE": (128, 128, 128),
            "ZONE1": (0, 255, 255),  # Yellow
            "ZONE2": (255, 255, 0),  # Cyan
            "ZONE3": (0, 0, 255),  # Red
        }.get(self.competition_state, (255, 255, 255))

        cv2.putText(
            vis_frame,
            f"State: {self.competition_state}",
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            state_color,
            2,
        )

        # Zone 1 specific info
        if self.competition_state == "ZONE1":
            cv2.putText(
                vis_frame,
                f"Zone 1: {self.zone1_distance_traveled:.1f}/{self.ACCELERATION_DISTANCE_LIMIT:.1f}m",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            speed_error = self.TARGET_SPEED - self.current_speed
            cv2.putText(
                vis_frame,
                f"Speed Error: {speed_error:+.1f} km/h",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        return vis_frame

    def start(self):
        """Start the enhanced system"""
        print("Starting Enhanced Sensor Fusion AEB...")
        print(f"Object Detection: {'YOLOv8' if self.use_detector else 'Basic Depth'}")

        # Start threads
        self.radar_thread = threading.Thread(target=self._radar_loop)
        self.vision_thread = threading.Thread(target=self._vision_loop)
        self.fusion_thread = threading.Thread(target=self._fusion_loop)
        self.gnss_thread = threading.Thread(
            target=self._gnss_loop
        )  # <-- Start GNSS thread

        self.radar_thread.start()
        self.vision_thread.start()
        self.fusion_thread.start()
        self.gnss_thread.start()  # <-- Start GNSS thread

        # Start continuous actuator sender
        self.sender_thread = threading.Thread(target=self._actuator_sender, daemon=True)
        self.sender_thread.start()

        print("All systems active. Press 'q' to quit.")

        try:
            start_time = time.time()  # Track start time for auto-activation

            # Main loop with visualization
            while self.running:
                vis_frame = self.get_visualization_frame()
                if vis_frame is not None:
                    cv2.imshow("Enhanced AEB System", vis_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):  # Press 's' to start competition
                    self.set_longitudinal_switch(True)
                    print("Longitudinal switch activated!")
                elif key == ord("x"):  # Press 'x' to stop
                    self.set_longitudinal_switch(False)

                # Auto-start after 3 seconds
                if (
                    time.time() - start_time > 3.0
                    and not self.longitudinal_switch_active
                ):
                    self.set_longitudinal_switch(True)

                self._print_status()

        except KeyboardInterrupt:
            print("\nShutting down...")

        self.stop()

    def _print_status(self):
        """Print enhanced status"""
        radar_count = len(
            [t for t in self.radar_targets if time.time() - t.timestamp < 1.0]
        )
        object_count = len(
            [o for o in self.detected_objects if time.time() - o.timestamp < 1.0]
        )
        fused_count = len(
            [f for f in self.fused_targets if time.time() - f.timestamp < 1.0]
        )

        print(
            f"\rRadar: {radar_count:2d} | Objects: {object_count:2d} | "
            f"Fused: {fused_count:2d} | Brake: {'🔴' if self.brake_active else '🟢'} | "
            f"Speed: {self.current_speed:5.1f} km/h",
            end="",
            flush=True,
        )

    def stop(self):
        """Cleanup and stop"""
        # Ensure brake is released before stopping
        self._send_brake_command(False)

        self.running = False

        if self.radar_thread:
            self.radar_thread.join()
        if self.vision_thread:
            self.vision_thread.join()
        if self.fusion_thread:
            self.fusion_thread.join()
        if self.gnss_thread:  # <-- Join GNSS thread
            self.gnss_thread.join()
        if self.sender_thread:
            self.sender_thread.join()
        if self.cap:
            self.cap.release()
        if self.radar_channel:
            self.radar_channel.busOff()
            self.radar_channel.close()

        cv2.destroyAllWindows()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("Enhanced AEB system shutdown complete")


# Usage
if __name__ == "__main__":
    # With YOLO object detection (recommended)
    aeb_system = EnhancedSensorFusionAEB(
        radar_channel=1,
        use_yolo=True,
        gnss_port="/dev/ttyTHS1",  # <-- Specify your GNSS port here
        gnss_baud=115200,
    )

    aeb_system.start()
