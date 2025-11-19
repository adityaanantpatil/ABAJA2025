import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from can_communication import enqueue_cmd, send_gnss_speed
from canlib import canlib
from canlib.canlib import ChannelData

# Set environment variables
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"


class ACCState(Enum):
    """ACC System States matching BAJA competition requirements"""

    IDLE = "idle"
    # Wait for target balloon car to start moving
    WAITING_FOR_TARGET = "waiting_for_target"
    FOLLOWING_TARGET = "following_target"  # Maintain 1-second time gap
    # Cruise at 25 km/h when target lost
    TARGET_LOST_CRUISING = "target_lost_cruising"
    # Target exited, waiting for safety driver
    COMPETITION_COMPLETE = "competition_complete"


@dataclass
class DetectedTarget:
    """Detected target vehicle"""

    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    center: Tuple[float, float]
    depth: float
    distance: float
    timestamp: float
    is_target_vehicle: bool


@dataclass
class RadarTarget:
    """Radar detected object"""

    x_distance: float
    y_distance: float
    vx: float
    vy: float
    tracking_id: Optional[int]  # None for static/dynamic objects
    timestamp: float
    ttc: float = float("inf")
    object_type: str = "tracked"  # "tracked", "static", or "dynamic"


@dataclass
class FusedTarget:
    """Fused sensor data for target vehicle"""

    distance: float
    lateral_offset: float
    velocity: float
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    timestamp: float
    tracking_stable: bool
    ttc: float = float("inf")
    tracking_id: Optional[int] = None  # Only from tracked objects
    object_type: str = "unknown"  # Track object source


class CompetitionACC:
    def __init__(self, radar_channel=1, use_yolo=True):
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

        # Data storage
        self.radar_targets = deque(maxlen=50)
        self.detected_objects = deque(maxlen=20)
        self.fused_targets = deque(maxlen=10)
        self.previous_target_id = None
        self.target_transition_count = 0  # Track static/dynamic transitions

        # BAJA Competition ACC parameters
        self.TARGET_TIME_GAP = 1.0  # 1 second time gap as per competition
        self.CRUISE_SPEED = 25.0  # 25 km/h when target lost
        self.INITIAL_DISTANCE = 3.0  # 6m initial distance behind target
        self.MIN_FOLLOW_DISTANCE = 4.0  # Minimum safe following distance
        self.MAX_DETECTION_RANGE = 50.0  # Maximum detection range
        self.TARGET_LOST_TIMEOUT = 3.0  # Time before switching to cruise mode
        self.VEHICLE_WIDTH = 1.8  # Vehicle width for lateral filtering

        self.RADAR_LATENCY = 0.10
        self.CAN_LATENCY = 0.015
        self.FUSION_LATENCY = 0.05
        self.CONTROL_LATENCY = 0.10
        self.TOTAL_SYSTEM_LATENCY = (
            self.RADAR_LATENCY
            + self.CAN_LATENCY
            + self.FUSION_LATENCY
            + self.CONTROL_LATENCY
        )
        # Competition state management
        self.acc_state = ACCState.IDLE
        self.longitudinal_switch_active = False
        self.current_speed = 0.0  # Updated from GNSS
        self.target_detected = False
        self.target_moving = False
        self.following_target = False
        self.current_target = None
        self.target_lost_time = None
        self.previous_target_id = None
        self.target_transition_count = 0

        # PID controller for speed control
        self.pid_kp = 0.4
        self.pid_ki = 0.1
        self.pid_kd = 0.3
        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.last_control_time = time.time()

        # Target vehicle classes (balloon car detection)
        self.TARGET_CLASSES = {
            "car",
            "truck",
            "bus",
            "person",
        }  # Include person for balloon car

        # Threading
        self.running = True
        self.radar_thread = None
        self.vision_thread = None
        self.fusion_thread = None
        self.control_thread = None
        self.speed_transmission_thread = None  # Continuous speed transmission

        # Current frame for visualization
        self.current_frame = None
        self.current_depth = None

        # Competition tracking
        self.competition_start_time = None
        self.time_gap_deviations = []  # Track deviations from 1-second gap
        self.target_movement_detected = False

        self.current_throttle = 0.0  # Current throttle value (0-100)
        self.max_throttle_step = 5.0  # Maximum throttle increase per control cycle
        self.throttle_ramp_rate = 2.0  # Throttle increase rate per second
        self.min_throttle_for_start = 15.0  # Minimum throttle needed to start mot

    def _parse_radar_data(self, data, can_id):
        """Parse CAN radar data for all object types"""
        if len(data) != 8:
            return None

        raw_data = struct.unpack("<Q", data)[0]
        x_distance_raw = raw_data & 0x1FFF
        y_distance_raw = (raw_data >> 13) & 0xFFF
        vx_raw = (raw_data >> 25) & 0x7FF
        vy_raw = (raw_data >> 36) & 0x7FF

        x_distance = x_distance_raw * 0.032 + (-60.8)
        y_distance = y_distance_raw * 0.064 + (-131.072)
        vx = vx_raw * 0.1 + (-102.4)
        vy = vy_raw * 0.1 + (-102.4)

        # Determine object type and tracking ID
        if 0x710 <= can_id <= 0x72F:
            # Tracked objects have tracking ID
            tracking_id = (raw_data >> 47) & 0x1F
            object_type = "tracked"
        elif 0x510 <= can_id <= 0x52F:
            # Dynamic objects - no tracking ID
            tracking_id = None
            object_type = "dynamic"
        elif 0x590 <= can_id <= 0x5AF:
            # Static objects - no tracking ID
            tracking_id = None
            object_type = "static"
        else:
            return None

        # Calculate TTC using vehicle speed from GNSS
        ttc = float("inf")
        if self.current_speed > 0.1:
            ego_velocity_ms = self.current_speed / 3.6
            relative_velocity = (
                ego_velocity_ms + abs(vx) if vx < 0 else ego_velocity_ms - vx
            )
            if relative_velocity > 0.1:
                ttc = abs(x_distance / relative_velocity)

        return RadarTarget(
            x_distance=x_distance,
            y_distance=y_distance,
            vx=vx,
            vy=vy,
            tracking_id=tracking_id,
            timestamp=time.time(),
            ttc=ttc,
            object_type=object_type,
        )

    def _load_models(self, use_yolo):
        """Load depth and object detection models"""
        print("Loading models...")

        # Load MiDaS for depth estimation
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

    def set_longitudinal_switch(self, active):
        """Called when longitudinal switch changes state - Competition sequence"""
        if active and not self.longitudinal_switch_active:
            print("BAJA ACC Competition: Longitudinal switch activated")
            print("Starting competition sequence:")
            print("1. Vehicle positioned 8m behind target balloon car")
            print("2. Waiting for target balloon car to start moving")
            print("3. Will maintain 1-second time gap when following")

            self.longitudinal_switch_active = True
            self.acc_state = ACCState.WAITING_FOR_TARGET
            self.competition_start_time = time.time()
            self.time_gap_deviations = []
            self.target_movement_detected = False
            self._reset_pid_controller()

        elif not active and self.longitudinal_switch_active:
            print("Competition mode deactivated")
            self.longitudinal_switch_active = False
            self.acc_state = ACCState.IDLE
            self._send_speed_command(0, 0)  # Stop vehicle

    def _speed_transmission_loop(self):
        """Continuously send speed to radar at 10Hz"""
        while self.running:
            if self.current_speed > 0:
                send_gnss_speed(self.current_speed, channel_id=1)
            time.sleep(0.1)  # 10Hz

    def _detect_target_vehicles(self, frame, depth_map):
        """Detect target balloon car using YOLO + depth"""
        detected_objects = []

        if not self.use_detector:
            return self._detect_targets_basic(frame, depth_map)

        # Run YOLOv8 detection
        results = self.detector(frame)

        # YOLOv8 returns list of Results objects
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get class name and confidence
                    class_id = int(box.cls[0])
                    class_name = self.detector.names[class_id]
                    confidence = float(box.conf[0])

                    # Focus on target vehicle classes (balloon car)
                    if class_name in self.TARGET_CLASSES and confidence > 0.5:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2

                        # Get depth from depth map
                        roi_depth = depth_map[y1:y2, x1:x2]
                        if roi_depth.size > 0:
                            avg_depth = np.median(roi_depth)
                            distance = self._depth_to_distance(avg_depth)

                            # Filter by distance and position
                            if (
                                distance < self.MAX_DETECTION_RANGE
                                and center_y > frame.shape[0] * 0.3
                            ):  # Lower half of frame
                                detected_obj = DetectedTarget(
                                    class_name=class_name,
                                    confidence=confidence,
                                    bbox=(x1, y1, x2 - x1, y2 - y1),
                                    center=(center_x, center_y),
                                    depth=avg_depth,
                                    distance=distance,
                                    timestamp=time.time(),
                                    is_target_vehicle=True,
                                )
                                detected_objects.append(detected_obj)

        return detected_objects

    def _detect_targets_basic(self, frame, depth_map):
        """Basic target detection using depth only"""
        detected_objects = []
        h, w = depth_map.shape

        # Focus on forward area where target vehicle would be
        roi_y_start = int(h * 0.3)
        roi_y_end = int(h * 0.8)
        roi_x_start = int(w * 0.2)
        roi_x_end = int(w * 0.8)

        roi_depth = depth_map[roi_y_start:roi_y_end, roi_x_start:roi_x_end]

        # Find objects at reasonable distances
        depth_threshold = np.percentile(roi_depth, 80)
        mask = (roi_depth > depth_threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if 800 < area < 10000:  # Reasonable vehicle size
                x, y, w_box, h_box = cv2.boundingRect(contour)
                x += roi_x_start
                y += roi_y_start

                center_x = x + w_box // 2
                center_y = y + h_box // 2

                obj_depth = depth_map[y : y + h_box, x : x + w_box]
                avg_depth = np.median(obj_depth)
                distance = self._depth_to_distance(avg_depth)

                if 3.0 < distance < self.MAX_DETECTION_RANGE:
                    detected_obj = DetectedTarget(
                        class_name="balloon_car",
                        confidence=min(area / 3000.0, 0.8),
                        bbox=(x, y, w_box, h_box),
                        center=(center_x, center_y),
                        depth=avg_depth,
                        distance=distance,
                        timestamp=time.time(),
                        is_target_vehicle=True,
                    )
                    detected_objects.append(detected_obj)

        return detected_objects

    def _depth_to_distance(self, depth_value):
        """Convert MiDaS depth to real-world distance"""
        normalized_depth = depth_value / 255.0
        distance = 30.0 / (normalized_depth * 2.0 + 0.1)
        return max(0.5, min(distance, 100.0))

    def _radar_loop(self):
        """Radar acquisition thread"""
        if not self.radar_channel:
            return

        while self.running:
            try:
                frame = self.radar_channel.read(timeout=50)
                if (
                    0x710 <= frame.id <= 0x72F  # Tracked objects (with ID)
                    or 0x510 <= frame.id <= 0x52F  # Dynamic objects (no ID)
                    or 0x590 <= frame.id <= 0x5AF  # Static objects (no ID)
                ):
                    # Pass CAN ID to parsing function
                    target = self._parse_radar_data(frame.data, frame.id)
                    if target and target.x_distance > 0:
                        self.radar_targets.append(target)
            except canlib.canNoMsg:
                continue
            except Exception as e:
                print(f"Radar error: {e}")
                time.sleep(0.1)

    def _vision_loop(self):
        """Vision processing thread"""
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

            # Detect target vehicles (balloon car)
            detected_objects = self._detect_target_vehicles(frame, depth_map)
            self.detected_objects.extend(detected_objects)

            time.sleep(0.033)  # ~30 FPS

    def _fusion_loop(self):
        """Sensor fusion and target tracking"""
        while self.running:
            fused_targets = self._fuse_sensors()
            self.fused_targets.extend(fused_targets)
            self._update_competition_state(fused_targets)
            time.sleep(0.05)  # 20 Hz

    def _find_target_by_tracking_id(self, fused_targets, target_tracking_id):
        """Find target with same tracking ID across static/dynamic transitions"""
        if not target_tracking_id:
            return None

        for target in fused_targets:
            if target.tracking_id == target_tracking_id:
                return target
        return None

    def _fuse_sensors(self):
        """Fuse sensors - MODIFIED FOR RADAR-ONLY OPERATION."""
        current_time = time.time()
        fused_targets = []

        # Get recent radar data
        recent_radar = [
            t for t in self.radar_targets if current_time - t.timestamp < 0.2
        ]

        # Process each radar target directly, ignoring vision data
        for radar_target in recent_radar:
            # Filter for targets directly in front of the vehicle
            if (
                radar_target.x_distance > 0
                and abs(radar_target.y_distance) < self.VEHICLE_WIDTH * 1.5
            ):
                # Create a FusedTarget directly from radar data.
                # Bbox is None as there is no vision input.
                fused_target = FusedTarget(
                    distance=radar_target.x_distance,
                    lateral_offset=radar_target.y_distance,
                    velocity=radar_target.vx,
                    confidence=0.9,  # Assign a high, constant confidence for radar
                    bbox=None,  # No bounding box without the camera
                    timestamp=current_time,
                    tracking_stable=(radar_target.tracking_id is not None),
                    ttc=radar_target.ttc,
                    tracking_id=radar_target.tracking_id,
                    object_type=radar_target.object_type,
                )
                fused_targets.append(fused_target)

        # NOTE: The logic to add vision-only objects has been removed.
        return fused_targets

    def _update_competition_state(self, fused_targets):
        """Update competition state based on target detection and movement"""
        current_time = time.time()

        # Find the closest, most confident target in front (balloon car)
        valid_targets = [
            t for t in fused_targets if t.confidence > 0.5 and t.distance > 1.0
        ]

        if valid_targets:
            selected_target = None

            if self.current_target and hasattr(self.current_target, "tracking_id"):
                selected_target = self._find_target_by_tracking_id(
                    valid_targets, self.current_target.tracking_id
                )

            if not selected_target:
                valid_targets.sort(key=lambda x: (x.distance, -x.confidence))
                selected_target = valid_targets[0]

            self.target_detected = True
            self.current_target = selected_target
            self.target_lost_time = None

            if abs(selected_target.velocity) > 0.5:
                self.target_moving = True
                if not self.target_movement_detected:
                    self.target_movement_detected = True
                    print("Target balloon car started moving! Beginning to follow...")
            else:
                self.target_moving = False

            if (
                self.acc_state == ACCState.WAITING_FOR_TARGET
                and self.target_moving
                and self.target_movement_detected
            ):
                print("Transitioning to following mode")
                self.acc_state = ACCState.FOLLOWING_TARGET
                self.following_target = True

            elif self.acc_state == ACCState.FOLLOWING_TARGET:
                if (
                    selected_target.distance < 30.0
                    and abs(selected_target.lateral_offset) < self.VEHICLE_WIDTH
                ):
                    self.following_target = True
                else:
                    print("Target may have exited lane - switching to cruise mode")
                    self.acc_state = ACCState.TARGET_LOST_CRUISING
                    self.following_target = False
        else:
            if self.target_detected:
                self.target_lost_time = current_time

            self.target_detected = False
            self.current_target = None

            if (
                self.acc_state == ACCState.FOLLOWING_TARGET
                and self.target_lost_time
                and current_time - self.target_lost_time > self.TARGET_LOST_TIMEOUT
            ):
                print("Target lost for too long - switching to cruise mode at 25 km/h")
                self.acc_state = ACCState.TARGET_LOST_CRUISING
                self.following_target = False

    def _control_loop(self):
        """Main ACC control loop"""
        while self.running:
            if self.longitudinal_switch_active:
                self._update_competition_control()
            time.sleep(0.1)  # 10 Hz control loop

    def _update_competition_control(self):
        """Update control based on competition state"""
        current_time = time.time()
        dt = current_time - self.last_control_time
        self.last_control_time = current_time

        if dt > 0.5:  # Reset if too much time has passed
            self._reset_pid_controller()
            return
        if self._emergency_brake_check():
            return

        if self.acc_state == ACCState.WAITING_FOR_TARGET:
            # Stay stationary until target starts moving
            if self.target_movement_detected:
                # Begin following
                pass
            else:
                # Stay stopped
                # Light brake to stay stationary
                self._send_speed_command(0, 20)
                return

        elif self.acc_state == ACCState.FOLLOWING_TARGET:
            if self.following_target and self.current_target:
                # Maintain 1-second time gap
                self._maintain_time_gap()
            else:
                # Fallback to cruise
                self._cruise_at_target_speed()

        elif self.acc_state == ACCState.TARGET_LOST_CRUISING:
            # Cruise at 25 km/h when target lost
            self._cruise_at_target_speed()

    def _maintain_time_gap(self):
        """Maintain 1-second time gap with latency compensation"""
        if not self.current_target or self.current_speed <= 0.1:
            return

        # Compensate for system latency by predicting target position
        predicted_target = self._predict_target_state(
            self.current_target, self.TOTAL_SYSTEM_LATENCY
        )
        predicted_distance = (
            predicted_target["distance"]
            if predicted_target
            else self.current_target.distance
        )
        predicted_ego_position = self.current_speed / 3.6 * self.TOTAL_SYSTEM_LATENCY

        # Use predicted positions for control calculations
        compensated_distance = predicted_distance - predicted_ego_position

        # --- No change to the logic above this line ---

        # Calculate desired speed using predicted positions
        # NOTE: Desired distance is based on a 1-second gap from the *ego vehicle's* current speed
        desired_distance = self.current_speed * self.TARGET_TIME_GAP / 3.6
        distance_error = compensated_distance - desired_distance

        # This is the corrected control logic structure
        if abs(self.current_target.velocity) > 0.5:  # Target is MOVING
            predicted_target_velocity = self.current_target.velocity
            relative_velocity = self.current_speed / 3.6 - predicted_target_velocity

            if relative_velocity > 0.5:  # EGO vehicle is APPROACHING the target
                # --- THIS IS THE NEW, CORRECTED LOGIC ---
                # It REPLACES the old line.

                # Convert target's velocity from m/s to km/h to use as a baseline
                target_speed_kmh = self.current_target.velocity * 3.6

                # Use the distance_error to make fine adjustments
                adjustment = distance_error * 1.5

                # The new target speed is based on the target's actual speed + adjustment
                target_speed = max(0.0, target_speed_kmh + adjustment)

            else:  # Target is MOVING AWAY or at the same speed
                target_speed = min(
                    self.CRUISE_SPEED, self.current_speed + distance_error * 1.0
                )

        else:  # Target is STATIONARY
            # Logic for a stopped vehicle remains unchanged
            if compensated_distance < self.MIN_FOLLOW_DISTANCE:
                # Aggressive deceleration
                target_speed = max(0.0, self.current_speed * 0.5)
            elif distance_error > 0:  # Too far
                target_speed = min(
                    self.CRUISE_SPEED, self.current_speed + distance_error * 0.8
                )
            else:  # Too close
                target_speed = max(2.0, self.current_speed + distance_error * 2.5)

        # Apply PID control with the calculated target_speed
        self._apply_pid_control(target_speed)

    def _calculate_ttc_with_latency(self):
        """Calculate Time-To-Collision accounting for system latency"""
        if not self.current_target or self.current_speed <= 0.1:
            return float("inf")

        # Current relative velocity
        ego_velocity_ms = self.current_speed / 3.6
        relative_velocity = ego_velocity_ms - self.current_target.velocity

        if relative_velocity <= 0:  # Not approaching
            return float("inf")

        # Compensate for latency in TTC calculation
        compensated_distance = self.current_target.distance - (
            relative_velocity * self.TOTAL_SYSTEM_LATENCY
        )

        if compensated_distance <= 0:
            return 0  # Already colliding

        return compensated_distance / relative_velocity

    def _emergency_brake_check(self):
        """Enhanced emergency braking with target prediction"""
        if not self.current_target:
            return False

        # Predict target position for more accurate TTC
        predicted_target = self._predict_target_state(
            self.current_target, self.TOTAL_SYSTEM_LATENCY
        )
        if predicted_target:
            # Use predicted distance for TTC calculation
            ego_velocity_ms = self.current_speed / 3.6
            relative_velocity = ego_velocity_ms - predicted_target["velocity"]

            if relative_velocity > 0:
                ttc = predicted_target["distance"] / relative_velocity
                if ttc < 1.5:
                    print(f"EMERGENCY BRAKE: Predicted TTC = {ttc:.2f}s")
                    self._send_speed_command(0, 100)
                    return True
        return False

    def _predict_target_state(self, target, prediction_time):
        """Predict target position and velocity after given time"""
        if not target:
            return None

        # Simple linear prediction (can be enhanced with acceleration data)
        predicted_distance = target.distance + (target.velocity * prediction_time)
        predicted_velocity = target.velocity  # Assume constant velocity

        # Ensure predicted distance stays positive
        predicted_distance = max(0.5, predicted_distance)

        return {
            "distance": predicted_distance,
            "velocity": predicted_velocity,
            "confidence": target.confidence * 0.9,  # Reduce confidence for predictions
        }

    def _cruise_at_target_speed(self):
        """Cruise at 25 km/h when target is lost"""
        self._apply_pid_control(self.CRUISE_SPEED)

    def _apply_pid_control(self, target_speed):
        """Apply PID control for speed adjustment with throttle ramping"""
        speed_error = target_speed - self.current_speed
        dt = 0.1  # 10Hz control loop
        
        self.pid_integral += speed_error * dt
        self.pid_integral = max(-10, min(10, self.pid_integral))  # Clamp integral
        
        derivative = (speed_error - self.pid_last_error) / dt
        self.pid_last_error = speed_error
        
        # Calculate control output
        control_output = (
            self.pid_kp * speed_error + 
            self.pid_ki * self.pid_integral + 
            self.pid_kd * derivative
        )
        
        # Send control command with ramping
        if control_output > 0:
            # Calculate target throttle
            target_throttle = min(100, max(0, int(control_output * 8)))
            
            # Apply ramping
            final_throttle = self._apply_advanced_throttle_ramping(target_throttle, self.current_speed)
            brake = 0
        else:
            # Braking - reset throttle immediately  
            self.current_throttle = 0.0
            final_throttle = 0
            brake = min(100, max(0, int(-control_output * 8)))
        
        self._send_speed_command(final_throttle, brake)

    def _apply_advanced_throttle_ramping(self, target_throttle, current_speed):
        """Advanced throttle ramping based on vehicle state"""
        
        # Different ramp rates for different scenarios
        if current_speed < 5.0:  # Vehicle starting from stop
            max_step = 3.0  # Slower ramp for startup
            min_throttle = 20.0  # Higher minimum for motor startup
        elif current_speed < 15.0:  # Low speed acceleration  
            max_step = 4.0
            min_throttle = 10.0
        else:  # Normal driving
            max_step = 6.0
            min_throttle = 5.0
            
        # Calculate throttle step with vehicle speed consideration
        throttle_step = max_step * (1.0 + current_speed / 50.0)  # Faster ramp at higher speeds
        
        if target_throttle > self.current_throttle:
            # Gradual increase
            self.current_throttle = min(target_throttle, 
                                    self.current_throttle + throttle_step)
            # Apply minimum throttle for motor
            if self.current_throttle > 0 and self.current_throttle < min_throttle:
                self.current_throttle = min_throttle
        else:
            # Faster decrease (but still gradual)
            decrease_step = throttle_step * 1.5
            self.current_throttle = max(target_throttle,
                                    self.current_throttle - decrease_step)
        
        return int(self.current_throttle)


    def _send_speed_command(self, target_acceleration, brake):
        """Send speed control command via CAN with gradual throttle ramping"""
        
        # Apply throttle ramping for smooth acceleration
        if target_acceleration > 0:
            # Calculate desired throttle increase
            throttle_step = min(self.max_throttle_step, 
                               self.throttle_ramp_rate * 0.1)  # 0.1 is dt (10Hz)
            
            # Gradually increase throttle
            if self.current_throttle < target_acceleration:
                self.current_throttle = min(target_acceleration, 
                                          self.current_throttle + throttle_step)
            else:
                # Allow quick decrease if needed
                self.current_throttle = target_acceleration
                
            # Ensure minimum throttle for motor startup
            if self.current_throttle > 0 and self.current_throttle < self.min_throttle_for_start:
                self.current_throttle = self.min_throttle_for_start
                
        else:
            # Quick throttle release for braking
            self.current_throttle = 0.0
            
        # Convert to integer for CAN message
        final_throttle = int(self.current_throttle)
        
        # Construct CAN message with ramped throttle
        speed_data = [
            final_throttle,  # Byte 0 - Gradual acceleration value (0-100)
            0x00,           # Byte 1 - Reserved
            brake,          # Byte 2 - Brake value (0-100)
            0x00,           # Byte 3 - Reserved  
            0x33,           # Byte 4 - ACC active flag
            0x00,           # Byte 5 - Reserved
            0x00,           # Byte 6 - Reserved
            0x00,           # Byte 7 - Reserved
        ]
        
        enqueue_cmd(speed_data)
        
        # Debug output for monitoring throttle ramping
        if final_throttle > 0:
            print(f"Throttle: {final_throttle}% (Target: {target_acceleration}%)")

    def _reset_pid_controller(self):
        """Reset PID controller state"""
        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.last_control_time = time.time()

    def _calculate_time_gap(self):
        """Calculate current time gap to target"""
        if self.following_target and self.current_target and self.current_speed > 0:
            return self.current_target.distance / (self.current_speed / 3.6)
        return float("inf")

    def update_speed(self, speed_kmh):
        """Update current vehicle speed from GNSS"""
        self.current_speed = speed_kmh

    def get_visualization_frame(self):
        """Get current frame with competition ACC visualization"""
        if self.current_frame is None:
            return None

        vis_frame = self.current_frame.copy()
        current_time = time.time()

        # Draw fused targets
        recent_targets = [
            t for t in self.fused_targets if current_time - t.timestamp < 1.0
        ]

        for target in recent_targets:
            if target.bbox:
                x, y, w, h = target.bbox

                # Color based on tracking state
                if target == getattr(self, "current_target", None):
                    color = (0, 255, 0) if self.following_target else (0, 255, 255)
                    thickness = 3
                else:
                    color = (255, 255, 0)
                    thickness = 2

                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, thickness)

                # Draw target info
                label = f"Balloon Car {target.distance:.1f}m"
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

        # Draw competition status
        state_colors = {
            ACCState.IDLE: (128, 128, 128),
            ACCState.WAITING_FOR_TARGET: (255, 255, 0),
            ACCState.FOLLOWING_TARGET: (0, 255, 0),
            ACCState.TARGET_LOST_CRUISING: (255, 165, 0),
            ACCState.COMPETITION_COMPLETE: (0, 0, 255),
        }

        state_color = state_colors.get(self.acc_state, (255, 255, 255))
        cv2.putText(
            vis_frame,
            f"State: {self.acc_state.value.upper()}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            state_color,
            2,
        )

        # Speed and time gap info
        cv2.putText(
            vis_frame,
            f"Speed: {self.current_speed:.1f} km/h",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        time_gap = self._calculate_time_gap()
        if time_gap != float("inf"):
            gap_color = (0, 255, 0) if 0.8 <= time_gap <= 1.2 else (0, 255, 255)
            cv2.putText(
                vis_frame,
                f"Time Gap: {time_gap:.2f}s (Target: 1.0s)",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                gap_color,
                2,
            )

        # Competition info
        if self.longitudinal_switch_active:
            cv2.putText(
                vis_frame,
                "COMPETITION MODE ACTIVE",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if self.target_movement_detected:
                cv2.putText(
                    vis_frame,
                    "Target balloon car detected moving",
                    (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

        return vis_frame

    def start(self):
        """Start the competition ACC system"""
        print("BAJA SAE India 2025 - Adaptive Cruise Control (ACC)")
        print("Competition Mode: Maintain 1-second time gap behind target balloon car")
        print("Starting sequence:")
        print("1. Vehicle positioned 8m behind target balloon car")
        print("2. Both vehicles start from complete stop")
        print("3. Target balloon car follows pre-programmed speed profile")
        print("4. Ego vehicle maintains 1-second time gap when target moves")
        print("5. Cruise at 25 km/h if target lost/exits lane")
        print("-" * 60)

        # Start all threads
        self.radar_thread = threading.Thread(target=self._radar_loop)
        self.vision_thread = threading.Thread(target=self._vision_loop)
        self.fusion_thread = threading.Thread(target=self._fusion_loop)
        self.control_thread = threading.Thread(target=self._control_loop)
        self.speed_transmission_thread = threading.Thread(
            target=self._speed_transmission_loop
        )

        self.radar_thread.start()
        self.vision_thread.start()
        self.fusion_thread.start()
        self.control_thread.start()
        self.speed_transmission_thread.start()

        print(
            "All systems active. Press 'l' to activate longitudinal control, 'q' to quit"
        )

        try:
            while self.running:
                vis_frame = self.get_visualization_frame()
                if vis_frame is not None:
                    cv2.imshow("BAJA Competition ACC System", vis_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("l"):
                    self.set_longitudinal_switch(not self.longitudinal_switch_active)

                self._print_competition_status()

        except KeyboardInterrupt:
            print("\nShutting down...")

        self.stop()

    def _print_competition_status(self):
        """Print competition-specific status"""
        radar_count = len(
            [t for t in self.radar_targets if time.time() - t.timestamp < 1.0]
        )
        object_count = len(
            [o for o in self.detected_objects if time.time() - o.timestamp < 1.0]
        )
        fused_count = len(
            [f for f in self.fused_targets if time.time() - f.timestamp < 1.0]
        )

        state_icons = {
            ACCState.IDLE: "⏸️",
            ACCState.WAITING_FOR_TARGET: "⏳",
            ACCState.FOLLOWING_TARGET: "🎯",
            ACCState.TARGET_LOST_CRUISING: "🚗",
            ACCState.COMPETITION_COMPLETE: "🏁",
        }

        status_line = (
            f"\r{state_icons.get(self.acc_state, '?')} State: {self.acc_state.value.upper()} | "
            f"Speed: {self.current_speed:5.1f} km/h | "
            f"Radar: {radar_count:2d} | Objects: {object_count:2d} | Fused: {fused_count:2d}"
        )

        if self.target_detected and self.current_target:
            time_gap = self._calculate_time_gap()
            status_line += f" | Target: {self.current_target.distance:5.1f}m"
            if time_gap != float("inf"):
                status_line += f" | Gap: {time_gap:4.2f}s"

        status_line += f" | Long: {'ON' if self.longitudinal_switch_active else 'OFF'}"

        print(status_line, end="", flush=True)

    def stop(self):
        """Cleanup and stop the system"""
        self.running = False

        # Stop vehicle control
        self._send_speed_command(0, 0)

        # Wait for threads to finish
        threads = [
            self.radar_thread,
            self.vision_thread,
            self.fusion_thread,
            self.control_thread,
            self.speed_transmission_thread,
        ]

        for thread in threads:
            if thread:
                thread.join()

        # Cleanup
        if self.cap:
            self.cap.release()
        if self.radar_channel:
            self.radar_channel.busOff()
            self.radar_channel.close()

        cv2.destroyAllWindows()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Print final competition results
        print("\n" + "=" * 60)
        print("BAJA SAE India 2025 - ACC Competition Results")
        print("=" * 60)

        if self.time_gap_deviations:
            avg_deviation = sum(self.time_gap_deviations) / len(
                self.time_gap_deviations
            )
            max_deviation = max(self.time_gap_deviations)
            print("Time Gap Performance:")
            print(f"  Average deviation from 1.0s: {avg_deviation:.3f}s")
            print(f"  Maximum deviation: {max_deviation:.3f}s")
            print(f"  Total samples: {len(self.time_gap_deviations)}")

            # Competition scoring simulation
            total_deviation = sum(self.time_gap_deviations)
            print(f"  Cumulative deviation (Trun): {total_deviation:.3f}s")
        else:
            print("No time gap data recorded")

        if self.target_movement_detected:
            print("✅ Target balloon car movement detected successfully")
        else:
            print("❌ Target balloon car movement not detected")

        state_summary = {
            ACCState.WAITING_FOR_TARGET: "Waited for target to start moving",
            ACCState.FOLLOWING_TARGET: "Successfully followed target with time gap control",
            ACCState.TARGET_LOST_CRUISING: "Cruised at 25 km/h after target loss",
            ACCState.COMPETITION_COMPLETE: "Competition completed successfully",
        }

        print(f"Final State: {state_summary.get(self.acc_state, 'Unknown state')}")
        print("=" * 60)
        print("Competition ACC system shutdown complete")


# Usage for BAJA SAE India 2025 Competition
if __name__ == "__main__":
    print("BAJA SAE India 2025 - Adaptive Cruise Control (ACC)")
    print("Competition Mode: 1-second time gap maintenance behind target balloon car")
    print("Sequence: Wait for target → Follow with 1s gap → Cruise at 25km/h if lost")
    print("-" * 60)

    # Initialize competition ACC system with continuous speed transmission
    acc_system = CompetitionACC(radar_channel=1, use_yolo=True)

    print("Competition ACC system ready!")
    print("Press 'l' after starting to activate longitudinal control")
    print("System will automatically detect target movement and maintain time gap")

    acc_system.start()
