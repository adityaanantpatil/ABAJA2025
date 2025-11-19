#!/usr/bin/env python3
"""
THROTTLE-ONLY ADAPTIVE CRUISE CONTROL SYSTEM
Motor Cutoff Issue Solution: PID controls ONLY throttle, brake only for emergency

Key Features:
- PID controls ONLY throttle (0-100%)
- NO regular brake control to avoid motor cutoff
- Brake ONLY for emergency (< 3m) + quick release
- Distance-based throttle reduction for smooth deceleration
- Fast ACC loop restart after emergency brake release
"""

import threading
import time
import datetime
import cv2
import numpy as np
from typing import Optional, Dict, Any
import struct
import serial
from canlib import Frame, canlib
from canlib.canlib import ChannelData

# Import from existing modules
from can_communication import enqueue_cmd, send_gnss_speed
import radar

class ThrottleOnlyACC:
    def __init__(self, camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1"):
        """Initialize Throttle-Only ACC to avoid motor cutoff issues"""

        # === TARGET DETECTION PARAMETERS ===
        self.target_movement_threshold = 0.3  # Target velocity threshold (m/s)
        self.target_is_moving = False         # Is target currently moving
        self.target_was_detected = False      # Was target ever detected
        self.target_movement_confirmed = False # Movement confirmed for >1 second
        self.movement_detection_time = 0.0    # Time when movement was first detected

        # === DISTANCE CONTROL (LARGER DISTANCES FOR THROTTLE-ONLY) ===
        self.min_activation_distance = 10.0   # Don't start until target > 10m
        self.emergency_brake_distance = 3.0   # Emergency brake ONLY at 3m
        self.close_throttle_distance = 5.0    # Start throttle reduction at 5m
        self.moderate_throttle_distance = 8.0 # Moderate throttle reduction at 8m
        self.safe_follow_distance = 12.0      # Safe following distance
        self.max_follow_distance = 20.0       # Max distance to follow target

        # === SPEED CONTROL ===
        self.max_cruise_speed = 25.0          # Maximum speed (25 km/h)
        self.current_speed = 0.0              # Current vehicle speed from GNSS
        self.target_speed = 0.0               # Target speed based on distance

        # === THROTTLE-ONLY PID CONTROLLER ===
        self.pid_kp = 5.0     # Higher proportional gain for throttle-only
        self.pid_ki = 1.5     # Increased integral gain
        self.pid_kd = 2.0     # Increased derivative gain

        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.throttle_pid_output = 0.0        # PID output for throttle control

        # === THROTTLE CONTROL ===
        self.current_throttle = 0.0           # Current throttle (0-100)
        self.throttle_ramp_rate = 4.0         # Throttle change rate per cycle
        self.min_throttle_for_movement = 15.0 # Minimum throttle to maintain movement

        # === EMERGENCY BRAKE SYSTEM ===
        self.current_brake = 0.0              # Current brake (0-100)
        self.emergency_brake_active = False   # Emergency brake state
        self.emergency_brake_time = 0.0       # When emergency brake was applied
        self.emergency_brake_duration = 1.0   # Quick release after 1 second

        # === SYSTEM STATE ===
        self.is_running = True
        self.acc_active = False
        self.emergency_stop = False
        self.current_steering = 0x32          # Centered steering

        # === TARGET TRACKING ===
        self.target_object_distance = float('inf')
        self.target_object_velocity = 0.0
        self.tracked_objects = {}
        self.target_history = []              # Store target positions for movement detection

        # === HARDWARE SETUP ===
        self.camera_id = camera_id
        self.cap = None
        self.radar_channel = radar_channel
        self.radar_ch = None
        self.gnss_port = gnss_port
        self.gnss_serial = None

        # === THREADING ===
        self.radar_thread = None
        self.control_thread = None
        self.camera_thread = None
        self.gnss_thread = None

        # === TIMING ===
        self.last_control_time = time.time()
        self.control_dt = 0.1  # 10Hz control loop

        # === LOGGING ===
        self.log_file = None
        self.setup_logging()

    def setup_logging(self):
        """Setup logging for ACC session"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"throttle_only_acc_log_{timestamp}.txt"
        self.log_file = open(log_filename, 'w')
        self.log_file.write("*** THROTTLE-ONLY ACC CONTROL LOG ***\n")
        self.log_file.write("*** MOTOR CUTOFF SOLUTION ***\n")
        self.log_file.write(f"*** START TIME: {datetime.datetime.now()} ***\n")
        self.log_file.write("-" * 60 + "\n")
        self.log_file.flush()
        print(f"Logging to: {log_filename}")

    def log_message(self, message):
        """Log message with timestamp"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        log_entry = f"{timestamp}: {message}"
        self.log_file.write(log_entry + "\n")
        self.log_file.flush()
        print(log_entry)

    # === HARDWARE INITIALIZATION === 

    def setup_camera(self):
        """Initialize camera"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            self.log_message("ERROR: Could not open camera")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.log_message("Camera initialized successfully")
        return True

    def setup_radar(self):
        """Initialize radar channel"""
        try:
            self.radar_ch = radar.setUpChannel(channel=self.radar_channel)
            self.log_message(f"Radar initialized on channel {self.radar_channel}")
            return True
        except Exception as e:
            self.log_message(f"ERROR: Could not initialize radar: {e}")
            return False

    def setup_gnss(self):
        """Initialize GNSS for speed reading"""
        try:
            self.gnss_serial = serial.Serial(self.gnss_port, 115200, timeout=1)
            self.log_message(f"GNSS initialized on {self.gnss_port}")
            return True
        except Exception as e:
            self.log_message(f"ERROR: Could not initialize GNSS: {e}")
            return False

    # === GNSS SPEED READING ===

    def gnss_loop(self):
        """Continuous GNSS speed reading"""
        self.log_message("GNSS monitoring started")

        while self.is_running:
            try:
                if self.gnss_serial:
                    line = self.gnss_serial.readline().decode(errors="ignore").strip()

                    if line.startswith("$GNRMC"):
                        parts = line.split(",")
                        if len(parts) > 7 and parts[7] != "":
                            speed_knots = float(parts[7])
                            self.current_speed = speed_knots * 1.852  # Convert to km/h

                    elif line.startswith("$GNVTG"):
                        parts = line.split(",")
                        if len(parts) > 7 and parts[7] != "":
                            self.current_speed = float(parts[7])  # Already in km/h

            except Exception as e:
                if self.is_running:
                    self.log_message(f"GNSS error: {e}")

            time.sleep(0.05)  # 20Hz GNSS reading

    # === RADAR TRACKING WITH MOVEMENT DETECTION ===

    def radar_loop(self):
        """Radar loop with target movement detection"""
        self.log_message("Radar monitoring started")

        while self.is_running:
            try:
                frame = self.radar_ch.read(timeout=100)

                # Parse tracked objects (0x710-0x71F)
                if 0x710 <= frame.id <= 0x71F:
                    parsed = radar.parse_tracked_object(frame.data)
                    if parsed:
                        obj_id = parsed['tracking_id']

                        # Calculate distance and filter for objects in front
                        x_dist = parsed['x_distance']
                        y_dist = parsed['y_distance'] 
                        distance = np.sqrt(x_dist**2 + y_dist**2)
                        vx = parsed['vx']  # Target velocity

                        # Only consider objects in front of vehicle
                        if x_dist > 0 and abs(y_dist) < 3.5:  # 3.5m lane width tolerance
                            self.tracked_objects[obj_id] = {
                                'distance': distance,
                                'x_distance': x_dist,
                                'y_distance': y_dist,
                                'vx': vx,
                                'vy': parsed['vy'],
                                'timestamp': time.time()
                            }

                # Process target detection and movement
                self._process_target_detection()

            except Exception as e:
                if self.is_running:
                    self.log_message(f"Radar error: {e}")

            time.sleep(0.01)

    def _process_target_detection(self):
        """Process target detection with movement confirmation"""
        current_time = time.time()

        # Clean up old objects (older than 1.5 seconds)
        self.tracked_objects = {
            k: v for k, v in self.tracked_objects.items()
            if current_time - v['timestamp'] < 1.5
        }

        if self.tracked_objects:
            # Find closest target in front
            closest_target = min(self.tracked_objects.values(), key=lambda x: x['distance'])
            self.target_object_distance = closest_target['distance']
            self.target_object_velocity = abs(closest_target['vx'])  # Target velocity

            # Store target history for movement detection
            self.target_history.append({
                'distance': self.target_object_distance,
                'velocity': self.target_object_velocity,
                'timestamp': current_time
            })

            # Keep only last 2 seconds of history
            self.target_history = [
                h for h in self.target_history 
                if current_time - h['timestamp'] < 2.0
            ]

            # TARGET MOVEMENT DETECTION
            self._detect_target_movement()
            self.target_was_detected = True

        else:
            # No target detected
            self.target_object_distance = float('inf')
            self.target_object_velocity = 0.0
            self.target_is_moving = False
            self.target_movement_confirmed = False

    def _detect_target_movement(self):
        """Detect if target is actually moving"""

        # Check velocity-based movement
        velocity_moving = self.target_object_velocity > self.target_movement_threshold

        # Check position-based movement (distance changing over time)
        position_moving = False
        if len(self.target_history) >= 5:  # Need at least 5 data points
            old_distances = [h['distance'] for h in self.target_history[-5:-2]]
            new_distances = [h['distance'] for h in self.target_history[-3:]]

            if old_distances and new_distances:
                old_avg = sum(old_distances) / len(old_distances)
                new_avg = sum(new_distances) / len(new_distances)
                distance_change = abs(old_avg - new_avg)
                position_moving = distance_change > 0.5  # 0.5m change indicates movement

        # Combine both methods
        currently_moving = velocity_moving or position_moving

        # Movement confirmation logic
        if currently_moving and not self.target_is_moving:
            self.target_is_moving = True
            self.movement_detection_time = time.time()
            self.log_message(f"TARGET MOVEMENT DETECTED: Vel={self.target_object_velocity:.2f}m/s, Dist={self.target_object_distance:.1f}m")

        elif not currently_moving and self.target_is_moving:
            self.target_is_moving = False
            self.target_movement_confirmed = False
            self.log_message("TARGET STOPPED MOVING")

        # Confirm movement after 1 second
        if (self.target_is_moving and 
            time.time() - self.movement_detection_time > 1.0):
            self.target_movement_confirmed = True

    # === DISTANCE-BASED THROTTLE TARGET SPEED ===

    def calculate_throttle_target_speed(self):
        """Calculate target speed for throttle-only control with larger distances"""

        if not self.acc_active:
            self.target_speed = 0.0
            return

        # Only proceed if target is confirmed moving
        if not self.target_movement_confirmed:
            self.target_speed = 0.0
            self.log_message("WAITING: Target not confirmed moving - Speed = 0")
            return

        distance = self.target_object_distance

        # THROTTLE-ONLY SPEED CALCULATION (LARGER SAFE DISTANCES)
        if distance <= self.emergency_brake_distance:
            # Emergency zone: Target speed = 0 (brake will be applied separately)
            self.target_speed = 0.0
            self.log_message(f"EMERGENCY ZONE: {distance:.1f}m ≤ 3m - Target speed: 0 km/h")

        elif distance <= self.close_throttle_distance:
            # Close throttle reduction: 3-10 km/h (very slow)
            speed_ratio = (distance - self.emergency_brake_distance) / \
                         (self.close_throttle_distance - self.emergency_brake_distance)
            self.target_speed = 3.0 + (7.0 * speed_ratio)  # 3-10 km/h
            self.log_message(f"CLOSE THROTTLE: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        elif distance <= self.moderate_throttle_distance:
            # Moderate throttle: 10-18 km/h
            speed_ratio = (distance - self.close_throttle_distance) / \
                         (self.moderate_throttle_distance - self.close_throttle_distance)
            self.target_speed = 10.0 + (8.0 * speed_ratio)  # 10-18 km/h
            self.log_message(f"MODERATE THROTTLE: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        elif distance <= self.safe_follow_distance:
            # Safe following: 18-23 km/h
            speed_ratio = (distance - self.moderate_throttle_distance) / \
                         (self.safe_follow_distance - self.moderate_throttle_distance)
            self.target_speed = 18.0 + (5.0 * speed_ratio)  # 18-23 km/h
            self.log_message(f"SAFE FOLLOW: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        elif distance <= self.max_follow_distance:
            # Normal following: 23-25 km/h
            speed_ratio = (distance - self.safe_follow_distance) / \
                         (self.max_follow_distance - self.safe_follow_distance)
            self.target_speed = 23.0 + (2.0 * speed_ratio)  # 23-25 km/h
            self.log_message(f"NORMAL FOLLOW: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        else:
            # Free driving: Full cruise speed
            self.target_speed = self.max_cruise_speed
            self.log_message(f"FREE CRUISE: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

    # === THROTTLE-ONLY PID CONTROLLER ===

    def calculate_throttle_pid(self):
        """Calculate PID output for throttle-only control"""

        # Speed error calculation
        speed_error = self.target_speed - self.current_speed
        dt = self.control_dt

        # PID terms
        self.pid_integral += speed_error * dt
        self.pid_integral = max(-15, min(15, self.pid_integral))  # Anti-windup clamp

        derivative = (speed_error - self.pid_last_error) / dt
        self.pid_last_error = speed_error

        # THROTTLE-ONLY PID OUTPUT
        self.throttle_pid_output = (
            self.pid_kp * speed_error + 
            self.pid_ki * self.pid_integral + 
            self.pid_kd * derivative
        )

        # Clamp PID output for throttle range (0-100)
        self.throttle_pid_output = max(0, min(100, self.throttle_pid_output))

        self.log_message(f"THROTTLE PID: Error={speed_error:.2f}, Output={self.throttle_pid_output:.2f}")

    def apply_throttle_only_control(self):
        """Apply throttle-only control based on PID output"""

        # Convert PID output to target throttle
        if self.throttle_pid_output > 5.0:
            # Positive PID: Apply throttle
            target_throttle = min(100, max(self.min_throttle_for_movement, self.throttle_pid_output))
            self.log_message(f"THROTTLE CONTROL: PID={self.throttle_pid_output:.2f} → Target={target_throttle:.1f}%")

        elif self.target_speed > 0 and self.current_speed > self.target_speed:
            # Need to slow down but target speed > 0: Use minimal throttle
            target_throttle = self.min_throttle_for_movement * 0.6  # Reduced throttle for coasting
            self.log_message(f"COASTING: Reducing throttle to {target_throttle:.1f}% to slow down")

        else:
            # No throttle needed
            target_throttle = 0
            self.log_message(f"NO THROTTLE: Target speed = 0 or coasting")

        # Apply smooth throttle ramping
        self.apply_smooth_throttle_ramping(target_throttle)

    def apply_smooth_throttle_ramping(self, target_throttle):
        """Apply smooth throttle ramping"""

        if target_throttle > self.current_throttle:
            # Gradually increase throttle
            self.current_throttle = min(target_throttle,
                                      self.current_throttle + self.throttle_ramp_rate)
        elif target_throttle < self.current_throttle:
            # Gradually decrease throttle
            self.current_throttle = max(target_throttle,
                                      self.current_throttle - self.throttle_ramp_rate)

        self.log_message(f"THROTTLE RAMP: Current={self.current_throttle:.1f}%, Target={target_throttle:.1f}%")

    # === EMERGENCY BRAKE SYSTEM ===

    def check_emergency_brake(self):
        """Check if emergency brake is needed and manage quick release"""
        current_time = time.time()

        # Emergency brake condition: Target < 3m
        if (self.target_movement_confirmed and 
            self.target_object_distance < self.emergency_brake_distance):

            if not self.emergency_brake_active:
                # Apply emergency brake
                self.emergency_brake_active = True
                self.emergency_brake_time = current_time
                self.current_brake = 100
                self.current_throttle = 0  # Cut throttle immediately
                self.log_message(f"EMERGENCY BRAKE APPLIED: Distance = {self.target_object_distance:.1f}m")

        else:
            # Check for brake release
            if self.emergency_brake_active:
                # Quick release after 1 second OR distance > 4m
                if (current_time - self.emergency_brake_time > self.emergency_brake_duration or 
                    self.target_object_distance > self.emergency_brake_distance + 1.0):

                    # Release emergency brake
                    self.emergency_brake_active = False
                    self.current_brake = 0
                    self.reset_throttle_pid()  # Reset PID for smooth restart
                    self.log_message(f"EMERGENCY BRAKE RELEASED: Distance = {self.target_object_distance:.1f}m - ACC RESTARTING")

    def send_throttle_control_command(self):
        """Send throttle-only control command with emergency brake"""

        throttle_cmd = int(self.current_throttle)
        brake_cmd = int(self.current_brake)

        # CAN command format
        command = [
            throttle_cmd,          # Byte 0 - Throttle (0-100)
            0x00,                  # Byte 1 - Reserved
            brake_cmd,             # Byte 2 - Brake (emergency only)
            0x00,                  # Byte 3 - Reserved
            self.current_steering, # Byte 4 - Steering
            0x00, 0x00, 0x00      # Bytes 5-7 - Reserved
        ]

        enqueue_cmd(command)
        send_gnss_speed(self.current_speed)

        # Debug output
        if throttle_cmd > 0 or brake_cmd > 0:
            control_type = "EMERGENCY BRAKE" if brake_cmd > 0 else "THROTTLE CONTROL"
            self.log_message(f"{control_type}: T:{throttle_cmd}% B:{brake_cmd}% | Speed:{self.current_speed:.1f}/{self.target_speed:.1f} km/h | Distance:{self.target_object_distance:.1f}m")

    # === MAIN CONTROL LOOP ===

    def throttle_control_loop(self):
        """Main throttle-only control loop"""
        self.log_message("THROTTLE-ONLY CONTROL LOOP STARTED")

        while self.is_running and not self.emergency_stop:
            current_time = time.time()
            dt = current_time - self.last_control_time

            if dt >= self.control_dt:  # 10Hz control loop
                self.last_control_time = current_time

                if self.acc_active:
                    # Step 1: Calculate target speed based on distance
                    self.calculate_throttle_target_speed()

                    # Step 2: Calculate throttle PID output
                    self.calculate_throttle_pid()

                    # Step 3: Apply throttle-only control
                    self.apply_throttle_only_control()

                    # Step 4: Check emergency brake (separate system)
                    self.check_emergency_brake()

                    # Step 5: Send control commands
                    self.send_throttle_control_command()

                else:
                    # ACC inactive - gradual stop
                    self.target_speed = 0.0
                    self.current_throttle = max(0, self.current_throttle - self.throttle_ramp_rate)
                    self.current_brake = 0
                    self.send_throttle_control_command()

            time.sleep(0.02)  # 50Hz loop for smooth operation

    # === CAMERA DISPLAY ===

    def camera_loop(self):
        """Camera display with throttle-only status"""
        self.log_message("Camera display started")

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.draw_throttle_status_overlay(frame)
            cv2.imshow('Throttle-Only ACC (Motor Cutoff Solution) - Live View', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.emergency_stop = True
                break
            elif key == ord('a'):
                self.toggle_acc()
            elif key == ord(' '):
                self.emergency_brake()

    def draw_throttle_status_overlay(self, frame):
        """Draw throttle-only status overlay"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 380), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y_offset = 35
        line_height = 25

        # Title
        cv2.putText(frame, "THROTTLE-ONLY ACC (Motor Cutoff Solution)", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += line_height

        # ACC Status
        acc_color = (0, 255, 0) if self.acc_active else (0, 0, 255)
        acc_text = "ACTIVE" if self.acc_active else "WAITING FOR 'A'"
        cv2.putText(frame, f"Status: {acc_text}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, acc_color, 2)
        y_offset += line_height

        # Target Movement Status
        if self.target_was_detected:
            if self.target_movement_confirmed:
                move_color = (0, 255, 0)
                move_text = f"MOVING ({self.target_object_velocity:.2f} m/s)"
            elif self.target_is_moving:
                move_color = (0, 255, 255)
                move_text = "DETECTING MOVEMENT..."
            else:
                move_color = (0, 165, 255)
                move_text = "STATIONARY - WAITING"
        else:
            move_color = (128, 128, 128)
            move_text = "NO TARGET DETECTED"

        cv2.putText(frame, f"Target: {move_text}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, move_color, 2)
        y_offset += line_height

        # Speed information
        cv2.putText(frame, f"Speed: {self.current_speed:.1f}/{self.target_speed:.1f} km/h", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height

        # Throttle PID Output
        pid_color = (0, 255, 0) if self.throttle_pid_output > 5 else (255, 255, 0)
        cv2.putText(frame, f"Throttle PID: {self.throttle_pid_output:.2f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, pid_color, 2)
        y_offset += line_height

        # Control outputs
        throttle_color = (0, 255, 0) if self.current_throttle > 0 else (128, 128, 128)
        cv2.putText(frame, f"Throttle: {self.current_throttle:.1f}%", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, throttle_color, 2)
        y_offset += line_height

        # Emergency brake status
        if self.emergency_brake_active:
            brake_color = (0, 0, 255)
            brake_text = f"EMERGENCY BRAKE: {self.current_brake:.1f}%"
        else:
            brake_color = (128, 128, 128)
            brake_text = "Emergency Brake: OFF"

        cv2.putText(frame, brake_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, brake_color, 2)
        y_offset += line_height

        # Control mode
        if self.emergency_brake_active:
            mode_text = "EMERGENCY BRAKING"
            mode_color = (0, 0, 255)
        elif self.current_throttle > 5:
            mode_text = "THROTTLE CONTROL"
            mode_color = (0, 255, 0)
        else:
            mode_text = "COASTING"
            mode_color = (255, 255, 0)

        cv2.putText(frame, f"Mode: {mode_text}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
        y_offset += line_height

        # Distance information with zones
        if self.target_object_distance != float('inf'):
            if self.target_object_distance <= self.emergency_brake_distance:
                dist_color = (0, 0, 255)  # Red
                zone_text = "EMERGENCY"
            elif self.target_object_distance <= self.close_throttle_distance:
                dist_color = (0, 165, 255)  # Orange
                zone_text = "CLOSE"
            elif self.target_object_distance <= self.moderate_throttle_distance:
                dist_color = (0, 255, 255)  # Yellow
                zone_text = "MODERATE"
            elif self.target_object_distance <= self.safe_follow_distance:
                dist_color = (0, 255, 0)  # Green
                zone_text = "SAFE"
            else:
                dist_color = (0, 255, 0)  # Green
                zone_text = "FREE"

            cv2.putText(frame, f"Distance: {self.target_object_distance:.1f}m ({zone_text})", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
        else:
            cv2.putText(frame, "Distance: No Target", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        y_offset += line_height

        # Motor cutoff solution highlight
        cv2.putText(frame, "Solution: PID→Throttle Only, Brake→Emergency Only", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y_offset += line_height

        # Distance zones
        cv2.putText(frame, "Zones: 3m=Emergency, 5m=Close, 8m=Moderate, 12m=Safe", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_offset += line_height

        # Controls
        cv2.putText(frame, "Controls: 'a'=Toggle ACC, 'q'=Quit, SPACE=E-Brake", 
                   (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # === SYSTEM CONTROL ===

    def toggle_acc(self):
        """Toggle throttle-only ACC system"""
        self.acc_active = not self.acc_active
        if self.acc_active:
            self.log_message("THROTTLE-ONLY ACC ACTIVATED")
            self.reset_throttle_pid()
        else:
            self.log_message("ACC DEACTIVATED")
            self.current_throttle = 0
            self.current_brake = 0
            self.emergency_brake_active = False
            self.target_movement_confirmed = False
            self.target_is_moving = False

    def emergency_brake(self):
        """Apply manual emergency brake"""
        self.log_message("MANUAL EMERGENCY BRAKE ACTIVATED")
        self.emergency_brake_active = True
        self.emergency_brake_time = time.time()
        self.current_throttle = 0
        self.current_brake = 100
        self.reset_throttle_pid()

    def reset_throttle_pid(self):
        """Reset throttle PID controller state"""
        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.throttle_pid_output = 0.0

    # === SYSTEM STARTUP/SHUTDOWN ===

    def start(self):
        """Start the Throttle-Only ACC system"""
        self.log_message("Starting Throttle-Only ACC System (Motor Cutoff Solution)")

        # Initialize hardware
        if not self.setup_camera():
            return False
        if not self.setup_radar():
            return False 
        if not self.setup_gnss():
            return False

        # Start threads
        self.gnss_thread = threading.Thread(target=self.gnss_loop, daemon=True)
        self.radar_thread = threading.Thread(target=self.radar_loop, daemon=True)
        self.control_thread = threading.Thread(target=self.throttle_control_loop, daemon=True)
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)

        self.gnss_thread.start()
        self.radar_thread.start()
        self.control_thread.start() 
        self.camera_thread.start()

        self.log_message("All systems started successfully")

        # Display startup message
        print("\n" + "="*80)
        print("THROTTLE-ONLY ADAPTIVE CRUISE CONTROL SYSTEM")
        print("MOTOR CUTOFF ISSUE SOLUTION")
        print("="*80)
        print("🎯 MOTOR CUTOFF SOLUTION IMPLEMENTED:")
        print("• PID controls ONLY throttle (0-100%)")
        print("• NO regular brake control to avoid motor cutoff")
        print("• Brake ONLY for emergency (< 3m distance)")
        print("• Quick brake release (1 second) + ACC restart")
        print("• Distance-based throttle reduction for smooth control")
        print("")
        print("📏 THROTTLE CONTROL ZONES (LARGER SAFE DISTANCES):")
        print("• ≤ 3m: Emergency brake only (motor cutoff acceptable)")
        print("• 3-5m: Close throttle reduction (3-10 km/h)")
        print("• 5-8m: Moderate throttle control (10-18 km/h)")
        print("• 8-12m: Safe following (18-23 km/h)")
        print("• 12-20m: Normal following (23-25 km/h)")
        print("• > 20m: Free cruise (25 km/h)")
        print("")
        print("⚡ KEY BENEFITS:")
        print("• Motor stays ON during normal operation")
        print("• Smooth throttle-only speed control")
        print("• Emergency brake for safety when needed")
        print("• Fast ACC restart after emergency")
        print("• Larger following distances for safety")
        print("")
        print("🚗 CONTROLS:")
        print("• 'a' key: Toggle Throttle-Only ACC")
        print("• 'q' key: Emergency stop and quit")
        print("• SPACE key: Manual emergency brake")
        print("="*80)

        # Wait for camera thread
        try:
            self.camera_thread.join()
        except KeyboardInterrupt:
            self.log_message("Keyboard interrupt received")

        self.stop()
        return True

    def stop(self):
        """Gracefully stop the system"""
        self.log_message("Stopping Throttle-Only ACC System")
        self.is_running = False

        # Send stop command
        stop_command = [0x00, 0x00, 0x64, 0x00, 0x32, 0x00, 0x00, 0x00]
        enqueue_cmd(stop_command)

        # Cleanup hardware
        if self.cap:
            self.cap.release()
        if self.radar_ch:
            radar.tearDownChannel(self.radar_ch)
        if self.gnss_serial:
            self.gnss_serial.close()

        cv2.destroyAllWindows()

        if self.log_file:
            self.log_file.write(f"*** END TIME: {datetime.datetime.now()} ***\n")
            self.log_file.close()

        self.log_message("Throttle-Only ACC System stopped successfully")

def main():
    """Main function"""
    print("=== BAJA SAE India 2025 - THROTTLE-ONLY ACC ===")
    print("\nMOTOR CUTOFF ISSUE SOLUTION:")
    print("✅ PID controls ONLY throttle - no motor cutoff")
    print("✅ Brake ONLY for emergency (< 3m)")
    print("✅ Quick brake release + ACC restart")
    print("✅ Larger safe distances for throttle-only control")
    print("✅ Smooth speed control without brake interference")

    input("\nPress Enter to start the THROTTLE-ONLY ACC system...")

    # Create and start throttle-only ACC system
    acc = ThrottleOnlyACC(camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1")

    try:
        acc.start()
    except Exception as e:
        print(f"System error: {e}")
        acc.stop()

if __name__ == "__main__":
    main()
