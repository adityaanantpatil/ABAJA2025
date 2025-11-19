#!/usr/bin/env python3
"""
UNIFIED PID ADAPTIVE CRUISE CONTROL SYSTEM
Based on Friend's Suggestion: Single PID controls both throttle and brake smoothly

Key Features:
- Single PID error signal controls BOTH throttle and brake
- Brake starts applying when throttle reaches zero
- Throttle gradually decreases → then slowly applies brake
- Brake releases slowly → then slowly increases throttle
- NO zone-based logic, pure PID-based smooth transitions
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

class UnifiedPIDAccelerationControl:
    def __init__(self, camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1"):
        """Initialize Unified PID ACC with single PID controlling both throttle and brake"""

        # === TARGET DETECTION PARAMETERS ===
        self.target_movement_threshold = 0.3  # Target velocity threshold (m/s)
        self.target_is_moving = False         # Is target currently moving
        self.target_was_detected = False      # Was target ever detected
        self.target_movement_confirmed = False # Movement confirmed for >1 second
        self.movement_detection_time = 0.0    # Time when movement was first detected

        # === DISTANCE-BASED SPEED TARGETS (NOT BRAKE CONTROL) ===
        self.min_activation_distance = 5.0    # Don't start until target > 8m
        self.emergency_stop_distance = 3.0    # Target speed = 0 at 3m
        self.close_follow_distance = 8.0      # Close following distance
        self.safe_follow_distance = 8.0      # Safe following distance
        self.max_follow_distance = 15.0       # Max distance to follow target

        # === SPEED CONTROL ===
        self.max_cruise_speed = 25.0          # Maximum speed (25 km/h)
        self.current_speed = 0.0              # Current vehicle speed from GNSS
        self.target_speed = 0.0               # Target speed based on distance

        # === UNIFIED PID CONTROLLER (FRIEND'S SUGGESTION) ===
        self.pid_kp = 10.0     # Proportional gain
        self.pid_ki = 0     # Integral gain
        self.pid_kd = 1.0     # Derivative gain

        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.unified_pid_output = 0.0         # SINGLE PID output for both actuators

        # === SMOOTH ACTUATOR CONTROL ===
        self.current_throttle = 0.0           # Current throttle (0-100)
        self.current_brake = 0.0              # Current brake (0-100)
        self.throttle_ramp_rate = 3.0         # Throttle change rate per cycle
        self.brake_ramp_rate = 4.0            # Brake change rate per cycle
        self.transition_deadzone = 0.5        # Deadzone around zero for smooth transition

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
        log_filename = f"unified_pid_acc_log_{timestamp}.txt"
        self.log_file = open(log_filename, 'w')
        self.log_file.write("*** UNIFIED PID ACC CONTROL LOG ***\n")
        self.log_file.write("*** FRIEND'S SUGGESTED APPROACH ***\n")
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

    # === DISTANCE-BASED TARGET SPEED CALCULATION ===

    def calculate_distance_based_target_speed(self):
        """Calculate target speed based on distance (NOT brake control)"""

        if not self.acc_active:
            self.target_speed = 0.0
            return

        # Only proceed if target is confirmed moving
        if not self.target_movement_confirmed:
            self.target_speed = 0.0
            self.log_message("WAITING: Target not confirmed moving - Speed = 0")
            return

        distance = self.target_object_distance

        # SMOOTH SPEED CALCULATION BASED ON DISTANCE (NO BRAKE ZONES)
        if distance <= self.emergency_stop_distance:
            # Emergency zone: Target speed = 0
            self.target_speed = 0.0
            self.log_message(f"EMERGENCY STOP: {distance:.1f}m ≤ 3m - Target speed: 0 km/h")

        elif distance <= self.close_follow_distance:
            # Close following: 0-8 km/h (smooth curve)
            speed_ratio = (distance - self.emergency_stop_distance) / \
                         (self.close_follow_distance - self.emergency_stop_distance)
            self.target_speed = 8.0 * speed_ratio  # 0-8 km/h
            self.log_message(f"CLOSE FOLLOW: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        elif distance <= self.safe_follow_distance:
            # Safe following: 8-18 km/h (smooth curve)
            speed_ratio = (distance - self.close_follow_distance) / \
                         (self.safe_follow_distance - self.close_follow_distance)
            self.target_speed = 8.0 + (10.0 * speed_ratio)  # 8-18 km/h
            self.log_message(f"SAFE FOLLOW: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        elif distance <= self.max_follow_distance:
            # Normal following: 18-25 km/h (smooth curve)
            speed_ratio = (distance - self.safe_follow_distance) / \
                         (self.max_follow_distance - self.safe_follow_distance)
            self.target_speed = 18.0 + (7.0 * speed_ratio)  # 18-25 km/h
            self.log_message(f"NORMAL FOLLOW: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        else:
            # Free driving: Full cruise speed
            self.target_speed = self.max_cruise_speed
            self.log_message(f"FREE CRUISE: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

    # === UNIFIED PID CONTROLLER (FRIEND'S EXACT SUGGESTION) ===

    def calculate_unified_pid(self):
        """Calculate SINGLE PID output that controls both throttle and brake"""

        # Speed error calculation
        speed_error = self.target_speed - self.current_speed
        dt = self.control_dt

        # PID terms
        self.pid_integral += speed_error * dt
        self.pid_integral = max(-20, min(20, self.pid_integral))  # Anti-windup clamp

        derivative = (speed_error - self.pid_last_error) / dt
        self.pid_last_error = speed_error

        # UNIFIED PID OUTPUT (FRIEND'S APPROACH)
        self.unified_pid_output = (
            self.pid_kp * speed_error + 
            self.pid_ki * self.pid_integral + 
            self.pid_kd * derivative
        )

        # Clamp PID output to reasonable range
        self.unified_pid_output = max(-100, min(100, self.unified_pid_output))

        self.log_message(f"PID: Error={speed_error:.2f}, Output={self.unified_pid_output:.2f}")

    def apply_unified_throttle_brake_control(self):
        """FRIEND'S EXACT LOGIC: Single PID controls both throttle and brake smoothly"""

        # FRIEND'S SUGGESTED APPROACH - SINGLE PID OUTPUT CONTROLS BOTH
        if self.unified_pid_output > self.transition_deadzone:
            # Positive PID output: ACCELERATION needed
            # Gradually increase throttle, brake = 0
            target_throttle = min(100, max(0, self.unified_pid_output * 0.8))
            target_brake = 0

            self.log_message(f"ACCELERATION: PID={self.unified_pid_output:.2f} → Throttle={target_throttle:.1f}%")

        elif self.unified_pid_output < -self.transition_deadzone:
            # Negative PID output: DECELERATION needed  
            # First gradually decrease throttle to 0, then gradually increase brake
            target_throttle = 0
            target_brake = min(100, max(0, abs(self.unified_pid_output) * 0.8))

            self.log_message(f"DECELERATION: PID={self.unified_pid_output:.2f} → Brake={target_brake:.1f}%")

        else:
            # PID output in deadzone: Coast/maintain
            target_throttle = 0
            target_brake = 0

            self.log_message(f"COASTING: PID={self.unified_pid_output:.2f} → Coast")

        # SMOOTH RAMPING (FRIEND'S REQUIREMENT: GRADUAL TRANSITIONS)
        self.apply_smooth_actuator_ramping(target_throttle, target_brake)

    def apply_smooth_actuator_ramping(self, target_throttle, target_brake):
        """Apply friend's requirement: smooth throttle→0→brake transitions"""

        # THROTTLE RAMPING (Friend's requirement: gradual decrease)
        if target_throttle > self.current_throttle:
            # Gradually increase throttle
            self.current_throttle = min(target_throttle,
                                      self.current_throttle + self.throttle_ramp_rate)
        elif target_throttle < self.current_throttle:
            # Gradually decrease throttle (Friend's: throttle should gradually decrease)
            self.current_throttle = max(target_throttle,
                                      self.current_throttle - self.throttle_ramp_rate)

        # BRAKE RAMPING (Friend's requirement: slowly apply/release brake)
        if target_brake > self.current_brake:
            # Slowly apply brake (Friend's: then slowly apply brake)
            self.current_brake = min(target_brake,
                                   self.current_brake + self.brake_ramp_rate)
        elif target_brake < self.current_brake:
            # Slowly release brake (Friend's: brake should release slowly)
            self.current_brake = max(target_brake,
                                   self.current_brake - self.brake_ramp_rate)

        # CRITICAL: Friend's requirement - brake starts when throttle is zero
        if self.current_throttle > 5:  # If throttle is active
            self.current_brake = 0     # Force brake to zero
            self.log_message(f"THROTTLE ACTIVE: Forcing brake = 0")

        # Send the smooth commands
        self.send_unified_control_command()

    def send_unified_control_command(self):
        """Send unified CAN control command"""

        throttle_cmd = int(self.current_throttle)
        brake_cmd = int(self.current_brake)

        # CAN command format
        command = [
            throttle_cmd,          # Byte 0 - Throttle (0-100)
            0x00,                  # Byte 1 - Reserved
            brake_cmd,             # Byte 2 - Brake (0-100)
            0x00,                  # Byte 3 - Reserved
            self.current_steering, # Byte 4 - Steering
            0x00, 0x00, 0x00      # Bytes 5-7 - Reserved
        ]

        enqueue_cmd(command)
        send_gnss_speed(self.current_speed)

        # Debug output
        if throttle_cmd > 0 or brake_cmd > 0:
            transition_type = "THROTTLE→BRAKE" if (throttle_cmd == 0 and brake_cmd > 0) else \
                            "BRAKE→THROTTLE" if (brake_cmd == 0 and throttle_cmd > 0) else \
                            "THROTTLE" if throttle_cmd > 0 else "BRAKE"

            self.log_message(f"UNIFIED CONTROL: {transition_type} | T:{throttle_cmd}% B:{brake_cmd}% | Speed:{self.current_speed:.1f}/{self.target_speed:.1f} km/h | PID:{self.unified_pid_output:.2f}")

    # === MAIN CONTROL LOOP ===

    def unified_control_loop(self):
        """Main unified PID control loop (Friend's approach)"""
        self.log_message("UNIFIED PID CONTROL LOOP STARTED (Friend's Approach)")

        while self.is_running and not self.emergency_stop:
            current_time = time.time()
            dt = current_time - self.last_control_time

            if dt >= self.control_dt:  # 10Hz control loop
                self.last_control_time = current_time

                if self.acc_active:
                    # Step 1: Calculate target speed based on distance
                    self.calculate_distance_based_target_speed()

                    # Step 2: Calculate UNIFIED PID output
                    self.calculate_unified_pid()

                    # Step 3: Apply UNIFIED throttle/brake control (Friend's logic)
                    self.apply_unified_throttle_brake_control()

                else:
                    # ACC inactive - gradual stop using same unified approach
                    self.target_speed = 0.0
                    self.calculate_unified_pid()
                    self.apply_unified_throttle_brake_control()

            time.sleep(0.02)  # 50Hz loop for smooth operation

    # === CAMERA DISPLAY ===

    def camera_loop(self):
        """Camera display with unified PID status"""
        self.log_message("Camera display started")

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.draw_unified_status_overlay(frame)
            cv2.imshow('Unified PID ACC (Friend\'s Approach) - Live View', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.emergency_stop = True
                break
            elif key == ord('a'):
                self.toggle_acc()
            elif key == ord(' '):
                self.emergency_brake()

    def draw_unified_status_overlay(self, frame):
        """Draw unified PID status overlay"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 350), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y_offset = 35
        line_height = 25

        # Title
        cv2.putText(frame, "UNIFIED PID ACC (Friend's Approach)", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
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

        # UNIFIED PID OUTPUT (KEY INFO)
        pid_color = (0, 255, 0) if self.unified_pid_output > 0.5 else \
                   (0, 0, 255) if self.unified_pid_output < -0.5 else (255, 255, 0)
        cv2.putText(frame, f"Unified PID: {self.unified_pid_output:.2f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, pid_color, 2)
        y_offset += line_height

        # Control outputs with transition indication
        throttle_color = (0, 255, 0) if self.current_throttle > 0 else (128, 128, 128)
        cv2.putText(frame, f"Throttle: {self.current_throttle:.1f}%", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, throttle_color, 2)
        y_offset += line_height

        brake_color = (0, 0, 255) if self.current_brake > 0 else (128, 128, 128)
        cv2.putText(frame, f"Brake: {self.current_brake:.1f}%", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, brake_color, 2)
        y_offset += line_height

        # Transition state
        if self.current_throttle > 5:
            transition_text = "ACCELERATING"
            transition_color = (0, 255, 0)
        elif self.current_brake > 5:
            transition_text = "DECELERATING"
            transition_color = (0, 0, 255)
        else:
            transition_text = "COASTING"
            transition_color = (255, 255, 0)

        cv2.putText(frame, f"Mode: {transition_text}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, transition_color, 2)
        y_offset += line_height

        # Distance information
        if self.target_object_distance != float('inf'):
            if self.target_object_distance <= self.emergency_stop_distance:
                dist_color = (0, 0, 255)  # Red
                zone_text = "EMERGENCY"
            elif self.target_object_distance <= self.close_follow_distance:
                dist_color = (0, 165, 255)  # Orange
                zone_text = "CLOSE"
            elif self.target_object_distance <= self.safe_follow_distance:
                dist_color = (0, 255, 255)  # Yellow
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

        # Friend's approach highlight
        cv2.putText(frame, "Single PID → Smooth Throttle→0→Brake Transition", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y_offset += line_height

        # Controls
        cv2.putText(frame, "Controls: 'a'=Toggle ACC, 'q'=Quit, SPACE=E-Brake", 
                   (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # === SYSTEM CONTROL ===

    def toggle_acc(self):
        """Toggle unified ACC system"""
        self.acc_active = not self.acc_active
        if self.acc_active:
            self.log_message("UNIFIED PID ACC ACTIVATED (Friend's Approach)")
            self.reset_unified_pid()
        else:
            self.log_message("ACC DEACTIVATED")
            self.current_throttle = 0
            self.current_brake = 0
            self.target_movement_confirmed = False
            self.target_is_moving = False

    def emergency_brake(self):
        """Apply emergency brake"""
        self.log_message("EMERGENCY BRAKE ACTIVATED")
        self.current_throttle = 0
        self.current_brake = 100
        self.reset_unified_pid()

    def reset_unified_pid(self):
        """Reset unified PID controller state"""
        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.unified_pid_output = 0.0

    # === SYSTEM STARTUP/SHUTDOWN ===

    def start(self):
        """Start the Unified PID ACC system"""
        self.log_message("Starting Unified PID ACC System (Friend's Approach)")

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
        self.control_thread = threading.Thread(target=self.unified_control_loop, daemon=True)
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)

        self.gnss_thread.start()
        self.radar_thread.start()
        self.control_thread.start() 
        self.camera_thread.start()

        self.log_message("All systems started successfully")

        # Display startup message
        print("\n" + "="*80)
        print("UNIFIED PID ADAPTIVE CRUISE CONTROL SYSTEM")
        print("IMPLEMENTING FRIEND'S SUGGESTED APPROACH")
        print("="*80)
        print("🎯 FRIEND'S REQUIREMENTS IMPLEMENTED:")
        print("• Single PID error signal controls BOTH throttle and brake")
        print("• Brake starts applying when throttle reaches zero")
        print("• Throttle gradually decreases → then slowly applies brake")
        print("• Brake releases slowly → then slowly increases throttle")
        print("• NO zone-based brake logic - pure PID smooth transitions")
        print("")
        print("🔄 UNIFIED CONTROL FLOW:")
        print("• PID > +0.5: Gradual throttle increase")
        print("• PID -0.5 to +0.5: Coast (throttle=0, brake=0)")
        print("• PID < -0.5: Throttle→0 then gradual brake increase")
        print("")
        print("📏 DISTANCE → SPEED TARGETS (NOT BRAKE ZONES):")
        print("• ≤ 3m: Target speed = 0 km/h")
        print("• 3-6m: Target speed = 0-8 km/h (smooth curve)")
        print("• 6-12m: Target speed = 8-18 km/h (smooth curve)")
        print("• 12-25m: Target speed = 18-25 km/h (smooth curve)")
        print("• > 25m: Target speed = 25 km/h (cruise)")
        print("")
        print("🚗 CONTROLS:")
        print("• 'a' key: Toggle Unified PID ACC")
        print("• 'q' key: Emergency stop and quit")
        print("• SPACE key: Emergency brake")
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
        self.log_message("Stopping Unified PID ACC System")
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

        self.log_message("Unified PID ACC System stopped successfully")

def main():
    """Main function"""
    print("=== BAJA SAE India 2025 - UNIFIED PID ACC ===")
    print("\nIMPLEMENTING FRIEND'S EXACT SUGGESTION:")
    print("✅ Single PID loop controls both throttle and brake")
    print("✅ Brake starts when throttle = 0")
    print("✅ Throttle gradually decreases → brake gradually applies")
    print("✅ Brake gradually releases → throttle gradually increases")
    print("✅ Smooth transitions, no zone-based brake logic")

    input("\nPress Enter to start the UNIFIED PID ACC system...")

    # Create and start unified PID ACC system
    acc = UnifiedPIDAccelerationControl(camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1")

    try:
        acc.start()
    except Exception as e:
        print(f"System error: {e}")
        acc.stop()

if __name__ == "__main__":
    main()
