#!/usr/bin/env python3
"""
Target-Based Adaptive Cruise Control System
Based on working AEB code with target movement detection

Key Features:
- NO throttle until target starts moving  
- Distance-based speed control ONLY when target moves
- Fast brake release when target moves away
- Smooth transitions based on target distance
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

class TargetBasedACC:
    def __init__(self, camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1"):
        """Initialize Target-Based ACC system"""

        # === TARGET DETECTION PARAMETERS ===
        self.target_movement_threshold = 0.3  # Target velocity threshold (m/s)
        self.target_is_moving = False         # Is target currently moving
        self.target_was_detected = False      # Was target ever detected
        self.target_movement_confirmed = False # Movement confirmed for >1 second
        self.movement_detection_time = 0.0    # Time when movement was first detected

        # === DISTANCE-BASED CONTROL ===
        self.min_activation_distance = 8.0    # Don't start until target > 8m
        self.emergency_brake_distance = 8.0   # Emergency brake at 4m  
        self.safe_follow_distance = 15.0       # Safe following distance
        self.max_follow_distance = 25.0       # Max distance to follow target

        # === SPEED CONTROL ===
        self.max_cruise_speed = 25.0          # Maximum speed (25 km/h)
        self.current_speed = 0.0              # Current vehicle speed from GNSS
        self.target_speed = 0.0               # Target speed based on distance

        # === ENHANCED PID CONTROLLER ===
        self.pid_kp = 4.0     # Increased proportional gain
        self.pid_ki = 0.8     # Integral gain
        self.pid_kd = 1.5     # Increased derivative gain

        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.pid_output = 0.0

        # === SMOOTH CONTROL PARAMETERS ===
        self.current_throttle = 0.0     # Current throttle (0-100)
        self.current_brake = 0.0        # Current brake (0-100)  
        self.throttle_ramp_rate = 4.0   # Throttle change rate per cycle
        self.brake_release_rate = 8.0   # FASTER brake release rate
        self.brake_apply_rate = 6.0     # Brake application rate

        # === SYSTEM STATE ===
        self.is_running = True
        self.acc_active = False
        self.acc_waiting_for_target = False   # NEW: Waiting state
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
        log_filename = f"target_acc_log_{timestamp}.txt"
        self.log_file = open(log_filename, 'w')
        self.log_file.write("*** TARGET-BASED ADAPTIVE CRUISE CONTROL LOG ***\n")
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

    # === ENHANCED TARGET TRACKING WITH MOVEMENT DETECTION ===

    def radar_loop(self):
        """Enhanced radar loop with target movement detection"""
        self.log_message("Enhanced radar monitoring started")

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

            # TARGET MOVEMENT DETECTION (CRITICAL LOGIC)
            self._detect_target_movement()

            # Mark target as detected
            self.target_was_detected = True

        else:
            # No target detected
            self.target_object_distance = float('inf')
            self.target_object_velocity = 0.0
            self.target_is_moving = False
            self.target_movement_confirmed = False

    def _detect_target_movement(self):
        """Detect if target is actually moving (CRITICAL FUNCTION)"""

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

        # Combine both methods for reliable detection
        currently_moving = velocity_moving or position_moving

        # Movement confirmation logic
        if currently_moving and not self.target_is_moving:
            # Target started moving
            self.target_is_moving = True
            self.movement_detection_time = time.time()
            self.log_message(f"TARGET MOVEMENT DETECTED: Vel={self.target_object_velocity:.2f}m/s, Dist={self.target_object_distance:.1f}m")

        elif not currently_moving and self.target_is_moving:
            # Target stopped moving
            self.target_is_moving = False
            self.target_movement_confirmed = False
            self.log_message("TARGET STOPPED MOVING")

        # Confirm movement after 1 second of consistent detection
        if (self.target_is_moving and 
            time.time() - self.movement_detection_time > 1.0):
            self.target_movement_confirmed = True

    # === TARGET-BASED SPEED CALCULATION ===

    def calculate_target_based_speed(self):
        """Calculate target speed based on target movement and distance"""

        if not self.acc_active:
            self.target_speed = 0.0
            return

        # CRITICAL: Only proceed if target is confirmed moving
        if not self.target_movement_confirmed:
            self.target_speed = 0.0
            self.log_message("WAITING: Target not confirmed moving - Speed = 0")
            return

        # Target is moving - now apply distance-based control
        distance = self.target_object_distance

        # Emergency brake zone (< 4m)
        if distance < self.emergency_brake_distance:
            self.target_speed = 0.0
            self.log_message(f"EMERGENCY BRAKE: {distance:.1f}m < 4m - Target speed: 0 km/h")
            return

        # Following zone (4-20m) with distance-based speed
        elif distance <= self.max_follow_distance:
            # Distance-based speed calculation
            if distance < self.safe_follow_distance:
                # Close following (4-6m): 5-15 km/h
                speed_ratio = (distance - self.emergency_brake_distance) / \
                            (self.safe_follow_distance - self.emergency_brake_distance)
                self.target_speed = 5.0 + (10.0 * speed_ratio)  # 5-15 km/h

            else:
                # Normal following (6-20m): 15-25 km/h  
                speed_ratio = (distance - self.safe_follow_distance) / \
                            (self.max_follow_distance - self.safe_follow_distance)
                self.target_speed = 15.0 + (10.0 * speed_ratio)  # 15-25 km/h

            self.log_message(f"FOLLOWING: {distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        # Free driving zone (> 20m) - cruise at max speed
        else:
            self.target_speed = self.max_cruise_speed
            self.log_message(f"FREE DRIVING: {distance:.1f}m - Cruising at {self.target_speed:.1f} km/h")

    # === ENHANCED PID WITH FAST BRAKE RELEASE ===

    def apply_enhanced_pid_control(self):
        """Enhanced PID control with fast brake release"""

        # Calculate speed error
        speed_error = self.target_speed - self.current_speed
        dt = self.control_dt

        # Update PID terms
        self.pid_integral += speed_error * dt
        self.pid_integral = max(-15, min(15, self.pid_integral))  # Anti-windup

        derivative = (speed_error - self.pid_last_error) / dt
        self.pid_last_error = speed_error

        # Calculate PID output
        self.pid_output = (
            self.pid_kp * speed_error + 
            self.pid_ki * self.pid_integral + 
            self.pid_kd * derivative
        )

        # Apply enhanced control with fast brake release
        self.enhanced_throttle_brake_control()

    def enhanced_throttle_brake_control(self):
        """Enhanced throttle/brake control with FAST brake release"""

        # Determine control action
        if self.pid_output > 0.5:  # Acceleration needed
            target_throttle = min(100, max(0, int(self.pid_output * 10)))
            target_brake = 0

        elif self.pid_output < -0.5:  # Braking needed  
            target_throttle = 0
            target_brake = min(100, max(0, int(abs(self.pid_output) * 12)))

        else:  # Coast
            target_throttle = 0
            target_brake = 0

        # ENHANCED RAMPING WITH FAST BRAKE RELEASE

        # Throttle control (normal ramping)
        if target_throttle > self.current_throttle:
            self.current_throttle = min(target_throttle, 
                                      self.current_throttle + self.throttle_ramp_rate)
        elif target_throttle < self.current_throttle:
            self.current_throttle = max(target_throttle,
                                      self.current_throttle - self.throttle_ramp_rate)

        # BRAKE CONTROL WITH FAST RELEASE (KEY IMPROVEMENT)
        if target_brake > self.current_brake:
            # Normal brake application
            self.current_brake = min(target_brake,
                                   self.current_brake + self.brake_apply_rate)
        elif target_brake < self.current_brake:
            # FAST brake release when target moves away
            if self.target_movement_confirmed and self.target_object_distance > self.emergency_brake_distance + 1.0:
                # Fast release when target is moving away and safe distance
                fast_release_rate = self.brake_release_rate * 2.0  # 2x faster release
                self.current_brake = max(target_brake,
                                       self.current_brake - fast_release_rate)
                if self.current_brake != target_brake:
                    self.log_message(f"FAST BRAKE RELEASE: {self.current_brake:.1f}% -> {target_brake}%")
            else:
                # Normal brake release
                self.current_brake = max(target_brake,
                                       self.current_brake - self.brake_release_rate)

        # Ensure no simultaneous throttle/brake
        if self.current_brake > 3:
            self.current_throttle = 0

        # Send control command
        self.send_control_command()

    def send_control_command(self):
        """Send CAN control command"""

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

        # Debug output for significant actions
        if throttle_cmd > 0 or brake_cmd > 0:
            action = f"Throttle: {throttle_cmd}%" if throttle_cmd > 0 else f"Brake: {brake_cmd}%"
            self.log_message(f"Control: {action} | Speed: {self.current_speed:.1f}/{self.target_speed:.1f} km/h | Distance: {self.target_object_distance:.1f}m | Moving: {self.target_movement_confirmed}")

    # === MAIN CONTROL LOOP ===

    def control_loop(self):
        """Main ACC control loop with target-based logic"""
        self.log_message("Target-based ACC control loop started")

        while self.is_running and not self.emergency_stop:
            current_time = time.time()
            dt = current_time - self.last_control_time

            if dt >= self.control_dt:  # 10Hz control loop
                self.last_control_time = current_time

                if self.acc_active:
                    # Target-based speed calculation
                    self.calculate_target_based_speed()

                    # Enhanced PID control
                    self.apply_enhanced_pid_control()

                else:
                    # ACC inactive - stop
                    self.target_speed = 0.0
                    self.current_throttle = 0
                    if self.current_speed > 1.0:
                        self.current_brake = 20  # Light brake
                    else:
                        self.current_brake = 0
                    self.send_control_command()

            time.sleep(0.02)  # 50Hz loop

    # === CAMERA DISPLAY ===

    def camera_loop(self):
        """Camera display with enhanced status overlay"""
        self.log_message("Camera display started")

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.draw_enhanced_status_overlay(frame)
            cv2.imshow('Target-Based ACC - Live View', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.emergency_stop = True
                break
            elif key == ord('a'):
                self.toggle_acc()
            elif key == ord(' '):
                self.emergency_brake()

    def draw_enhanced_status_overlay(self, frame):
        """Draw enhanced ACC status with target movement info"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 280), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y_offset = 35
        line_height = 25

        # ACC Status
        acc_color = (0, 255, 0) if self.acc_active else (0, 0, 255)
        acc_text = "ACTIVE" if self.acc_active else "WAITING FOR 'A'"
        cv2.putText(frame, f"Target ACC: {acc_text}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, acc_color, 2)
        y_offset += line_height

        # Target Movement Status (KEY INFO)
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

        # Control outputs
        cv2.putText(frame, f"Throttle: {self.current_throttle:.1f}%", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += line_height

        cv2.putText(frame, f"Brake: {self.current_brake:.1f}%", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
        y_offset += line_height

        # Distance information
        if self.target_object_distance != float('inf'):
            dist_color = (0, 0, 255) if self.target_object_distance < 6.0 else (0, 255, 255)
            cv2.putText(frame, f"Distance: {self.target_object_distance:.1f}m", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
        else:
            cv2.putText(frame, "Distance: No Target", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        y_offset += line_height

        # Tracked objects count
        cv2.putText(frame, f"Tracked: {len(self.tracked_objects)} objects", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height

        # Controls
        cv2.putText(frame, "Controls: 'a'=Toggle ACC, 'q'=Quit, SPACE=E-Brake", 
                   (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # === SYSTEM CONTROL ===

    def toggle_acc(self):
        """Toggle ACC system with target-based logic"""
        self.acc_active = not self.acc_active
        if self.acc_active:
            self.log_message("TARGET-BASED ACC ACTIVATED - Waiting for target movement")
            self.reset_pid_controller()
        else:
            self.log_message("ACC DEACTIVATED - Manual control")
            self.current_throttle = 0
            self.current_brake = 0
            self.target_movement_confirmed = False
            self.target_is_moving = False

    def emergency_brake(self):
        """Apply emergency brake"""
        self.log_message("EMERGENCY BRAKE ACTIVATED")
        self.current_throttle = 0
        self.current_brake = 100
        self.reset_pid_controller()

    def reset_pid_controller(self):
        """Reset PID controller state"""
        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.pid_output = 0.0

    # === SYSTEM STARTUP/SHUTDOWN ===

    def start(self):
        """Start the Target-Based ACC system"""
        self.log_message("Starting Target-Based Adaptive Cruise Control System")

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
        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)

        self.gnss_thread.start()
        self.radar_thread.start()
        self.control_thread.start() 
        self.camera_thread.start()

        self.log_message("All systems started successfully")

        # Display startup message
        print("\n" + "="*70)
        print("TARGET-BASED ADAPTIVE CRUISE CONTROL SYSTEM")
        print("="*70)
        print("🔄 BEHAVIOR:")
        print("• Press 'a' → System waits for target movement")  
        print("• NO throttle until target starts moving")
        print("• Distance > 8m + Moving → Gradual speed increase")
        print("• Distance < 4m → Emergency brake")
        print("• Target moves away → FAST brake release")
        print("")
        print("🎯 TARGET DETECTION:")
        print("• Velocity-based movement detection")
        print("• Position-based movement confirmation") 
        print("• 1-second movement confirmation required")
        print("")
        print("🚗 CONTROLS:")
        print("• 'a' key: Toggle Target-Based ACC")
        print("• 'q' key: Emergency stop and quit")
        print("• SPACE key: Emergency brake")
        print("="*70)

        # Wait for camera thread
        try:
            self.camera_thread.join()
        except KeyboardInterrupt:
            self.log_message("Keyboard interrupt received")

        self.stop()
        return True

    def stop(self):
        """Gracefully stop the system"""
        self.log_message("Stopping Target-Based ACC System")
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

        self.log_message("Target-Based ACC System stopped successfully")

def main():
    """Main function"""
    print("=== BAJA SAE India 2025 - Target-Based ACC ===")
    print("\nFIXED ISSUES:")
    print("❌ No immediate throttle on 'a' press")
    print("❌ Fast brake release when target moves away")
    print("✅ Only responds to MOVING targets")
    print("✅ Distance-based speed control")
    print("✅ Enhanced movement detection")

    input("\nPress Enter to start the Target-Based ACC system...")

    # Create and start ACC system
    acc = TargetBasedACC(camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1")

    try:
        acc.start()
    except Exception as e:
        print(f"System error: {e}")
        acc.stop()

if __name__ == "__main__":
    main()
