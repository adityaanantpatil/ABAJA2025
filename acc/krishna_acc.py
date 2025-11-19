#!/usr/bin/env python3
"""
BAJA SAE India 2025 - Adaptive Cruise Control (ACC) System
Based on working AEB code with advanced PID control for smooth throttle/brake transitions

Key Features:
- Maintains 25 km/h cruise speed when no target
- Distance-based speed control with tracked objects
- Smooth PID-controlled throttle/brake transitions
- 4-meter emergency brake distance
- Gradual throttle ramping for motor protection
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

class AdaptiveCruiseControl:
    def __init__(self, camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1"):
        """Initialize ACC system with PID control"""

        # === ACC CONTROL PARAMETERS ===
        self.target_cruise_speed = 25.0  # Target cruise speed in km/h
        self.current_speed = 0.0         # Current vehicle speed from GNSS
        self.target_speed = 0.0          # Target speed based on conditions

        # === DISTANCE CONTROL ===
        self.emergency_brake_distance = 8.0    # Emergency brake at 4m
        self.min_follow_distance = 12.0         # Minimum following distance 
        self.max_follow_distance = 15.0        # Maximum following distance
        self.safe_follow_time = 1.5            # Time gap in seconds

        # === PID CONTROLLER PARAMETERS ===
        # Tuned for smooth throttle/brake transitions
        self.pid_kp = 3.0    # Proportional gain
        self.pid_ki = 0.5    # Integral gain  
        self.pid_kd = 0.8    # Derivative gain

        self.pid_integral = 0.0
        self.pid_last_error = 0.0
        self.pid_output = 0.0

        # === THROTTLE/BRAKE CONTROL ===
        self.current_throttle = 0.0    # Current throttle (0-100)
        self.current_brake = 0.0       # Current brake (0-100)
        self.max_throttle = 100        # Max throttle for 25 km/h
        self.throttle_ramp_rate = 3.0  # Throttle change rate per cycle
        self.brake_ramp_rate = 5.0     # Brake change rate per cycle

        # === SYSTEM STATE ===
        self.is_running = True
        self.acc_active = False
        self.emergency_stop = False
        self.current_steering = 0x32   # Centered steering

        # === OBJECT TRACKING ===
        self.closest_object_distance = float('inf')
        self.target_object_distance = float('inf')
        self.tracked_objects = {}
        self.following_target = False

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
        log_filename = f"acc_log_{timestamp}.txt"
        self.log_file = open(log_filename, 'w')
        self.log_file.write("*** ADAPTIVE CRUISE CONTROL LOG ***\n")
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

    # === RADAR OBJECT TRACKING ===

    def radar_loop(self):
        """Continuous radar data reading with object tracking"""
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

                        # Only consider objects in front of vehicle (x > 0, y within lane)
                        if x_dist > 0 and abs(y_dist) < 3.0:  # 3m lane width tolerance
                            self.tracked_objects[obj_id] = {
                                'distance': distance,
                                'x_distance': x_dist,
                                'y_distance': y_dist,
                                'vx': parsed['vx'],
                                'vy': parsed['vy'],
                                'timestamp': time.time()
                            }

                # Update closest object distance
                current_time = time.time()

                # Clean up old objects (older than 2 seconds)
                self.tracked_objects = {
                    k: v for k, v in self.tracked_objects.items()
                    if current_time - v['timestamp'] < 2.0
                }

                # Find closest object in front
                if self.tracked_objects:
                    distances = [obj['distance'] for obj in self.tracked_objects.values()]
                    self.closest_object_distance = min(distances)

                    # Select target object (closest in front)
                    target_obj = min(self.tracked_objects.values(), key=lambda x: x['distance'])
                    self.target_object_distance = target_obj['distance']
                    self.following_target = True
                else:
                    self.closest_object_distance = float('inf')
                    self.target_object_distance = float('inf') 
                    self.following_target = False

            except Exception as e:
                if self.is_running:
                    self.log_message(f"Radar error: {e}")

            time.sleep(0.01)

    # === ADVANCED PID CONTROL WITH SMOOTH TRANSITIONS ===

    def calculate_target_speed(self):
        """Calculate target speed based on object distance and ACC logic"""

        if not self.acc_active:
            self.target_speed = 0.0
            return

        # Emergency brake zone (< 4m)
        if self.target_object_distance < self.emergency_brake_distance:
            self.target_speed = 0.0
            self.log_message(f"EMERGENCY ZONE: {self.target_object_distance:.1f}m - Target speed: 0 km/h")
            return

        # Following zone (4-15m) - distance-based speed control
        elif self.target_object_distance < self.max_follow_distance:
            # Calculate safe following speed based on distance
            distance_ratio = (self.target_object_distance - self.emergency_brake_distance) / \
                           (self.max_follow_distance - self.emergency_brake_distance)

            # Speed scales from 5 km/h at 4m to 25 km/h at 15m
            min_follow_speed = 5.0
            self.target_speed = min_follow_speed + (self.target_cruise_speed - min_follow_speed) * distance_ratio

            self.log_message(f"FOLLOWING: {self.target_object_distance:.1f}m - Target speed: {self.target_speed:.1f} km/h")

        # Free driving zone (> 15m) - cruise at 25 km/h  
        else:
            self.target_speed = self.target_cruise_speed
            if self.following_target:
                self.log_message(f"FREE DRIVING: {self.target_object_distance:.1f}m - Cruising at {self.target_speed:.1f} km/h")

    def apply_advanced_pid_control(self):
        """Advanced PID control with smooth throttle/brake transitions"""

        # Calculate speed error
        speed_error = self.target_speed - self.current_speed
        dt = self.control_dt

        # Update PID terms
        self.pid_integral += speed_error * dt
        self.pid_integral = max(-20, min(20, self.pid_integral))  # Anti-windup

        derivative = (speed_error - self.pid_last_error) / dt
        self.pid_last_error = speed_error

        # Calculate PID output
        self.pid_output = (
            self.pid_kp * speed_error + 
            self.pid_ki * self.pid_integral + 
            self.pid_kd * derivative
        )

        # Convert PID output to throttle/brake with smooth transitions
        self.smooth_throttle_brake_control()

    def smooth_throttle_brake_control(self):
        """Smooth throttle/brake control with proper transitions"""

        # Determine control action based on PID output
        if self.pid_output > 0.5:  # Acceleration needed
            target_throttle = min(self.max_throttle, max(0, int(self.pid_output * 8)))
            target_brake = 0

        elif self.pid_output < -0.5:  # Braking needed
            target_throttle = 0
            target_brake = min(100, max(0, int(abs(self.pid_output) * 10)))

        else:  # Small error - coast
            target_throttle = 0
            target_brake = 0

        # SMOOTH TRANSITIONS - KEY FEATURE

        # Throttle ramping (gradual increase/decrease)
        if target_throttle > self.current_throttle:
            # Gradual throttle increase
            self.current_throttle = min(target_throttle, 
                                      self.current_throttle + self.throttle_ramp_rate)
        elif target_throttle < self.current_throttle:
            # Gradual throttle decrease  
            self.current_throttle = max(target_throttle,
                                      self.current_throttle - self.throttle_ramp_rate)

        # Brake ramping (gradual application/release)
        if target_brake > self.current_brake:
            # Gradual brake application
            self.current_brake = min(target_brake,
                                   self.current_brake + self.brake_ramp_rate)
        elif target_brake < self.current_brake:
            # Gradual brake release
            self.current_brake = max(target_brake,
                                   self.current_brake - self.brake_ramp_rate)

        # CRITICAL: Ensure throttle is zero when braking
        if self.current_brake > 5:  # If any significant brake is applied
            self.current_throttle = 0

        # Send control command
        self.send_smooth_control_command()

    def send_smooth_control_command(self):
        """Send smooth CAN control command"""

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

        # Send GNSS speed to radar
        send_gnss_speed(self.current_speed)

        # Debug output
        if throttle_cmd > 0 or brake_cmd > 0:
            action = f"Throttle: {throttle_cmd}%" if throttle_cmd > 0 else f"Brake: {brake_cmd}%"
            self.log_message(f"Control: {action} | Speed: {self.current_speed:.1f}/{self.target_speed:.1f} km/h | Distance: {self.target_object_distance:.1f}m")

    # === MAIN CONTROL LOOP ===

    def control_loop(self):
        """Main ACC control loop with smooth PID control"""
        self.log_message("ACC control loop started")

        while self.is_running and not self.emergency_stop:
            current_time = time.time()
            dt = current_time - self.last_control_time

            if dt >= self.control_dt:  # 10Hz control loop
                self.last_control_time = current_time

                if self.acc_active:
                    # Calculate target speed based on conditions
                    self.calculate_target_speed()

                    # Apply advanced PID control
                    self.apply_advanced_pid_control()

                else:
                    # ACC inactive - gradual stop
                    self.target_speed = 0.0
                    if self.current_speed > 1.0:
                        self.apply_advanced_pid_control()
                    else:
                        self.current_throttle = 0
                        self.current_brake = 20  # Light parking brake
                        self.send_smooth_control_command()

            time.sleep(0.02)  # 50Hz loop for smooth control

    # === CAMERA DISPLAY ===

    def camera_loop(self):
        """Camera display loop with ACC status overlay"""
        self.log_message("Camera display started")

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.draw_acc_status_overlay(frame)
            cv2.imshow('Adaptive Cruise Control - Live View', frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.emergency_stop = True
                break
            elif key == ord('a'):  # Toggle ACC
                self.toggle_acc()
            elif key == ord(' '):  # Emergency brake
                self.emergency_brake()

    def draw_acc_status_overlay(self, frame):
        """Draw ACC status information on camera frame"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 250), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Status information
        y_offset = 35
        line_height = 25

        # ACC Status
        acc_color = (0, 255, 0) if self.acc_active else (0, 0, 255)
        acc_text = "ACTIVE" if self.acc_active else "INACTIVE"
        cv2.putText(frame, f"ACC: {acc_text}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, acc_color, 2)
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

        # Object detection
        if self.target_object_distance != float('inf'):
            dist_color = (0, 0, 255) if self.target_object_distance < 6.0 else (0, 255, 255)
            cv2.putText(frame, f"Target: {self.target_object_distance:.1f}m", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
        else:
            cv2.putText(frame, "No Target - Free Driving", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += line_height

        cv2.putText(frame, f"Tracked Objects: {len(self.tracked_objects)}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height

        # PID Debug
        cv2.putText(frame, f"PID Output: {self.pid_output:.2f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_offset += line_height

        # Controls
        cv2.putText(frame, "Controls: 'a' = Toggle ACC, 'q' = Quit, SPACE = E-Brake", 
                   (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # === SYSTEM CONTROL ===

    def toggle_acc(self):
        """Toggle ACC system on/off"""
        self.acc_active = not self.acc_active
        if self.acc_active:
            self.log_message("ACC ACTIVATED - Cruise control enabled")
            self.reset_pid_controller()
        else:
            self.log_message("ACC DEACTIVATED - Manual control")
            self.current_throttle = 0
            self.current_brake = 0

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
        """Start the ACC system"""
        self.log_message("Starting Adaptive Cruise Control System")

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
        print("\n" + "="*60)
        print("ADAPTIVE CRUISE CONTROL SYSTEM ACTIVE")
        print("="*60)
        print("Features:")
        print("• Maintains 25 km/h cruise speed when no target")
        print("• Distance-based speed control (4m brake, 6-15m follow)")
        print("• Smooth PID throttle/brake transitions")
        print("• Real-time GNSS speed feedback")
        print("• Radar-based object tracking")
        print("")
        print("Controls:")
        print("• 'a' key: Toggle ACC on/off")
        print("• 'q' key: Emergency stop and quit")
        print("• SPACE key: Emergency brake")
        print("="*60)

        # Wait for camera thread
        try:
            self.camera_thread.join()
        except KeyboardInterrupt:
            self.log_message("Keyboard interrupt received")

        self.stop()
        return True

    def stop(self):
        """Gracefully stop the system"""
        self.log_message("Stopping ACC System")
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

        self.log_message("ACC System stopped successfully")

def main():
    """Main function"""
    print("=== BAJA SAE India 2025 - Adaptive Cruise Control ===")
    print("\nBased on working AEB code with advanced features:")
    print("• Smooth PID control for throttle/brake transitions")
    print("• Distance-based speed control with tracked objects") 
    print("• Emergency brake at 4m, following control 4-15m")
    print("• 25 km/h cruise speed when target > 15m")
    print("• Real-time GNSS speed feedback")

    input("\nPress Enter to start the ACC system...")

    # Create and start ACC system
    acc = AdaptiveCruiseControl(camera_id=0, radar_channel=1, gnss_port="/dev/ttyTHS1")

    try:
        acc.start()
    except Exception as e:
        print(f"System error: {e}")
        acc.stop()

if __name__ == "__main__":
    main()
