#!/usr/bin/env python3
"""
Adaptive Cruise Control Script for BAJA SAEINDIA 2025
- Maintains 1-second time gap with target vehicle ahead
- Detection of target vehicle starting movement
- Adapts to target speed profile (acceleration/deceleration)
- Handles target vehicle cut-out scenarios
- Live camera display with status information
"""

import datetime
import threading
import time

import cv2
import numpy as np

import radar

# Import from existing modules
from can_communication import enqueue_cmd, send_gnss_speed


class AdaptiveCruiseControl:
    def __init__(self, camera_id=0, radar_channel=1):
        # Vehicle control parameters
        self.target_time_gap = 1.0  # 1-second time gap as per requirements
        self.current_acceleration = 0
        self.current_brake = 0
        self.current_steering = 0x32  # Centered steering (50 in decimal)
        self.current_speed = 0.0  # km/h
        self.target_speed = 0.0  # km/h

        # Target vehicle parameters
        self.target_vehicle_detected = False
        self.target_vehicle_distance = float("inf")  # meters
        self.target_vehicle_speed = 0.0  # km/h (estimated)
        self.target_vehicle_last_pos = None
        self.target_vehicle_last_time = None
        self.target_lost_time = None

        # ACC states
        self.acc_states = {
            "STANDBY": 0,
            "FOLLOWING": 1,
            "TARGET_LOST": 2,
            "CONSTANT_SPEED": 3,
        }
        self.current_acc_state = self.acc_states["STANDBY"]

        # Safety parameters
        self.min_following_distance = 2.0  # meters, absolute minimum
        self.emergency_brake_distance = 5.0  # meters
        self.is_braking = False
        self.is_running = True
        self.emergency_stop = False

        # Object detection
        self.closest_object_distance = float("inf")
        self.tracked_objects = {}

        # Camera setup
        self.camera_id = camera_id
        self.cap = None

        # Radar setup
        self.radar_channel = radar_channel
        self.radar_ch = None

        # Threading
        self.radar_thread = None
        self.control_thread = None
        self.camera_thread = None

        # Timing
        self.last_state_change = time.time()
        self.control_loop_interval = 0.1  # 10Hz control loop

        # Speed control parameters
        self.default_speed = 25.0  # km/h, when no target
        self.max_accel = 25  # Maximum acceleration percentage
        self.max_brake = 70  # Maximum braking percentage for smooth braking
        self.accel_gain = 2.0  # Acceleration gain
        self.brake_gain = 3.0  # Braking gain

        # PID controller parameters for distance control
        self.kp_distance = 5.0
        self.ki_distance = 0.1
        self.kd_distance = 1.0
        self.distance_error_sum = 0.0
        self.last_distance_error = 0.0

        # Logging
        self.log_file = None
        self.setup_logging()

    def setup_logging(self):
        """Setup logging for the autonomous driving session"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"acc_log_{timestamp}.txt"
        self.log_file = open(log_filename, "w")
        self.log_file.write("*** ADAPTIVE CRUISE CONTROL LOG ***\n")
        self.log_file.write(f"*** START TIME: {datetime.datetime.now()} ***\n")
        self.log_file.write("-" * 50 + "\n")
        self.log_file.flush()
        print(f"Logging to: {log_filename}")

    def log_message(self, message):
        """Log message with timestamp"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        log_entry = f"{timestamp}: {message}"
        self.log_file.write(log_entry + "\n")
        self.log_file.flush()
        print(log_entry)

    def setup_camera(self):
        """Initialize camera"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            self.log_message("ERROR: Could not open camera")
            return False

        # Set camera properties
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

    def radar_loop(self):
        """Continuous radar data reading in separate thread"""
        self.log_message("Radar monitoring started")

        while self.is_running:
            try:
                frame = self.radar_ch.read(timeout=100)  # 100ms timeout

                # Parse tracked objects (0x710-0x71F)
                if 0x710 <= frame.id <= 0x71F:
                    parsed = radar.parse_tracked_object(frame.data)
                    if parsed:
                        obj_id = parsed["tracking_id"]
                        distance = np.sqrt(
                            parsed["x_distance"] ** 2 + parsed["y_distance"] ** 2
                        )

                        # Determine if the object is in our lane (y distance close to 0)
                        in_lane = abs(parsed["y_distance"]) < 1.5  # meters

                        # Update tracked objects
                        now = time.time()
                        if obj_id in self.tracked_objects:
                            # Estimate speed based on position change
                            old_pos = self.tracked_objects[obj_id]["x_distance"]
                            old_time = self.tracked_objects[obj_id]["timestamp"]
                            dt = now - old_time
                            if dt > 0:
                                # m/s to km/h
                                est_speed = (
                                    abs((parsed["x_distance"] - old_pos) / dt) * 3.6
                                )
                            else:
                                est_speed = 0
                        else:
                            est_speed = 0

                        self.tracked_objects[obj_id] = {
                            "distance": distance,
                            "x_distance": parsed["x_distance"],
                            "y_distance": parsed["y_distance"],
                            "vx": parsed["vx"],
                            "vy": parsed["vy"],
                            "estimated_speed": est_speed,
                            "in_lane": in_lane,
                            "timestamp": now,
                        }

                        # Update target vehicle info
                        self._update_target_vehicle()

                # Clean up old objects (older than 2 seconds)
                current_time = time.time()
                self.tracked_objects = {
                    k: v
                    for k, v in self.tracked_objects.items()
                    if current_time - v["timestamp"] < 2.0
                }

                # Update closest object distance (for emergency braking)
                if self.tracked_objects:
                    self.closest_object_distance = min(
                        [
                            obj["distance"]
                            for obj in self.tracked_objects.values()
                            if obj["in_lane"]
                        ]
                        or [float("inf")]
                    )
                else:
                    self.closest_object_distance = float("inf")

            except Exception as e:
                if self.is_running:  # Only log if we're still supposed to be running
                    self.log_message(f"Radar read error: {e}")
                time.sleep(0.01)

    def _update_target_vehicle(self):
        """Update target vehicle information based on tracked objects"""
        # Find objects that could be the target vehicle (in lane and ahead)
        ahead_objects = [
            (obj_id, obj)
            for obj_id, obj in self.tracked_objects.items()
            if obj["in_lane"] and obj["x_distance"] > 0
        ]

        if not ahead_objects:
            # No objects ahead in lane
            if self.target_vehicle_detected:
                # Target was previously detected but now lost
                self.log_message("Target vehicle lost")
                self.target_vehicle_detected = False
                self.target_lost_time = time.time()
                if self.current_acc_state == self.acc_states["FOLLOWING"]:
                    self.set_acc_state("TARGET_LOST")
            return

        # Sort by distance (closest first)
        ahead_objects.sort(key=lambda x: x[1]["distance"])
        closest_id, closest_obj = ahead_objects[0]

        # Update target vehicle information
        self.target_vehicle_detected = True
        self.target_vehicle_distance = closest_obj["distance"]

        # If we had position data from before, calculate target speed
        now = time.time()
        if (
            self.target_vehicle_last_pos is not None
            and self.target_vehicle_last_time is not None
        ):
            dt = now - self.target_vehicle_last_time
            if dt > 0:
                dx = self.target_vehicle_last_pos - closest_obj["x_distance"]
                self.target_vehicle_speed = abs(dx / dt) * 3.6  # m/s to km/h

        # Store current position and time for next calculation
        self.target_vehicle_last_pos = closest_obj["x_distance"]
        self.target_vehicle_last_time = now

        # Update ACC state if needed
        if self.current_acc_state != self.acc_states["FOLLOWING"]:
            self.set_acc_state("FOLLOWING")

    def set_acc_state(self, state_name):
        """Change the ACC state"""
        if (
            state_name in self.acc_states
            and self.acc_states[state_name] != self.current_acc_state
        ):
            self.current_acc_state = self.acc_states[state_name]
            self.last_state_change = time.time()
            self.log_message(f"ACC State changed to: {state_name}")

            # Reset control parameters on state change
            self.distance_error_sum = 0.0
            self.last_distance_error = 0.0

            # Set target speed based on new state
            if state_name == "FOLLOWING":
                # Will be calculated dynamically based on time gap
                pass
            elif state_name == "TARGET_LOST" or state_name == "CONSTANT_SPEED":
                # Use default speed when target is lost
                self.target_speed = self.default_speed
            else:  # STANDBY
                self.target_speed = 0.0

    def calculate_target_gap(self):
        """Calculate the target gap distance based on current speed and time gap"""
        # Gap = Speed (m/s) * Time (s)
        # Convert km/h to m/s: 1 km/h = 0.2778 m/s
        speed_ms = self.current_speed * 0.2778
        target_gap = speed_ms * self.target_time_gap

        # Ensure minimum safe distance
        return max(target_gap, self.min_following_distance)

    def calculate_control_signals(self):
        """Calculate acceleration and brake signals based on the current state"""
        if self.current_acc_state == self.acc_states["STANDBY"]:
            return 0, 0

        elif self.current_acc_state == self.acc_states["FOLLOWING"]:
            # PID control for maintaining the time gap
            target_gap = self.calculate_target_gap()
            current_gap = self.target_vehicle_distance

            # Error = actual gap - desired gap
            error = current_gap - target_gap

            # Calculate PID terms
            p_term = self.kp_distance * error
            self.distance_error_sum += error * self.control_loop_interval
            self.distance_error_sum = np.clip(
                self.distance_error_sum, -10, 10
            )  # Anti-windup
            i_term = self.ki_distance * self.distance_error_sum
            d_term = (
                self.kd_distance
                * (error - self.last_distance_error)
                / self.control_loop_interval
            )
            self.last_distance_error = error

            # Combined control signal
            control = p_term + i_term + d_term

            # Emergency braking takes precedence
            if current_gap < self.emergency_brake_distance:
                self.log_message(
                    f"Emergency braking! Target too close: {current_gap:.2f}m"
                )
                return 0, self.max_brake

            if control > 0:  # Need to accelerate
                accel = min(control * self.accel_gain, self.max_accel)
                brake = 0
            else:  # Need to brake
                accel = 0
                brake = min(-control * self.brake_gain, self.max_brake)

            return accel, brake

        elif self.current_acc_state in [
            self.acc_states["TARGET_LOST"],
            self.acc_states["CONSTANT_SPEED"],
        ]:
            # Speed control to maintain default speed
            error = self.target_speed - self.current_speed

            if error > 2.0:  # Need to accelerate
                accel = min(error * self.accel_gain, self.max_accel)
                brake = 0
            elif error < -2.0:  # Need to brake
                accel = 0
                brake = min(-error * self.brake_gain, self.max_brake)
            else:  # Maintain speed
                accel = 10  # Small acceleration to counter drag/friction
                brake = 0

            return accel, brake

        # Fallback
        return 0, 0

    def control_loop(self):
        """Main vehicle control logic"""
        self.log_message("Control loop started")

        while self.is_running and not self.emergency_stop:
            current_time = time.time()

            # Check for state transitions
            if self.current_acc_state == self.acc_states["TARGET_LOST"]:
                # If target lost for more than 2 seconds, switch to constant speed
                if current_time - self.target_lost_time > 2.0:
                    self.set_acc_state("CONSTANT_SPEED")

            # Calculate control signals
            accel, brake = self.calculate_control_signals()

            # Update control parameters
            self.current_acceleration = int(accel)
            self.current_brake = int(brake)
            self.is_braking = brake > 0

            # Send CAN command
            self.send_control_command()

            # Update simulated speed based on control signals
            self.update_speed()
            send_gnss_speed(self.current_speed)

            # Log current status
            if current_time % 1 < 0.1:  # Log approximately every second
                state_names = {v: k for k, v in self.acc_states.items()}
                self.log_message(
                    f"ACC State: {state_names[self.current_acc_state]}, "
                    f"Speed: {self.current_speed:.1f} km/h, "
                    f"Target Distance: {self.target_vehicle_distance:.2f}m, "
                    f"Time Gap: {self.target_vehicle_distance / (self.current_speed * 0.2778 + 0.001):.2f}s"
                )

            time.sleep(self.control_loop_interval)

    def send_control_command(self):
        """Send CAN control command"""
        # Command format: [acceleration, 0x00, brake, 0x00, steering, 0x00, 0x00, 0x00]
        accel_hex = self.current_acceleration
        brake_hex = self.current_brake
        command = [
            accel_hex,
            0x00,
            brake_hex,
            0x00,
            self.current_steering,
            0x00,
            0x00,
            0x00,
        ]
        enqueue_cmd(command)

    def update_speed(self):
        """Simple speed simulation based on acceleration/braking"""
        if self.current_brake > 0:
            # Deceleration proportional to braking force
            decel_factor = self.current_brake / 100.0
            self.current_speed = max(0, self.current_speed - decel_factor * 2.0)
        else:
            # Acceleration proportional to acceleration force
            accel_factor = self.current_acceleration / 100.0
            self.current_speed = min(60.0, self.current_speed + accel_factor * 0.5)

            # Natural deceleration due to drag
            if self.current_acceleration < 5:
                self.current_speed = max(0, self.current_speed - 0.1)

    def camera_loop(self):
        """Camera display loop with status overlay"""
        self.log_message("Camera display started")

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                self.log_message("Failed to read camera frame")
                break

            # Create status overlay
            self.draw_status_overlay(frame)

            # Display frame
            cv2.imshow("Adaptive Cruise Control - Live View", frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.log_message("Emergency stop requested by user")
                self.emergency_stop = True
                break
            elif key == ord(" "):  # Spacebar for emergency brake
                self.log_message("Manual emergency brake activated")
                self.emergency_brake()

    def draw_status_overlay(self, frame):
        """Draw status information on camera frame"""
        h, w = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w - 10, 220), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Status text
        y_offset = 35
        line_height = 25

        # Get ACC state name
        state_names = {v: k for k, v in self.acc_states.items()}
        acc_state_name = state_names.get(self.current_acc_state, "UNKNOWN")

        # ACC state
        state_colors = {
            "STANDBY": (128, 128, 128),
            "FOLLOWING": (0, 255, 0),
            "TARGET_LOST": (0, 255, 255),
            "CONSTANT_SPEED": (255, 165, 0),
        }
        state_color = state_colors.get(acc_state_name, (255, 255, 255))

        cv2.putText(
            frame,
            f"ACC State: {acc_state_name}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            state_color,
            2,
        )
        y_offset += line_height

        # Vehicle status
        status_color = (0, 0, 255) if self.is_braking else (0, 255, 0)
        status_text = "BRAKING" if self.is_braking else "DRIVING"
        cv2.putText(
            frame,
            f"Status: {status_text}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2,
        )
        y_offset += line_height

        # Speed and target
        cv2.putText(
            frame,
            f"Speed: {self.current_speed:.1f} km/h",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y_offset += line_height

        cv2.putText(
            frame,
            f"Target Speed: {self.target_speed:.1f} km/h",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y_offset += line_height

        # Control signals
        cv2.putText(
            frame,
            f"Acceleration: {self.current_acceleration}%",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y_offset += line_height

        cv2.putText(
            frame,
            f"Brake: {self.current_brake}%",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y_offset += line_height

        # Target vehicle information
        if self.target_vehicle_detected:
            cv2.putText(
                frame,
                f"Target Distance: {self.target_vehicle_distance:.2f}m",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            y_offset += line_height

            # Calculate current time gap
            if self.current_speed > 0:
                time_gap = self.target_vehicle_distance / (self.current_speed * 0.2778)
                time_gap_color = (
                    (0, 255, 0) if 0.9 <= time_gap <= 1.1 else (0, 165, 255)
                )
                cv2.putText(
                    frame,
                    f"Time Gap: {time_gap:.2f}s",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    time_gap_color,
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Time Gap: ∞ s",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )
        else:
            cv2.putText(
                frame,
                "No Target Vehicle Detected",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        # Controls
        cv2.putText(
            frame,
            "Press 'q' to quit, SPACE for emergency brake",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )

    def emergency_brake(self):
        """Apply emergency braking"""
        self.is_braking = True
        self.current_acceleration = 0
        self.current_brake = 100  # Full brake

    def start(self):
        """Start the adaptive cruise control system"""
        self.log_message("Starting Adaptive Cruise Control System")

        # Initialize hardware
        if not self.setup_camera():
            return False

        if not self.setup_radar():
            return False

        # Start threads
        self.radar_thread = threading.Thread(target=self.radar_loop, daemon=True)
        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)

        self.radar_thread.start()
        self.control_thread.start()
        self.camera_thread.start()

        self.log_message("All systems started successfully")

        # Wait for camera thread (main display)
        try:
            self.camera_thread.join()
        except KeyboardInterrupt:
            self.log_message("Keyboard interrupt received")

        self.stop()
        return True

    def stop(self):
        """Gracefully stop the system"""
        self.log_message("Stopping Adaptive Cruise Control System")
        self.is_running = False

        # Send stop command
        stop_command = [0x00, 0x00, 0x64, 0x00, 0x32, 0x00, 0x00, 0x00]  # Full brake
        enqueue_cmd(stop_command)

        # Wait for threads
        if self.radar_thread and self.radar_thread.is_alive():
            self.radar_thread.join(timeout=2)
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=2)

        # Cleanup
        if self.cap:
            self.cap.release()
        if self.radar_ch:
            radar.tearDownChannel(self.radar_ch)

        cv2.destroyAllWindows()

        if self.log_file:
            self.log_file.write(f"*** END TIME: {datetime.datetime.now()} ***\n")
            self.log_file.close()

        self.log_message("System stopped successfully")


def main():
    """Main function"""
    print("=== Adaptive Cruise Control System ===")
    print("Features:")
    print("- Maintains 1-second time gap with the target vehicle")
    print("- Detects when the target vehicle starts moving")
    print("- Adjusts speed according to the target vehicle")
    print("- Maintains 25 km/h when target is lost")
    print("- Live camera display with status")
    print()
    print("Controls:")
    print("- 'q' key: Emergency stop and quit")
    print("- SPACE key: Manual emergency brake")
    print("- Ctrl+C: Force quit")
    print()

    input("Press Enter to start the system...")

    # Create and start the ACC system
    acc = AdaptiveCruiseControl(camera_id=0, radar_channel=1)

    try:
        acc.start()
    except Exception as e:
        print(f"System error: {e}")
        acc.stop()


if __name__ == "__main__":
    main()
