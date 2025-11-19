#!/usr/bin/env python3
# aeb_radar_only.py
#
# AEB System for BAJA SAEINDIA 2025 using Starkenn Orion Radar
# This script uses radar for detection and decision-making, with camera for visualization only.

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import serial
import struct

# Assumes can_communication.py and its dependencies (canlib) are in the same directory
from can_communication import enqueue_cmd, send_gnss_speed, stop_sender

# Set environment variables for display on systems without a full desktop environment
os.environ["QT_QPA_PLATFORM"] = "xcb"


@dataclass
class RadarTarget:
    """Structure to hold parsed data for a single radar target."""
    x_distance: float  # Longitudinal distance (+) away from vehicle
    y_distance: float  # Lateral distance (+ to the left)
    vx: float          # Relative longitudinal velocity
    vy: float          # Relative lateral velocity
    tracking_id: int
    timestamp: float


class RadarAEBSystem:
    def __init__(
        self,
        camera_index=0,
        gnss_port="/dev/ttyTHS1",
        gnss_baud=115200,
        radar_can_channel=1,
    ):
        print("Initializing Radar-Only AEB System for BAJA SAEINDIA 2025...")

        # --- TUNABLE PARAMETERS ---
        self.TARGET_SPEED = 25.0  # Target speed for Zone 1, in km/h
        self.SPEED_TOLERANCE = 3.0  # Allowed tolerance for target speed
        self.BRAKE_TRIGGER_DISTANCE = 12.0  # Start braking when target is closer than this (meters)
        self.LANE_WIDTH_METERS = 3.0  # To filter out targets not directly ahead
        self.ACCELERATION_THROTTLE = 40  # Throttle percentage for Zone 1 acceleration
        self.MAINTAIN_SPEED_THROTTLE = 20  # Throttle to maintain speed

        # --- CAN Bus and Sensor Setup ---
        self.radar_can_channel = radar_can_channel
        self.gnss_port = gnss_port
        self.gnss_baud = gnss_baud
        self.camera_index = camera_index

        # --- State Variables ---
        self.competition_state = "IDLE"
        self.longitudinal_switch_active = False
        self.current_speed_kmh = 0.0
        self.brake_active = False
        self.current_frame = None
        self.closest_target: Optional[RadarTarget] = None

        # --- Data Storage (Thread-Safe) ---
        self.radar_targets = deque(maxlen=50)
        self.data_lock = threading.Lock()

        # --- Actuator Payloads ---
        self.current_throttle_data = [0x00] * 8
        self.current_brake_data = [0x00] * 8
        self._send_throttle_command(0)  # Start with zero throttle
        self._send_brake_command(False) # Start with brake released

        # --- System Threads ---
        self.running = True
        self.threads = []

    def _parse_tracked_object(self, frame) -> Optional[RadarTarget]:
        """Parses a CAN frame (ID 0x710-0x72F) into a RadarTarget object."""
        if len(frame.data) != 8:
            return None

        raw_data = struct.unpack("<Q", frame.data)[0]
        x_raw = raw_data & 0x1FFF
        y_raw = (raw_data >> 13) & 0xFFF
        vx_raw = (raw_data >> 25) & 0x7FF
        vy_raw = (raw_data >> 36) & 0x7FF
        tracking_id = (raw_data >> 47) & 0x1F

        # Apply offsets and factors from the radar documentation
        x_dist = x_raw * 0.032 - 60.8
        y_dist = y_raw * 0.064 - 131.072
        vx = vx_raw * 0.1 - 102.4
        vy = vy_raw * 0.1 - 102.4

        return RadarTarget(
            x_distance=x_dist,
            y_distance=y_dist,
            vx=vx,
            vy=vy,
            tracking_id=tracking_id,
            timestamp=time.time(),
        )

    def _radar_loop(self):
        """Dedicated thread to read and parse data from the radar."""
        from canlib import canlib, Frame # Local import for the thread

        ch = None
        try:
            ch = canlib.openChannel(self.radar_can_channel, canlib.canOPEN_ACCEPT_VIRTUAL)
            ch.setBusParams(canlib.canBITRATE_500K)
            ch.busOn()
            print(f"✅ Radar listening on CAN channel {self.radar_can_channel}.")

            while self.running:
                try:
                    frame = ch.read(timeout=100)
                    if 0x710 <= frame.id <= 0x72F:
                        target = self._parse_tracked_object(frame)
                        if target:
                            with self.data_lock:
                                self.radar_targets.append(target)
                except canlib.canNoMsg:
                    continue # This is normal
        except Exception as e:
            print(f"❌ FATAL ERROR in Radar Thread: {e}")
        finally:
            if ch:
                ch.busOff()
                ch.close()
                print("Radar CAN channel closed.")

    def _gnss_loop(self):
        """Dedicated thread to read GNSS speed and send it to the radar."""
        try:
            with serial.Serial(self.gnss_port, self.gnss_baud, timeout=1) as ser:
                print(f"✅ GNSS listening on {self.gnss_port}.")
                while self.running:
                    line = ser.readline().decode(errors="ignore").strip()
                    if line.startswith(("$GNRMC", "$GPRMC")):
                        parts = line.split(",")
                        if len(parts) > 7 and parts[7]:
                            speed_knots = float(parts[7])
                            speed_kmh = speed_knots * 1.852
                            with self.data_lock:
                                self.current_speed_kmh = speed_kmh
                            # Send the speed to the radar on its dedicated channel
                            send_gnss_speed(speed_kmh, channel_id=self.radar_can_channel)
        except serial.SerialException as e:
            print(f"❌ FATAL ERROR: Failed to open GNSS port {self.gnss_port}: {e}")

    def _control_loop(self):
        """Main state machine for competition logic."""
        print("✅ Control loop started.")
        while self.running:
            with self.data_lock:
                targets = list(self.radar_targets)
                speed = self.current_speed_kmh

            # Find the most critical target (closest and directly in front)
            frontal_targets = [t for t in targets if abs(t.y_distance) < (self.LANE_WIDTH_METERS / 2)]
            self.closest_target = min(frontal_targets, key=lambda t: t.x_distance) if frontal_targets else None

            # --- STATE MACHINE ---
            if self.competition_state == "IDLE":
                if self.longitudinal_switch_active:
                    self.competition_state = "ZONE1_ACCELERATE"
                    print("STATE CHANGE -> ZONE1_ACCELERATE")

            elif self.competition_state == "ZONE1_ACCELERATE":
                self._handle_zone1_control(speed)
                # Transition to braking if a close target is detected
                if self.closest_target and self.closest_target.x_distance < self.BRAKE_TRIGGER_DISTANCE:
                    self.competition_state = "BRAKING"
                    print(f"STATE CHANGE -> BRAKING (Target at {self.closest_target.x_distance:.1f}m)")
                    self._activate_aeb()

            elif self.competition_state == "BRAKING":
                # Check if we have stopped
                if speed < 0.5 and self.brake_active:
                     self.competition_state = "STOPPED"
                     print("STATE CHANGE -> STOPPED")

            elif self.competition_state == "STOPPED":
                # Hold brake, do nothing else
                pass

            time.sleep(0.02) # 50 Hz control loop

    def _handle_zone1_control(self, current_speed):
        """Accelerate and maintain speed for Zone 1."""
        if self.brake_active: return

        if current_speed < (self.TARGET_SPEED - self.SPEED_TOLERANCE):
            self._send_throttle_command(self.ACCELERATION_THROTTLE)
        else:
            self._send_throttle_command(self.MAINTAIN_SPEED_THРОТTLE)

    def _activate_aeb(self):
        if not self.brake_active:
            print(f"🚨 AEB ACTIVATED! Target: {self.closest_target.object_type.upper()} at {self.closest_target.distance:.1f}m 🚨")
            self.brake_active = True
            self._send_brake_command(True)  # Full brake
            self._send_throttle_command(0)     # Zero throttle

    def _actuator_sender_loop(self):
        """Dedicated thread to send actuator commands at a consistent rate."""
        print("✅ Actuator sender started.")
        while self.running:
            # Send both commands. The vehicle's ECU should prioritize brakes over throttle.
            enqueue_cmd(self.current_throttle_data)
            enqueue_cmd(self.current_brake_data)
            time.sleep(0.05) # 20 Hz send rate

    def _send_throttle_command(self, throttle_percent):
        """Updates the throttle CAN message payload."""
        throttle_val = int(max(0, min(100, throttle_percent)))
        # Assuming throttle is in byte 2, as per your previous scripts
        self.current_throttle_data = [throttle_val, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]

    def _send_brake_command(self, activate):
        """Updates the brake CAN message payload."""
        if activate:
            # Full brake command (e.g., 100) in byte 2
            self.current_brake_data = [0x00, 0x00, 100, 0x00, 0x33, 0x00, 0x00, 0x00]
        else:
            # Release brake
            self.current_brake_data = [0x00, 0x00, 0, 0x00, 0x33, 0x00, 0x00, 0x00]

    def start(self):
        """Starts all system threads and the main visualization loop."""
        # --- Start all background threads ---
        self.threads.append(threading.Thread(target=self._radar_loop, daemon=True))
        self.threads.append(threading.Thread(target=self._gnss_loop, daemon=True))
        self.threads.append(threading.Thread(target=self._control_loop, daemon=True))
        self.threads.append(threading.Thread(target=self._actuator_sender_loop, daemon=True))
        for t in self.threads:
            t.start()

        # --- Camera and Visualization ---
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"❌ Could not open camera with index {self.camera_index}.")
            self.running = False
        else:
            print(f"✅ Camera {self.camera_index} opened for visualization.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\n--- System is RUNNING ---")
        print("  's' -> Activate Longitudinal Switch (Start Sequence)")
        print("  'x' -> Deactivate Switch (Reset)")
        print("  'q' -> Quit")

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            self.current_frame = frame

            # --- Draw Visualization ---
            vis_frame = self.current_frame.copy()
            # Status Text
            status_text = (f"State: {self.competition_state} | "
                           f"Speed: {self.current_speed_kmh:.1f} km/h | "
                           f"Brake: {'ON' if self.brake_active else 'OFF'}")
            cv2.putText(vis_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Closest Target Info
            if self.closest_target:
                target_text = (f"Target ID-{self.closest_target.tracking_id}: "
                               f"X={self.closest_target.x_distance:.1f}m, "
                               f"Y={self.closest_target.y_distance:.1f}m, "
                               f"Vx={self.closest_target.vx:.1f}m/s")
                cv2.putText(vis_frame, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                # Simple visualization of target position
                h, w, _ = vis_frame.shape
                # Map lateral position to screen x-coordinate
                center_x = int(w / 2 - (self.closest_target.y_distance / (self.LANE_WIDTH_METERS / 2)) * (w / 2))
                cv2.circle(vis_frame, (center_x, h-50), 20, (0, 255, 255), -1)


            cv2.imshow("Radar AEB Visualization", vis_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
            elif key == ord('s'):
                print("--- [S] key pressed: Activating longitudinal switch ---")
                self.longitudinal_switch_active = True
            elif key == ord('x'):
                print("--- [X] key pressed: Deactivating longitudinal switch ---")
                self.longitudinal_switch_active = False
                self.competition_state = "IDLE" # Reset state

        cap.release()
        cv2.destroyAllWindows()
        self.stop()

    def stop(self):
        """Signals all threads to stop and cleans up resources."""
        print("\nShutting down all systems...")
        self.running = False
        for t in self.threads:
            t.join(timeout=1.0)
        stop_sender() # Gracefully close the CAN sender thread
        print("System shutdown complete.")


if __name__ == "__main__":
    # Ensure you have can_communication.py in the same directory
    # Adjust camera_index and gnss_port if needed
    aeb_system = RadarAEBSystem(camera_index=0, gnss_port="/dev/ttyTHS1", radar_can_channel=1)
    aeb_system.start()
