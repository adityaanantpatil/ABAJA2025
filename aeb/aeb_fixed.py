import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import serial
from can_communication import enqueue_cmd
from canlib import Frame, canlib
from canlib.canlib import ChannelData

# Set environment variables
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"


@dataclass
class RadarTarget:
    """Radar detected object"""

    x_distance: float
    y_distance: float
    vx: float
    vy: float
    static_object_id: int
    timestamp: float


@dataclass
class FusedTarget:
    """Class for visualization"""

    object_type: str
    distance: float
    lateral_offset: float
    velocity: float
    timestamp: float


class CompetitionAEB:
    def __init__(
        self,
        radar_channel=1,
        gnss_port="/dev/ttyTHS1",
        gnss_baud=115200,
    ):
        self.radar_channel = self._setup_radar_channel(radar_channel)
        self.gnss_port = gnss_port
        self.gnss_baud = gnss_baud
        self.radar_targets = deque(maxlen=50)
        self.fused_targets = deque(maxlen=20)

        # Competition Parameters
        self.TARGET_SPEED_KPH = 25.0
        self.BRAKE_DISTANCE_THRESHOLD = 8.0
        self.VEHICLE_WIDTH = 1.8

        # State Machine
        self.state = "ACCELERATING"  # Initial state

        self.current_speed_kph = 0.0

        # CHANGED: Use a single CAN message for both throttle and brake
        self.current_actuator_data = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]

        # PID Controller variables for throttle control
        self.pid_kp = 0.8
        self.pid_ki = 0.25
        self.pid_kd = 0.3
        self.pid_integral = 0
        self.pid_last_error = 0
        self.pid_last_time = time.time()

        self.running = True
        self.brake_active = False
        self.brake_timestamp = 0

    def _setup_radar_channel(self, channel):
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

    # CHANGED: Actuator sender now sends a single combined command
    def _actuator_sender(self):
        while self.running:
            enqueue_cmd(self.current_actuator_data)
            time.sleep(0.05)  # Send commands at 20 Hz

    def _send_vehicle_speed_to_radar(self, speed_kmh):
        speed_raw = int(speed_kmh / 0.01)
        speed_raw = max(0, min(speed_raw, 0x7FFF))
        speed_data = struct.pack("<H6B", speed_raw, 0, 0, 0, 0, 0, 0)
        if self.radar_channel:
            try:
                frame = Frame(id_=0x3F5, data=speed_data, flags=0)
                self.radar_channel.write(frame)
            except Exception:
                pass

    def update_speed(self, speed_kmh):
        self.current_speed_kph = speed_kmh
        self._send_vehicle_speed_to_radar(speed_kmh)

    def _radar_loop(self):
        if not self.radar_channel:
            return
        while self.running:
            try:
                frame = self.radar_channel.read(timeout=50)
                if 0x710 <= frame.id <= 0x72F:
                    target = self._parse_tracked_radar_data(frame.data)
                    if target and target.x_distance > 0:
                        self.radar_targets.append(target)
            except canlib.canNoMsg:
                continue
            except Exception as e:
                print(f"Radar error: {e}")

    def _parse_tracked_radar_data(self, data):
        if len(data) != 8:
            return None
        raw_data = struct.unpack("<Q", data)[0]
        x_distance_raw = raw_data & 0x1FFF
        y_distance_raw = (raw_data >> 13) & 0xFFF
        vx_raw = (raw_data >> 25) & 0x7FF
        vy_raw = (raw_data >> 36) & 0x7FF
        x_distance = x_distance_raw * 0.032 - 60.8
        y_distance = y_distance_raw * 0.064 - 131.072
        vx = vx_raw * 0.1 - 102.4
        vy = vy_raw * 0.1 - 102.4
        return RadarTarget(
            x_distance=x_distance,
            y_distance=y_distance,
            vx=vx,
            vy=vy,
            static_object_id=0,
            timestamp=time.time(),
        )

    def _parse_rmc(self, sentence: str):
        parts = sentence.split(",")
        if len(parts) < 8:
            return None
        speed_knots = parts[7]
        try:
            speed_knots_val = float(speed_knots) if speed_knots else 0.0
            return speed_knots_val * 1.852
        except ValueError:
            return 0.0

    def _gnss_loop(self):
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
                    except Exception:
                        pass
        except serial.SerialException as e:
            print(f"FATAL: Failed to open GNSS port {self.gnss_port}: {e}")

    def _control_loop(self):
        while self.running:
            self._update_longitudinal_control()
            self._update_visualization_targets()
            time.sleep(0.05)  # Run at 20 Hz

    def _calculate_pid_throttle(self, target_speed):
        current_time = time.time()
        dt = current_time - self.pid_last_time
        if dt < 0.01:
            return self.current_actuator_data[0]  # Return last value

        error = target_speed - self.current_speed_kph

        self.pid_integral += error * dt
        self.pid_integral = max(min(self.pid_integral, 50), -50)  # Anti-windup

        derivative = (error - self.pid_last_error) / dt

        output = (
            (self.pid_kp * error)
            + (self.pid_ki * self.pid_integral)
            + (self.pid_kd * derivative)
        )

        self.pid_last_error = error
        self.pid_last_time = current_time

        return max(0, min(100, output))

    def _update_longitudinal_control(self):
        min_distance = self._get_min_distance()
        should_brake = min_distance < self.BRAKE_DISTANCE_THRESHOLD

        if should_brake:
            self.state = "BRAKING"

        if self.state == "BRAKING":
            if not self.brake_active:
                self._activate_aeb(min_distance)
            self._send_throttle_command(0)
            self._send_brake_command(True)  # Ensure brake is active
            return

        elif self.state == "ACCELERATING":
            throttle_value = self._calculate_pid_throttle(self.TARGET_SPEED_KPH)
            self._send_throttle_command(int(throttle_value))

            if self.current_speed_kph >= self.TARGET_SPEED_KPH - 2.0:
                self.state = "CRUISING"
                print("\nState change: ACCELERATING -> CRUISING")

        elif self.state == "CRUISING":
            throttle_value = self._calculate_pid_throttle(self.TARGET_SPEED_KPH)
            self._send_throttle_command(int(throttle_value))

        if self.brake_active:
            self._deactivate_aeb()

    def _get_min_distance(self):
        current_time = time.time()
        recent_targets = [
            t for t in self.radar_targets if current_time - t.timestamp < 0.2
        ]
        frontal_targets = [
            t for t in recent_targets if abs(t.y_distance) < self.VEHICLE_WIDTH / 2
        ]

        if not frontal_targets:
            return float("inf")
        return min(t.x_distance for t in frontal_targets)

    def _activate_aeb(self, distance):
        self.brake_active = True
        self.brake_timestamp = time.time()
        print(f"\n🚨 BRAKING ACTIVATED! Object at {distance:.2f}m 🚨")
        self._send_brake_command(True)

    def _deactivate_aeb(self):
        self.brake_active = False
        print("✅ Brake released - resuming control")
        self._send_brake_command(False)

    # CHANGED: This function now modifies the third byte (index 2) of the combined command
    def _send_brake_command(self, activate):
        if activate:
            self.current_actuator_data[2] = 100  # Byte 2 is brake (0-100)
        else:
            self.current_actuator_data[2] = 0

    # CHANGED: This function now modifies the first byte (index 0) of the combined command
    def _send_throttle_command(self, throttle_percent):
        throttle_value = max(0, min(100, throttle_percent))
        # Byte 0 is throttle (0-100)
        self.current_actuator_data[0] = throttle_value

    def _update_visualization_targets(self):
        self.fused_targets.clear()
        current_time = time.time()
        recent_targets = [
            t for t in self.radar_targets if current_time - t.timestamp < 0.2
        ]
        for radar_target in recent_targets:
            self.fused_targets.append(
                FusedTarget(
                    object_type="object",
                    distance=radar_target.x_distance,
                    lateral_offset=radar_target.y_distance,
                    velocity=radar_target.vx,
                    timestamp=current_time,
                )
            )

    def get_visualization_frame(self):
        vis_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # CHANGED: Read throttle from the correct byte
        throttle_percent = self.current_actuator_data[0]
        brake_percent = self.current_actuator_data[2]

        state_color = {
            "ACCELERATING": (255, 255, 0),
            "CRUISING": (0, 255, 0),
            "BRAKING": (0, 0, 255),
        }.get(self.state, (255, 255, 255))

        cv2.putText(
            vis_frame,
            f"State: {self.state}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            state_color,
            2,
        )
        cv2.putText(
            vis_frame,
            f"Speed: {self.current_speed_kph:.1f} / {self.TARGET_SPEED_KPH} km/h",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis_frame,
            f"Throttle: {throttle_percent}%",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis_frame,
            f"Brake: {brake_percent}%",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2,
        )

        for target in self.fused_targets:
            x_pos = int(320 - target.lateral_offset * 40)
            y_pos = int(450 - target.distance * 10)
            if 0 <= x_pos < 640 and 0 <= y_pos < 480:
                color = (
                    (0, 0, 255)
                    if target.distance < self.BRAKE_DISTANCE_THRESHOLD
                    else (0, 255, 0)
                )
                cv2.circle(vis_frame, (x_pos, y_pos), 8, color, -1)
                label = f"{target.distance:.1f}m"
                cv2.putText(
                    vis_frame,
                    label,
                    (x_pos + 15, y_pos + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )
        return vis_frame

    def start(self):
        print("Starting Competition AEB System...")
        self.radar_thread = threading.Thread(target=self._radar_loop)
        self.control_thread = threading.Thread(target=self._control_loop)
        self.gnss_thread = threading.Thread(target=self._gnss_loop)
        self.sender_thread = threading.Thread(target=self._actuator_sender, daemon=True)

        self.radar_thread.start()
        self.control_thread.start()
        self.gnss_thread.start()
        self.sender_thread.start()

        print("All systems active. Press 'q' in the visualization window to quit.")
        try:
            while self.running:
                vis_frame = self.get_visualization_frame()
                cv2.imshow("Competition AEB System", vis_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                time.sleep(0.03)
        finally:
            self.stop()

    def stop(self):
        if not self.running:
            return
        print("\nShutting down all threads...")
        self.running = False
        self._send_throttle_command(0)
        self._send_brake_command(False)
        time.sleep(0.1)  # Allow final command to be sent

        threads = [
            self.radar_thread,
            self.control_thread,
            self.gnss_thread,
            self.sender_thread,
        ]
        for thread in threads:
            if thread and thread.is_alive():
                thread.join(timeout=0.5)

        if self.radar_channel:
            self.radar_channel.busOff()
            self.radar_channel.close()

        cv2.destroyAllWindows()
        print("System shutdown complete.")


if __name__ == "__main__":
    aeb_system = CompetitionAEB(
        radar_channel=1,
        gnss_port="/dev/ttyTHS1",
        gnss_baud=115200,
    )
    aeb_system.start()
