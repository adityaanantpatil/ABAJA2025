#!/usr/bin/env python3
# CAN-based LKA Controller with MPC Integration - NCNN Version
# For BAJA SAE India 2025 Lane Keep Assist Event

import math
import threading
import time
from collections import deque

import cupy as cp
import cv2
import ncnn
import numpy as np
import serial
from scipy import ndimage
from scipy.optimize import minimize

from can_communication import enqueue_cmd


def parse_rmc(sentence: str):
    """Extracts speed over ground from RMC sentence"""
    parts = sentence.split(",")
    if len(parts) < 8:
        return None
    speed_knots = parts[7]
    try:
        speed_knots_val = float(speed_knots) if speed_knots else 0.0
        speed_kmh = speed_knots_val * 1.852
        return speed_kmh
    except ValueError:
        return 0.0


class SimpleLaneKF:
    def __init__(self):
        # Use GPU arrays for state and covariance
        self.x = cp.zeros((3, 1), dtype=cp.float64)
        self.P = cp.diag([0.3, 0.2, 0.5])
        self.min_dt = 1.0 / 60.0

    def predict(self, v_mps: float, dt: float):
        """GPU-accelerated prediction step"""
        dt = max(dt, self.min_dt)
        F = cp.array(
            [[1.0, v_mps * dt, 0.0], [0.0, 1.0, v_mps * dt], [0.0, 0.0, 1.0]],
            dtype=cp.float64,
        )

        Q = cp.diag([0.05, 0.05, 0.02])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, y_error, psi_error, kappa, confidence):
        """GPU-accelerated update step"""
        if confidence < 0.2:
            return

        H = cp.eye(3, dtype=cp.float64)
        z = cp.array([y_error, psi_error, kappa], dtype=cp.float64).reshape(-1, 1)
        R = cp.diag(
            [
                0.15 * (1.5 - confidence),
                0.20 * (1.5 - confidence),
                0.25 * (1.5 - confidence),
            ]
        )

        y_res = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ cp.linalg.pinv(S)

        self.x = self.x + K @ y_res
        I = cp.eye(3)
        self.P = (I - K @ H) @ self.P

    def state(self):
        # Convert back to CPU for final result
        return tuple(float(cp.asnumpy(self.x[i, 0])) for i in range(3))


class PIDController:
    """Enhanced PID controller with adaptive gains"""

    def __init__(self, kp=1.0, ki=0.0, kd=0.0, integral_limit=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0

    def update_gains(self, kp, ki, kd):
        """Update PID gains dynamically"""
        self.kp = kp
        self.ki = ki
        self.kd = kd

    def update(self, error, dt):
        # Proportional
        proportional = self.kp * error

        # Integral with windup protection
        self.integral += error * dt
        self.integral = np.clip(
            self.integral, -self.integral_limit, self.integral_limit
        )
        integral = self.ki * self.integral

        # Derivative
        derivative = self.kd * (error - self.prev_error) / max(dt, 1e-6)
        self.prev_error = error

        return proportional + integral + derivative


class MPCController:
    """Model Predictive Controller for optimal steering"""

    def __init__(self, horizon=8, control_horizon=2, dt=0.125):
        self.horizon = horizon
        self.control_horizon = control_horizon
        self.dt = dt
        self.wheelbase = 2.6
        # Pre-allocate GPU arrays for better performance
        self.gpu_state = cp.zeros(4, dtype=cp.float32)
        self.gpu_ref_path = cp.zeros((horizon, 2), dtype=cp.float32)

    def compute_optimal_steering(self, current_state, reference_path, constraints):
        """Solve MPC optimization for optimal steering sequence"""
        if not reference_path or len(reference_path) < self.horizon:
            return 0.0

        # Transfer data to GPU once
        self.gpu_state[:] = cp.asarray(current_state, dtype=cp.float32)
        ref_array = cp.array(reference_path[: self.horizon], dtype=cp.float32)
        self.gpu_ref_path[: len(ref_array)] = ref_array

        u0 = np.zeros(self.control_horizon)
        max_steer = constraints.get("max_steer", 0.06)
        bounds = [(-max_steer, max_steer) for _ in range(self.control_horizon)]

        try:
            result = minimize(
                fun=lambda u: self._cost_function_gpu(u, current_state, reference_path),
                x0=u0,
                method="SLSQP",
                bounds=bounds,
                options={"maxiter": 50, "ftol": 1e-6},
            )
            return float(result.x[0]) if result.success else 0.0
        except:
            return 0.0

    def _cost_function_gpu(self, u_sequence, initial_state, reference_path):
        """GPU-accelerated MPC cost function"""
        # Use GPU arrays for computations
        x = cp.array(initial_state, dtype=cp.float32)
        total_cost = 0.0

        for i in range(self.horizon):
            # State prediction using GPU-accelerated bicycle model
            if i < self.control_horizon:
                u = u_sequence[i]
            else:
                u = u_sequence[-1]

            x = self._bicycle_model_gpu(x, u, self.dt)

            # Reference tracking cost - GPU computation
            if i < len(reference_path):
                ref_x, ref_y = reference_path[i]
                tracking_cost = float(cp.sum((x[:2] - cp.array([ref_x, ref_y])) ** 2))
                total_cost += 10.0 * tracking_cost

            # Control effort cost
            if i < self.control_horizon:
                total_cost += 1.0 * u_sequence[i] ** 2

            # Control smoothness cost
            if i > 0:
                smoothness_cost = (u_sequence[i] - u_sequence[i - 1]) ** 2
                total_cost += 5.0 * smoothness_cost

        return total_cost

    def _bicycle_model_gpu(self, state, steering, dt):
        """GPU-accelerated bicycle model for state prediction"""
        x, y, psi, v = state[0], state[1], state[2], state[3]

        # Use CuPy math functions for GPU acceleration
        beta = cp.arctan(0.5 * cp.tan(steering))
        cos_psi_beta = cp.cos(psi + beta)
        sin_psi_beta = cp.sin(psi + beta)
        sin_beta = cp.sin(beta)

        x_new = x + v * cos_psi_beta * dt
        y_new = y + v * sin_psi_beta * dt
        psi_new = psi + (v / self.wheelbase) * sin_beta * dt
        v_new = v  # Assume constant velocity

        return cp.array([x_new, y_new, psi_new, v_new], dtype=cp.float32)


class CANLKAController:
    def __init__(
        self,
        camera_id=0,
        param_path="data/weights/yolopv2.param",
        bin_path="data/weights/yolopv2.bin",
    ):
        print("Starting Enhanced CAN-based LKA Controller with MPC (NCNN Version)")

        # Vehicle parameters
        self.wheelbase_m = 2.6
        self.max_steering_output = 0.7854
        self.max_steer_rate = 0.5
        self.curv2steer_gain = 0.4
        self.STEER_SIGN = +1

        # Control weights - scenario adaptive
        self.preview_w = 0.55
        self.near_w = 0.35
        self.heading_w = 0.35

        # Driving scenario tracking
        self.current_scenario = "NORMAL_DRIVING"
        self.scenario_history = deque(maxlen=10)

        # Camera setup
        self.camera = cv2.VideoCapture(camera_id)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_FPS, 30)

        # Model setup
        self.param_path = param_path
        self.bin_path = bin_path
        self.img_size = 640
        self.load_model()

        # State tracking
        self.frame_count = 0
        self.vehicle_center_x = None
        self.last_lane_center_points = []
        # ADDED: Deque to store historical lane points for robust curvature
        self.historical_lane_points = deque(maxlen=50)
        self.lane_conf = 0.0
        self.prev_steering = 0.0
        self.last_control_time = time.time()
        self.control_active = True
        self.last_lane_detection_time = time.time()
        # ADDED: Variables for vision latency compensation
        self.vision_latency_filter = deque(maxlen=10)
        self.avg_vision_latency = 0.05  # Initial 50ms guess

        # Enhanced control objects
        self.pid_controller = PIDController(
            kp=1.0, ki=0.02, kd=0.45, integral_limit=0.12
        )
        # CHANGED: Increased MPC horizon from 8 to 12 for a longer lookahead
        self.mpc_controller = MPCController(horizon=12, control_horizon=2, dt=0.125)
        self.kf = SimpleLaneKF()
        self.steering_angle_filter = deque(maxlen=2)

        # Speed tracking (for prediction)
        self.speed_mps = 0.0
        self.speed_lock = threading.Lock()
        self.gnss_thread = threading.Thread(
            target=self._gnss_reader_thread, daemon=True
        )
        self.gnss_thread.start()

        # Visualization
        self.window_name = "Enhanced CAN LKA Controller with MPC (NCNN)"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)

    def _gnss_reader_thread(self):
        try:
            port = "/dev/ttyTHS1"
            baud = 115200
            with serial.Serial(port, baud, timeout=1) as ser:
                print(f"GNSS thread started on {port}.")
                while True:
                    line = ser.readline().decode(errors="ignore").strip()
                    if line.startswith("$GNRMC"):
                        speed_kmh = parse_rmc(line)
                        if speed_kmh is not None:
                            with self.speed_lock:
                                self.speed_mps = speed_kmh / 3.6
        except Exception as e:
            print(f"Error in GNSS thread: {e}")

    def _generate_reference_path(self, speed, curvature, horizon, dt):
        """Generates a curved reference path based on curvature estimate."""
        ref_path = []
        if abs(curvature) < 1e-4:
            for i in range(1, horizon + 1):
                ref_path.append((i * speed * dt, 0.0))
            return ref_path

        radius = 1.0 / curvature
        for i in range(1, horizon + 1):
            distance = i * speed * dt
            theta = distance / radius
            x = radius * math.sin(theta)
            y = radius * (1.0 - math.cos(theta))
            ref_path.append((x, y))

        return ref_path

    def load_model(self):
        """Load YOLOPv2 NCNN model"""
        print(f"Loading YOLOPv2 NCNN model from {self.param_path} and {self.bin_path}")
        self.model = ncnn.Net()
        self.model.opt.use_vulkan_compute = True
        self.model.load_param(self.param_path)
        self.model.load_model(self.bin_path)
        print("YOLOPv2 NCNN model loaded successfully")

    def preprocess_frame(self, frame):
        """Preprocess frame for NCNN inference"""
        h, w = frame.shape[:2]
        scale = min(self.img_size / h, self.img_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        padded = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        y_offset = (self.img_size - new_h) // 2
        x_offset = (self.img_size - new_w) // 2
        padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
        mat_in = ncnn.Mat.from_pixels(
            padded, ncnn.Mat.PixelType.PIXEL_BGR, self.img_size, self.img_size
        )
        mat_in.substract_mean_normalize([], [1 / 255.0, 1 / 255.0, 1 / 255.0])
        return mat_in, scale, (x_offset, y_offset)

    def detect_lanes(self, frame):
        """Lane detection using NCNN"""
        mat_in, scale, offsets = self.preprocess_frame(frame)
        ex = self.model.create_extractor()
        ex.input("images", mat_in)
        ret, lane_output = ex.extract("769")
        return self.process_lane_output(lane_output, frame.shape, scale, offsets)

    def process_lane_output(self, lane_output, original_shape, scale, offsets):
        """Process lane detection output from NCNN"""
        lane_np = np.array(lane_output)
        if lane_np.ndim == 4:
            lane_np = lane_np[0, 0]
        elif lane_np.ndim == 3:
            lane_np = lane_np[0]
        if lane_np.max() > 1.0 or lane_np.min() < 0.0:
            lane_np = 1 / (1 + np.exp(-lane_np))
        binary_mask = (lane_np > 0.3).astype(np.uint8)
        x_offset, y_offset = offsets
        scaled_h = int(original_shape[0] * scale)
        scaled_w = int(original_shape[1] * scale)
        relevant = binary_mask[
            y_offset : y_offset + scaled_h, x_offset : x_offset + scaled_w
        ]
        final = cv2.resize(relevant, (original_shape[1], original_shape[0]))
        h, w = final.shape
        bottom_region = final[int(h * 0.7) :, :]
        self.lane_conf = np.count_nonzero(bottom_region) / max(1, bottom_region.size)
        return self.extract_ego_lanes(final)

    def extract_ego_lanes(self, lane_mask):
        """Extract ego lane from mask"""
        h, w = lane_mask.shape[:2]
        thresh = int(h * 0.6)
        limited = np.zeros_like(lane_mask)
        limited[thresh:, :] = lane_mask[thresh:, :]
        limited = (limited > 0.5).astype(np.uint8)
        labeled, count = ndimage.label(limited)
        if count == 0:
            return np.zeros_like(lane_mask)
        center_x = w // 2
        comps = []
        for i in range(1, count + 1):
            ys, xs = np.where(labeled == i)
            if ys.size == 0:
                continue
            cx, cy = xs.mean(), ys.mean()
            area = ys.size
            if cy >= thresh and area > 50:
                comps.append((i, cx, abs(cx - center_x), area))
        comps.sort(key=lambda x: (x[2], -x[3]))
        ego = np.zeros_like(lane_mask)
        left_comps = [c for c in comps if c[1] < center_x]
        right_comps = [c for c in comps if c[1] >= center_x]
        if left_comps:
            ego[labeled == left_comps[0][0]] = 1
        if right_comps:
            ego[labeled == right_comps[0][0]] = 1
        return ego

    def extract_lane_center_points(self, lane_mask, frame_shape):
        """Extract lane center points"""
        if lane_mask is None or not lane_mask.any():
            return []
        h, w = frame_shape[:2]
        self.vehicle_center_x = w // 2
        num_samples = 12
        y_start, y_end = h - 15, int(h * 0.5)
        y_levels = np.linspace(y_start, y_end, num=num_samples, dtype=int)
        points = []
        contours, _ = cv2.findContours(
            lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for y in y_levels:
            lx = rx = None
            tolerance = 20
            for c in contours:
                if cv2.contourArea(c) < 40:
                    continue
                contour_points = c.reshape(-1, 2)
                nearby = contour_points[np.abs(contour_points[:, 1] - y) < tolerance]
                if nearby.size > 0:
                    for px, _ in nearby:
                        if px < self.vehicle_center_x:
                            if lx is None or px > lx:
                                lx = px
                        else:
                            if rx is None or px < rx:
                                rx = px
            if lx is not None and rx is not None:
                center_x = (lx + rx) / 2
                points.append((center_x, y))
        return points

    def _classify_driving_scenario(self):
        """Classify current driving scenario for adaptive control"""
        if self.lane_conf < 0.3:
            scenario = "POOR_VISIBILITY"
        elif abs(self.kf.x[2, 0]) > 0.008:
            scenario = "CURVE_DRIVING"
        elif self.speed_mps > 11.1:  # > 40 km/h
            scenario = "HIGHWAY_CRUISE"
        else:
            scenario = "NORMAL_DRIVING"
        self.scenario_history.append(scenario)
        if len(self.scenario_history) >= 5:
            scenario_counts = {}
            for s in list(self.scenario_history)[-5:]:
                scenario_counts[s] = scenario_counts.get(s, 0) + 1
            self.current_scenario = max(scenario_counts, key=scenario_counts.get)
        else:
            self.current_scenario = scenario
        return self.current_scenario

    def calculate_enhanced_steering_command(self, lane_center_points, frame_shape):
        """Calculate steering command using adaptive PID + MPC blend"""
        h, w = frame_shape[:2]
        now = time.time()
        dt = now - self.last_control_time
        if dt > 0.25:
            dt = 1.0 / 30.0
            self.pid_controller.reset()
        dt = max(1.0 / 60.0, min(dt, 1.0 / 20.0))
        self.last_control_time = now
        with self.speed_lock:
            current_speed_mps = self.speed_mps

        # CHANGED: Predict with latency compensation
        effective_dt = dt + self.avg_vision_latency
        self.kf.predict(current_speed_mps, effective_dt)

        # CHANGED: Use historical points for a more robust measurement
        y_err, psi_err, kappa = self._compute_lane_measurements(
            list(self.historical_lane_points), w, h
        )

        if len(lane_center_points) >= 2:
            self.kf.update(y_err, psi_err, kappa, self.lane_conf)
        y_hat, psi_hat, kappa_hat = self.kf.state()
        scenario = self._classify_driving_scenario()

        # ###############################################################
        # CHANGED: Replaced linear gain scaling with stable Gain Scheduling
        # These values are placeholders and MUST be tuned on the vehicle.
        # ###############################################################
        if current_speed_mps < 4.2:  # Low speed (< 15 km/h)
            # More responsive Kp for tight, low-speed maneuvers.
            kp, ki, kd = (0.95, 0.05, 0.50)
            weights = (self.near_w, self.preview_w, self.heading_w)
        elif current_speed_mps < 11.1:  # Medium speed (15-40 km/h)
            # Reduced Kp to prevent oscillation, increased Kd for damping.
            kp, ki, kd = (0.75, 0.03, 0.65)
            weights = (0.25, 0.55, 0.20)
        else:  # High speed (> 40 km/h)
            # Further reduced Kp for smoothness, high Kd for stability.
            kp, ki, kd = (0.60, 0.01, 0.75)
            weights = (0.2, 0.6, 0.2)  # Look further ahead

        # Special case for sharp curves
        if scenario == "CURVE_DRIVING":
            kp *= 1.1  # Slightly more responsive in curves
            ki = 0.015

        self.pid_controller.update_gains(kp, ki, kd)
        # ###############################################################

        if len(lane_center_points) >= 2:
            near_err = y_hat if not math.isnan(y_hat) else 0.0
            preview_idx = min(len(lane_center_points) - 1, len(lane_center_points) // 2)
            px = lane_center_points[preview_idx][0]
            preview_err = (self.vehicle_center_x - px) / max(1.0, w / 2.0)
            combined_err = (
                weights[0] * near_err
                + weights[1] * preview_err
                + weights[2] * (0.0 if math.isnan(psi_hat) else psi_hat)
            )
        else:
            combined_err = 0.5 * (0.0 if math.isnan(y_hat) else y_hat)
        deadband = 0.005 if scenario == "HIGHWAY_CRUISE" else 0.01
        if abs(combined_err) < deadband:
            combined_err = 0.0

        pid_out = self.pid_controller.update(combined_err, dt)
        steer_ff = self.curv2steer_gain * kappa_hat
        pid_cmd = 0.8 * pid_out + 0.2 * steer_ff

        use_mpc = (
            scenario in ["CURVE_DRIVING", "HIGHWAY_CRUISE"]
            and len(lane_center_points) >= 6
            and self.lane_conf > 0.5
        )
        mpc_cmd = 0.0
        if use_mpc:
            try:
                current_state = [0.0, float(y_hat), float(psi_hat), current_speed_mps]
                ref_path = self._generate_reference_path(
                    current_speed_mps,
                    kappa_hat if scenario == "CURVE_DRIVING" else 0.0,
                    self.mpc_controller.horizon,
                    self.mpc_controller.dt,
                )
                constraints = {"max_steer": self.max_steering_output}
                mpc_cmd = self.mpc_controller.compute_optimal_steering(
                    current_state, ref_path, constraints
                )
            except Exception:
                mpc_cmd = 0.0

        if use_mpc and scenario == "CURVE_DRIVING":
            final_cmd = 0.6 * pid_cmd + 0.4 * mpc_cmd
            mode_text = "PID+MPC(CURVE)"
        elif use_mpc and scenario == "HIGHWAY_CRUISE":
            final_cmd = 0.5 * pid_cmd + 0.5 * mpc_cmd
            mode_text = "PID+MPC(HIGHWAY)"
        else:
            final_cmd = pid_cmd
            mode_text = f"PID({scenario})"

        final_cmd = float(
            np.clip(final_cmd, -self.max_steering_output, self.max_steering_output)
        )
        max_step = self.max_steer_rate * dt
        final_cmd = float(
            np.clip(
                final_cmd,
                self.prev_steering - max_step,
                self.prev_steering + max_step,
            )
        )
        self.steering_angle_filter.append(final_cmd)
        smoothed = float(np.mean(self.steering_angle_filter))
        self.prev_steering = smoothed
        time_since_last_detection = time.time() - self.last_lane_detection_time
        timeout_duration = 1.0
        fade_duration = 1.0
        if time_since_last_detection > timeout_duration:
            fade_factor = max(
                0.0,
                1.0 - (time_since_last_detection - timeout_duration) / fade_duration,
            )
            smoothed *= fade_factor
            mode_text = "FADING-NO_LANE"

        if self.frame_count % 30 == 0:
            print(f"Control - Scenario: {scenario}, Mode: {mode_text}")
            print(
                f"Conf: {self.lane_conf:.2f}, Error: {combined_err:.3f}, "
                f"PID: {pid_cmd:.4f}, MPC: {mpc_cmd:.4f}, Final: {smoothed:.4f}"
            )
            print(
                f"KF State: [{y_hat:.3f}, {psi_hat:.3f}, {kappa_hat:.4f}], "
                f"PID Gains: [P={kp:.2f}, I={ki:.3f}, D={kd:.2f}]"
            )
        return smoothed, mode_text

    def _compute_lane_measurements(self, lane_center_points, w, h):
        """Compute measurements from lane center points"""
        # CHANGED: Check against a higher threshold for robust curvature
        if len(lane_center_points) < 4:
            return float("nan"), float("nan"), float("nan")

        center_x = self.vehicle_center_x
        half = w / 2.0

        # Use only the most recent points for lateral and heading error
        recent_points = lane_center_points[-12:]
        if not recent_points:
            return float("nan"), float("nan"), float("nan")

        near_x, near_y = recent_points[0]
        y_err = (center_x - near_x) / max(1.0, half)
        far_x, far_y = recent_points[-1]
        dy = max(1.0, abs(near_y - far_y))
        dxi = (near_x - far_x) / dy
        psi = -math.atan(dxi)

        # Use all available historical points for stable curvature
        if len(lane_center_points) >= 10:
            pts = np.array(lane_center_points, dtype=np.float64)
            ys = pts[:, 1]
            xs = pts[:, 0]
            coeffs = np.polyfit(ys, xs, 2)
            kappa = float(np.clip(-coeffs[0] * 5e-3, -0.08, 0.08))
        else:
            kappa = 0.0
        return float(y_err), float(psi), kappa

    def steering_angle_to_can_value(self, steering_angle):
        """Convert steering angle to CAN value"""
        normalized = steering_angle / self.max_steering_output
        normalized = max(-1.0, min(1.0, normalized))
        can_value = int((1.0 - normalized) * 50.0)
        can_value = max(0, min(100, can_value))
        return can_value

    def send_can_command(self, steering_angle):
        """Send CAN command based on steering angle"""
        if not self.control_active:
            return
        steering_value = self.steering_angle_to_can_value(steering_angle)
        can_message = [0x00, 0x00, 0x00, 0x00, steering_value, 0x00, 0x00, 0x00]
        enqueue_cmd(can_message)
        if self.frame_count % 30 == 0:
            print(
                f"CAN Command: {can_message} "
                f"(steering angle: {steering_angle:.4f}, hex: 0x{steering_value:02X})"
            )

    def create_visualization(
        self, frame, lane_mask, lane_center_points, steering_command, mode_text
    ):
        """Create enhanced visualization"""
        if lane_mask is None:
            return frame
        vis = frame.copy()
        h, w = frame.shape[:2]
        overlay = np.zeros_like(frame)
        overlay[lane_mask > 0] = [0, 255, 255]
        alpha = 0.2 + 0.3 * self.lane_conf
        vis = cv2.addWeighted(vis, 1.0, overlay, alpha, 0)
        cv2.line(
            vis,
            (self.vehicle_center_x, h),
            (self.vehicle_center_x, int(h * 0.4)),
            (255, 0, 0),
            2,
        )
        if len(lane_center_points) > 1:
            pts = np.array(lane_center_points, dtype=np.int32).reshape((-1, 1, 2))
            color = (0, int(255 * self.lane_conf), int(255 * (1 - self.lane_conf)))
            cv2.polylines(vis, [pts], False, color, 4)
            for i, (x, y) in enumerate(lane_center_points):
                radius = 3 if i % 2 == 0 else 2
                cv2.circle(vis, (int(x), int(y)), radius, (0, 255, 0), -1)
        steering_can_value = self.steering_angle_to_can_value(steering_command)
        cv2.putText(
            vis,
            f"Mode: {mode_text}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Steer: {steering_command:.3f} (0x{steering_can_value:02X})",
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Scenario: {self.current_scenario}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 255, 200),
            2,
        )
        cv2.putText(
            vis,
            f"LaneConf: {self.lane_conf:.2f}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 255, 200),
            2,
        )
        cv2.putText(
            vis,
            f"Control: {'ACTIVE' if self.control_active else 'INACTIVE'}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if self.control_active else (0, 0, 255),
            2,
        )
        r = 50
        center = (w - r - 10, h - r - 10)
        cv2.circle(vis, center, r, (255, 255, 255), 2)
        ang = steering_command * 3.0
        ex = center[0] + int(r * math.sin(ang))
        ey = center[1] - int(r * math.cos(ang))
        cv2.line(vis, center, (ex, ey), (0, 255, 0), 3)
        return vis

    def run(self):
        """Main processing loop"""
        print("Starting Enhanced CAN LKA Controller with MPC (NCNN Version)...")
        print("Controls: 'q' - Quit, 'r' - Reset, 's' - Stop, 'g' - Go")
        target_fps = 30
        frame_time = 1.0 / target_fps
        frame_start = time.time()
        while True:
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to read frame from camera")
                break
            self.frame_count += 1

            # ADDED: Measure vision latency
            vision_start_time = time.time()
            lane_mask = self.detect_lanes(frame)
            vision_latency = time.time() - vision_start_time
            self.vision_latency_filter.append(vision_latency)
            self.avg_vision_latency = np.mean(self.vision_latency_filter)

            lane_pts = self.extract_lane_center_points(lane_mask, frame.shape)
            if lane_pts:
                self.last_lane_center_points = lane_pts
                self.last_lane_detection_time = time.time()
                # ADDED: Update historical points
                self.historical_lane_points.extend(lane_pts)
            else:
                lane_pts = self.last_lane_center_points

            steering, mode_text = self.calculate_enhanced_steering_command(
                lane_pts, frame.shape
            )
            self.send_can_command(steering)
            vis = self.create_visualization(
                frame, lane_mask, lane_pts, steering, mode_text
            )
            cv2.imshow(self.window_name, vis)
            elapsed = time.time() - frame_start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            frame_start = time.time()
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                self._reset_systems()
            elif key == ord("s"):
                self.control_active = False
                print("Control STOPPED")
            elif key == ord("g"):
                self.control_active = True
                print("Control ACTIVATED")
        self.cleanup()

    def _reset_systems(self):
        """Reset all systems"""
        self.pid_controller.reset()
        self.steering_angle_filter.clear()
        self.historical_lane_points.clear()  # ADDED
        self.kf = SimpleLaneKF()
        self.scenario_history.clear()
        self.current_scenario = "NORMAL_DRIVING"
        print("SYSTEM RESET - All controllers reinitialized")

    def cleanup(self):
        """Cleanup resources"""
        self.camera.release()
        cv2.destroyAllWindows()
        print("Enhanced Controller shutdown complete")


def main():
    camera_id = 0
    param_path = "data/weights/yolopv2.param"
    bin_path = "data/weights/yolopv2.bin"
    controller = CANLKAController(
        camera_id=camera_id, param_path=param_path, bin_path=bin_path
    )
    controller.run()


if __name__ == "__main__":
    main()
