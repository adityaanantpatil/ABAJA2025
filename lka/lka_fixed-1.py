import math
import threading
import time
from collections import deque
from threading import Lock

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
    """Simplified Kalman Filter for lane state estimation"""

    def __init__(self):
        # State: [y, psi, kappa] - lateral offset, heading error, curvature

        self.x = np.zeros((3, 1), dtype=np.float64)

        self.P = np.diag([0.3, 0.2, 0.5])

        self.min_dt = 1.0 / 60.0

    def predict(self, v_mps: float, dt: float):
        """Simple prediction step"""

        dt = max(dt, self.min_dt)

        F = np.array(
            [[1.0, v_mps * dt, 0.0], [0.0, 1.0, v_mps * dt], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        Q = np.diag([0.05, 0.05, 0.02])

        self.x = F @ self.x

        self.P = F @ self.P @ F.T + Q

    def update(self, y_error, psi_error, kappa, confidence):
        """Update with vision measurements"""

        if confidence < 0.2:
            return

        R_y = 0.15 * (1.5 - confidence)

        R_psi = 0.20 * (1.5 - confidence)

        R_kappa = 0.25 * (1.5 - confidence)

        H = np.eye(3, dtype=np.float64)

        z = np.array([y_error, psi_error, kappa], dtype=np.float64).reshape(-1, 1)

        R = np.diag([R_y, R_psi, R_kappa])

        y_res = z - (H @ self.x)

        S = H @ self.P @ H.T + R

        K = self.P @ H.T @ np.linalg.pinv(S)

        self.x = self.x + K @ y_res

        I = np.eye(3)

        self.P = (I - K @ H) @ self.P

    def state(self):
        return tuple(float(self.x[i, 0]) for i in range(3))


class PIDController:
    """Enhanced PID controller with adaptive gains"""

    def __init__(self, kp=1.0, ki=0.0, kd=0.0, integral_limit=1.0):
        self.kp, self.ki, self.kd = kp, ki, kd

        self.integral_limit = integral_limit

        self.reset()

    def reset(self):
        self.prev_error, self.integral = 0.0, 0.0

    def update_gains(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd

    def update(self, error, dt):
        proportional = self.kp * error

        self.integral += error * dt

        self.integral = np.clip(
            self.integral, -self.integral_limit, self.integral_limit
        )

        integral = self.ki * self.integral

        derivative = self.kd * (error - self.prev_error) / max(dt, 1e-6)

        self.prev_error = error

        return proportional + integral + derivative


class MPCController:
    """Model Predictive Controller for optimal steering"""

    def __init__(self, horizon=8, control_horizon=2, dt=0.125):
        self.horizon, self.control_horizon, self.dt = horizon, control_horizon, dt

        self.wheelbase = 2.6

    def compute_optimal_steering(self, current_state, reference_path, constraints):
        if not reference_path or len(reference_path) < self.horizon:
            return 0.0

        u0 = np.zeros(self.control_horizon)

        max_steer = constraints.get("max_steer", 0.06)

        bounds = [(-max_steer, max_steer) for _ in range(self.control_horizon)]

        try:
            result = minimize(
                fun=lambda u: self._cost_function(u, current_state, reference_path),
                x0=u0,
                method="SLSQP",
                options={"maxiter": 50, "ftol": 1e-6},
            )

            return float(result.x[0]) if result.success else 0.0

        except:
            return 0.0

    def _cost_function(self, u_sequence, initial_state, reference_path):
        x = np.array(initial_state)

        total_cost = 0.0

        for i in range(self.horizon):
            u = u_sequence[i] if i < self.control_horizon else u_sequence[-1]

            x = self._bicycle_model(x, u, self.dt)

            if i < len(reference_path):
                ref_x, ref_y = reference_path[i]

                tracking_cost = (x[0] - ref_x) ** 2 + (x[1] - ref_y) ** 2

                total_cost += 10.0 * tracking_cost

            if i < self.control_horizon:
                total_cost += 1.0 * u_sequence[i] ** 2

            if i > 0:
                smoothness_cost = (u_sequence[i] - u_sequence[i - 1]) ** 2

                total_cost += 5.0 * smoothness_cost

        return total_cost

    def _bicycle_model(self, state, steering, dt):
        x, y, psi, v = state

        beta = math.atan(0.5 * math.tan(steering))

        x_new = x + v * math.cos(psi + beta) * dt

        y_new = y + v * math.sin(psi + beta) * dt

        psi_new = psi + (v / self.wheelbase) * math.sin(beta) * dt

        return np.array([x_new, y_new, psi_new, v])


class CANLKAController:
    def __init__(
        self,
        camera_id=0,
        param_path="data/weights/yolopv2.param",
        bin_path="data/weights/yolopv2.bin",
    ):
        print("Starting Enhanced CAN-based LKA Controller with MPC (NCNN Version)")

        print("OPTIMIZED FOR JETSON ORIN NANO")

        self.wheelbase_m = 2.6

        self.max_steering_output = 0.7854

        self.max_steer_rate = 0.5

        self.curv2steer_gain = 0.4

        self.STEER_SIGN = 1
        
        self.last_lane_center_points = []

        self.preview_w, self.near_w, self.heading_w = 0.55, 0.35, 0.35

        self.current_scenario = "NORMAL_DRIVING"

        self.scenario_history = deque(maxlen=10)

        # ADDED: Check for CUDA availability for OpenCV

        self.use_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0

        if self.use_cuda:
            print("CUDA is available. Using GPU for pre-processing.")

        else:
            print("CUDA not found. Pre-processing will use CPU.")

        self.camera = cv2.VideoCapture(camera_id)

        # CHANGED: Consider using a lower resolution to boost performance

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)

        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.camera.set(cv2.CAP_PROP_FPS, 30)

        self.param_path, self.bin_path, self.img_size = param_path, bin_path, 640

        self.load_model()

        self.frame_count = 0

        self.vehicle_center_x = None

        self.historical_lane_points = deque(maxlen=50)

        self.lane_conf = 0.0

        self.prev_steering = 0.0

        self.control_active = True

        self.vision_latency_filter = deque(maxlen=10)

        self.avg_vision_latency = 0.05

        self.pid_controller = PIDController(
            kp=1.0, ki=0.02, kd=0.45, integral_limit=0.12
        )

        self.mpc_controller = MPCController(horizon=12, control_horizon=2, dt=0.125)

        self.kf = SimpleLaneKF()

        self.steering_angle_filter = deque(maxlen=2)

        self.speed_mps = 0.0

        self.speed_lock = Lock()

        self.gnss_thread = threading.Thread(
            target=self._gnss_reader_thread, daemon=True
        )

        self.gnss_thread.start()

        # ADDED: Threading for pipeline decoupling

        self.running = True

        self.latest_frame = None

        self.frame_lock = Lock()

        self.latest_lane_pts = []

        self.latest_frame_shape = (720, 1280)

        self.vision_data_lock = Lock()

        self.frame_reader_thread = threading.Thread(
            target=self._frame_reader_thread, daemon=True
        )

        self.controller_thread = threading.Thread(
            target=self._controller_thread, daemon=True
        )

        self.window_name = "Enhanced CAN LKA Controller with MPC (NCNN)"

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        cv2.resizeWindow(self.window_name, 1280, 720)

    # ADDED: Frame reader thread

    def _frame_reader_thread(self):
        """Dedicated thread to continuously read frames from the camera."""

        print("Frame reader thread started.")

        while self.running:
            ret, frame = self.camera.read()

            if ret:
                with self.frame_lock:
                    self.latest_frame = frame

            else:
                # Sleep briefly to prevent a tight loop on read failure

                time.sleep(0.01)

        print("Frame reader thread stopped.")

    # ADDED: Controller thread

    def _controller_thread(self):
        """Dedicated thread for running control logic at a fixed rate."""

        print("Controller thread started.")

        # Run controller at 50 Hz

        control_interval = 1.0 / 50.0

        while self.running:
            start_time = time.time()

            with self.vision_data_lock:
                lane_pts = self.latest_lane_pts

                frame_shape = self.latest_frame_shape

            steering, mode_text = self.calculate_enhanced_steering_command(
                lane_pts, frame_shape
            )

            if self.control_active:
                self.send_can_command(steering)

            # Store computed values for visualization in the main thread

            self.steering_for_vis = steering

            self.mode_text_for_vis = mode_text

            elapsed = time.time() - start_time

            sleep_time = control_interval - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

        print("Controller thread stopped.")

    def _gnss_reader_thread(self):
        try:
            port, baud = "/dev/ttyTHS1", 115200

            with serial.Serial(port, baud, timeout=1) as ser:
                print(f"GNSS thread started on {port}.")

                while self.running:
                    line = ser.readline().decode(errors="ignore").strip()

                    if line.startswith("$GNRMC"):
                        speed_kmh = parse_rmc(line)

                        if speed_kmh is not None:
                            with self.speed_lock:
                                self.speed_mps = speed_kmh / 3.6

        except Exception as e:
            print(f"Error in GNSS thread: {e}")

        print("GNSS thread stopped.")

    def _generate_reference_path(self, speed, curvature, horizon, dt):
        ref_path = []

        if abs(curvature) < 1e-4:
            for i in range(1, horizon + 1):
                ref_path.append((i * speed * dt, 0.0))

            return ref_path

        radius = 1.0 / curvature

        for i in range(1, horizon + 1):
            distance = i * speed * dt

            theta = distance / radius

            x, y = radius * math.sin(theta), radius * (1.0 - math.cos(theta))

            ref_path.append((x, y))

        return ref_path

    def load_model(self):
        print(f"Loading YOLOPv2 NCNN model from {self.param_path}")

        self.model = ncnn.Net()

        self.model.opt.use_vulkan_compute = True

        self.model.load_param(self.param_path)

        self.model.load_model(self.bin_path)

        print("YOLOPv2 NCNN model loaded successfully")

    # CHANGED: Updated to use CUDA if available

    def preprocess_frame(self, frame):
        h, w, _ = frame.shape

        scale = min(self.img_size / h, self.img_size / w)

        new_h, new_w = int(h * scale), int(w * scale)

        y_offset = (self.img_size - new_h) // 2

        x_offset = (self.img_size - new_w) // 2

        if self.use_cuda:
            frame_gpu = cv2.cuda_GpuMat()

            frame_gpu.upload(frame)

            resized_gpu = cv2.cuda.resize(frame_gpu, (new_w, new_h))

            padded_gpu = cv2.cuda.copyMakeBorder(
                resized_gpu,
                y_offset,
                self.img_size - new_h - y_offset,
                x_offset,
                self.img_size - new_w - x_offset,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )

            padded = padded_gpu.download()

        else:
            resized = cv2.resize(frame, (new_w, new_h))

            padded = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)

            padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

        mat_in = ncnn.Mat.from_pixels(
            padded, ncnn.Mat.PixelType.PIXEL_BGR, self.img_size, self.img_size
        )

        mat_in.substract_mean_normalize([], [1 / 255.0, 1 / 255.0, 1 / 255.0])

        return mat_in, scale, (x_offset, y_offset)

    def detect_lanes(self, frame):
        mat_in, scale, offsets = self.preprocess_frame(frame)

        ex = self.model.create_extractor()

        ex.input("images", mat_in)

        _, lane_output = ex.extract("769")

        return self.process_lane_output(lane_output, frame.shape, scale, offsets)

    def process_lane_output(self, lane_output, original_shape, scale, offsets):
        # --- FIX STARTS HERE ---
        # Squeeze the array to remove leading dimensions of size 1 (e.g., from 1x1xHxW to HxW)
        # This is a much safer way to get the 2D mask.
        lane_np = np.squeeze(np.array(lane_output))
        # --- FIX ENDS HERE ---

        # The rest of the function remains the same
        lane_np = 1 / (1 + np.exp(-lane_np))
        binary_mask = (lane_np > 0.3).astype(np.uint8)
        x_offset, y_offset = offsets
        scaled_h = int(original_shape[0] * scale)
        scaled_w = int(original_shape[1] * scale)

        # This slice will now work correctly on the 2D binary_mask
        relevant = binary_mask[
            y_offset : y_offset + scaled_h, x_offset : x_offset + scaled_w
        ]
        final = cv2.resize(relevant, (original_shape[1], original_shape[0]))
        h, w = final.shape
        bottom_region = final[int(h * 0.7) :, :]
        self.lane_conf = np.count_nonzero(bottom_region) / max(1, bottom_region.size)
        return self.extract_ego_lanes(final)

    def extract_ego_lanes(self, lane_mask):
        h, w = lane_mask.shape

        thresh = int(h * 0.6)

        limited = np.zeros_like(lane_mask)

        limited[thresh:, :] = lane_mask[thresh:, :]

        labeled, count = ndimage.label(limited)

        if count == 0:
            return np.zeros_like(lane_mask)

        center_x = w // 2

        comps = []

        for i in range(1, count + 1):
            ys, xs = np.where(labeled == i)

            if ys.size > 50 and ys.mean() >= thresh:
                cx = xs.mean()

                comps.append((i, cx, abs(cx - center_x), ys.size))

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
        if not lane_mask.any():
            return []

        h, w = frame_shape[:2]

        if self.vehicle_center_x is None:
            self.vehicle_center_x = w // 2

        num_samples = 12

        y_levels = np.linspace(h - 15, int(h * 0.5), num=num_samples, dtype=int)

        points = []

        contours, _ = cv2.findContours(
            lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = [c for c in contours if cv2.contourArea(c) > 40]

        for y in y_levels:
            intersections = []

            for c in valid_contours:
                for point in c.reshape(-1, 2):
                    if abs(point[1] - y) < 10:
                        intersections.append(point[0])

            if not intersections:
                continue

            left_points = [p for p in intersections if p < self.vehicle_center_x]

            right_points = [p for p in intersections if p >= self.vehicle_center_x]

            if left_points and right_points:
                lx, rx = max(left_points), min(right_points)

                center_x = (lx + rx) / 2

                points.append((center_x, y))

        return points

    def _classify_driving_scenario(self):
        if self.lane_conf < 0.3:
            scenario = "POOR_VISIBILITY"

        elif abs(self.kf.x[2, 0]) > 0.008:
            scenario = "CURVE_DRIVING"

        elif self.speed_mps > 11.1:
            scenario = "HIGHWAY_CRUISE"

        else:
            scenario = "NORMAL_DRIVING"

        self.scenario_history.append(scenario)

        if len(self.scenario_history) >= 5:
            scenario_counts = {
                s: list(self.scenario_history).count(s)
                for s in set(self.scenario_history)
            }

            self.current_scenario = max(scenario_counts, key=scenario_counts.get)

        else:
            self.current_scenario = scenario

        return self.current_scenario

    def calculate_enhanced_steering_command(self, lane_center_points, frame_shape):
        # This function remains largely the same, but now it's called

        # from the dedicated controller thread.

        # It relies on the main thread to update lane_center_points.

        h, w = frame_shape

        now = time.time()

        # dt is now managed by the fixed-rate controller thread

        dt = 1.0 / 50.0

        with self.speed_lock:
            current_speed_mps = self.speed_mps

        effective_dt = dt + self.avg_vision_latency

        self.kf.predict(current_speed_mps, effective_dt)

        y_err, psi_err, kappa = self._compute_lane_measurements(
            list(self.historical_lane_points), w, h
        )

        if len(lane_center_points) >= 2:
            self.kf.update(y_err, psi_err, kappa, self.lane_conf)

        y_hat, psi_hat, kappa_hat = self.kf.state()

        scenario = self._classify_driving_scenario()

        if current_speed_mps < 4.2:
            kp, ki, kd = (0.95, 0.05, 0.50)

            weights = (self.near_w, self.preview_w, self.heading_w)

        elif current_speed_mps < 11.1:
            kp, ki, kd = (0.75, 0.03, 0.65)

            weights = (0.25, 0.55, 0.20)

        else:
            kp, ki, kd = (0.60, 0.01, 0.75)

            weights = (0.2, 0.6, 0.2)

        if scenario == "CURVE_DRIVING":
            kp *= 1.1

            ki = 0.015

        self.pid_controller.update_gains(kp, ki, kd)

        if len(lane_center_points) >= 2:
            near_err = y_hat if not math.isnan(y_hat) else 0.0

            preview_idx = min(len(lane_center_points) - 1, len(lane_center_points) // 2)

            preview_err = (
                self.vehicle_center_x - lane_center_points[preview_idx][0]
            ) / max(1.0, w / 2.0)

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

                mpc_cmd = self.mpc_controller.compute_optimal_steering(
                    current_state, ref_path, {"max_steer": self.max_steering_output}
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

        final_cmd = np.clip(
            final_cmd, -self.max_steering_output, self.max_steering_output
        )

        max_step = self.max_steer_rate * dt

        final_cmd = np.clip(
            final_cmd, self.prev_steering - max_step, self.prev_steering + max_step
        )

        self.steering_angle_filter.append(final_cmd)

        smoothed = float(np.mean(self.steering_angle_filter))

        self.prev_steering = smoothed

        return smoothed, mode_text

    def _compute_lane_measurements(self, lane_center_points, w, h):
        if len(lane_center_points) < 4:
            return float("nan"), float("nan"), float("nan")

        recent_points = lane_center_points[-12:]

        if not recent_points:
            return float("nan"), float("nan"), float("nan")

        near_x, near_y = recent_points[0]

        y_err = (self.vehicle_center_x - near_x) / max(1.0, w / 2.0)

        far_x, far_y = recent_points[-1]

        psi = -math.atan((near_x - far_x) / max(1.0, abs(near_y - far_y)))

        if len(lane_center_points) >= 10:
            pts = np.array(lane_center_points, dtype=np.float64)

            coeffs = np.polyfit(pts[:, 1], pts[:, 0], 2)

            kappa = float(np.clip(-coeffs[0] * 5e-3, -0.08, 0.08))

        else:
            kappa = 0.0

        return float(y_err), float(psi), kappa

    def steering_angle_to_can_value(self, steering_angle):
        normalized = np.clip(steering_angle / self.max_steering_output, -1.0, 1.0)

        can_value = int((1.0 - normalized) * 50.0)

        return np.clip(can_value, 0, 100)

    def send_can_command(self, steering_angle):
        steering_value = self.steering_angle_to_can_value(steering_angle)

        can_message = [0x00, 0x00, 0x00, 0x00, steering_value, 0x00, 0x00, 0x00]

        enqueue_cmd(can_message)

    def create_visualization(
        self, frame, lane_mask, lane_center_points, steering_command, mode_text
    ):
        vis = frame.copy()

        if lane_mask is not None and lane_mask.any():
            overlay = np.zeros_like(frame)

            overlay[lane_mask > 0] = [0, 255, 255]

            alpha = 0.2 + 0.3 * self.lane_conf

            vis = cv2.addWeighted(vis, 1.0, overlay, alpha, 0)

        h, w, _ = vis.shape

        cv2.line(vis, (w // 2, h), (w // 2, int(h * 0.4)), (255, 0, 0), 2)

        if len(lane_center_points) > 1:
            pts = np.array(lane_center_points, dtype=np.int32).reshape((-1, 1, 2))

            color = (0, int(255 * self.lane_conf), int(255 * (1 - self.lane_conf)))

            cv2.polylines(vis, [pts], False, color, 4)

        # Display info

        steering_can = self.steering_angle_to_can_value(steering_command)

        info_text = [
            f"Mode: {mode_text}",
            f"Steer: {steering_command:.3f} (0x{steering_can:02X})",
            f"Scenario: {self.current_scenario}",
            f"LaneConf: {self.lane_conf:.2f}",
            f"Control: {'ACTIVE' if self.control_active else 'INACTIVE'}",
        ]

        for i, text in enumerate(info_text):
            cv2.putText(
                vis,
                text,
                (20, 30 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255) if i == 0 else (255, 255, 255),
                2,
            )

        return vis

    def run(self):
        print("Starting Enhanced CAN LKA Controller...")

        print("Controls: 'q' - Quit, 'r' - Reset, 's' - Stop, 'g' - Go")

        self.frame_reader_thread.start()

        # Wait for the first frame to be captured

        while self.latest_frame is None:
            time.sleep(0.1)

        print("First frame received. Starting controller.")

        # Initialize some variables used for visualization

        self.steering_for_vis = 0.0

        self.mode_text_for_vis = "STARTING"

        self.last_lane_detection_time = time.time()

        self.controller_thread.start()

        last_vis_frame = self.latest_frame.copy()

        while self.running:
            with self.frame_lock:
                if self.latest_frame is None:
                    continue

                frame = self.latest_frame.copy()

            vision_start_time = time.time()

            lane_mask = self.detect_lanes(frame)

            vision_latency = time.time() - vision_start_time

            self.vision_latency_filter.append(vision_latency)

            self.avg_vision_latency = np.mean(self.vision_latency_filter)

            lane_pts = self.extract_lane_center_points(lane_mask, frame.shape)

            if lane_pts:
                # If lanes are found, update everything
                self.last_lane_center_points = lane_pts
                self.historical_lane_points.extend(lane_pts)
                self.last_lane_detection_time = time.time()
            else:
                # If no lanes are found, fall back to the last good detection
                lane_pts = self.last_lane_center_points

            # Update shared data for the controller thread
            with self.vision_data_lock:
                # Pass the guaranteed list 'lane_pts' to the controller thread
                self.latest_lane_pts = lane_pts
                self.latest_frame_shape = frame.shape[:2]

            vis = self.create_visualization(
                frame,
                lane_mask,
                lane_pts,
                self.steering_for_vis,
                self.mode_text_for_vis,
            )

            cv2.imshow(self.window_name, vis)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                self.running = False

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
        self.pid_controller.reset()

        self.steering_angle_filter.clear()

        self.historical_lane_points.clear()

        self.kf = SimpleLaneKF()

        self.scenario_history.clear()

        self.current_scenario = "NORMAL_DRIVING"

        print("SYSTEM RESET - All controllers reinitialized")

    def cleanup(self):
        print("Shutting down...")

        self.running = False

        self.frame_reader_thread.join(timeout=1)

        self.controller_thread.join(timeout=1)

        self.gnss_thread.join(timeout=1)

        self.camera.release()

        cv2.destroyAllWindows()

        print("Enhanced Controller shutdown complete")


def main():
    camera_id = 0  # Use 0 for /dev/video0, or check your device

    param_path = "data/weights/yolopv2.param"

    bin_path = "data/weights/yolopv2.bin"

    controller = CANLKAController(
        camera_id=camera_id, param_path=param_path, bin_path=bin_path
    )

    controller.run()


if __name__ == "__main__":
    main()
