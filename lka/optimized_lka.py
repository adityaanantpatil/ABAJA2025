#!/usr/bin/env python3
# Jetson Orin Nano Optimized CAN-based LKA Controller
# Maximum performance optimizations for embedded deployment

import math
import threading
import time
from collections import deque
import os

import cv2
import ncnn
import numpy as np
import serial
from scipy import ndimage
import numba
from numba import cuda, float32, jit

from can_communication import enqueue_cmd

# Jetson performance optimizations
os.environ['OPENCV_VIDEOIO_PRIORITY_GSTREAMER'] = '0'  # Use V4L2 for better performance
os.environ['NUMBA_ENABLE_CUDASIM'] = '0'
os.environ['NUMBA_CUDA_DEBUGINFO'] = '0'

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

# Ultra-fast CPU-only MPC using numba
@numba.jit(nopython=True, fastmath=True, cache=True)
def fast_bicycle_model_predict(x, y, psi, v, steering, dt, wheelbase):
    """Fast bicycle model prediction"""
    beta = math.atan(0.5 * math.tan(steering))
    x_new = x + v * math.cos(psi + beta) * dt
    y_new = y + v * math.sin(psi + beta) * dt
    psi_new = psi + (v / wheelbase) * math.sin(beta) * dt
    return x_new, y_new, psi_new

@numba.jit(nopython=True, fastmath=True, cache=True)
def fast_mpc_cost_function(steering_sequence, x0, y0, psi0, v, ref_path, 
                          horizon, dt, wheelbase):
    """Ultra-fast MPC cost calculation"""
    total_cost = 0.0
    x, y, psi = x0, y0, psi0
    
    for i in range(horizon):
        # Get steering input (hold last value if needed)
        if i < len(steering_sequence):
            steering = steering_sequence[i]
        else:
            steering = steering_sequence[-1] if len(steering_sequence) > 0 else 0.0
            
        # Predict next state
        x, y, psi = fast_bicycle_model_predict(x, y, psi, v, steering, dt, wheelbase)
        
        # Reference tracking cost (simplified)
        if i < len(ref_path):
            ref_x, ref_y = ref_path[i][0], ref_path[i][1]
            tracking_cost = (x - ref_x) ** 2 + (y - ref_y) ** 2
            total_cost += 10.0 * tracking_cost
        
        # Control effort penalty
        total_cost += 0.5 * steering ** 2
        
        # Control smoothness (if not first iteration)
        if i > 0 and i < len(steering_sequence):
            prev_steering = steering_sequence[i-1] if i > 0 else 0.0
            smoothness_cost = (steering - prev_steering) ** 2
            total_cost += 2.0 * smoothness_cost
    
    return total_cost

@numba.jit(nopython=True, fastmath=True, cache=True)
def fast_polyfit_curvature(x_vals, y_vals, n_points):
    """Ultra-fast curvature estimation using finite differences"""
    if n_points < 5:
        return 0.0
    
    # Use center points for more stable curvature estimate
    mid_start = max(0, n_points // 4)
    mid_end = min(n_points, 3 * n_points // 4)
    
    if mid_end - mid_start < 3:
        return 0.0
    
    # Simple second derivative approximation
    total_curvature = 0.0
    count = 0
    
    for i in range(mid_start + 1, mid_end - 1):
        if i >= 1 and i < n_points - 1:
            # Second derivative approximation
            d2y = y_vals[i+1] - 2.0 * y_vals[i] + y_vals[i-1]
            dx = max(1.0, abs(x_vals[i+1] - x_vals[i-1]))
            curvature = d2y / (dx * dx)
            total_curvature += curvature
            count += 1
    
    if count > 0:
        avg_curvature = total_curvature / count
        return max(-0.05, min(0.05, avg_curvature * 0.001))  # Scale and limit
    
    return 0.0

class UltraFastKalmanFilter:
    """Minimal Kalman Filter optimized for Jetson"""
    
    def __init__(self):
        # State: [y, psi, kappa]
        self.state = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.P = np.array([0.3, 0.2, 0.5], dtype=np.float32)  # Diagonal covariance only
        self.Q = np.array([0.05, 0.05, 0.02], dtype=np.float32)  # Process noise
        
    def predict(self, v_mps, dt):
        """Simplified prediction step"""
        dt = max(dt, 1.0/60.0)
        # Simple kinematic model
        self.state[0] += self.state[1] * v_mps * dt  # y += psi * v * dt
        self.state[1] += self.state[2] * v_mps * dt  # psi += kappa * v * dt
        
        # Update diagonal covariance
        self.P += self.Q * dt
        
    def update(self, y_meas, psi_meas, kappa_meas, confidence):
        """Simplified update step"""
        if confidence < 0.2:
            return
            
        # Simple gain calculation (diagonal only)
        conf_factor = 1.5 - confidence
        R = np.array([0.15 * conf_factor, 0.20 * conf_factor, 0.25 * conf_factor])
        
        # Simplified Kalman gain (element-wise)
        K = self.P / (self.P + R)
        
        # Update state
        measurements = np.array([y_meas, psi_meas, kappa_meas])
        self.state += K * (measurements - self.state)
        
        # Update covariance (diagonal)
        self.P *= (1.0 - K)
        
    def get_state(self):
        return float(self.state[0]), float(self.state[1]), float(self.state[2])

class JetsonOptimizedMPCController:
    """Ultra-lightweight MPC controller for Jetson"""

    def __init__(self, horizon=6, control_horizon=2, dt=0.15):  # Increased dt for speed
        self.horizon = horizon
        self.control_horizon = control_horizon
        self.dt = dt
        self.wheelbase = 2.6
        
        # Pre-allocate arrays
        self.steering_candidates = np.linspace(-0.06, 0.06, 12, dtype=np.float32)  # Reduced candidates
        self.ref_path_buffer = np.zeros((horizon, 2), dtype=np.float32)
        
        # Last optimal solution for warm start
        self.last_optimal_sequence = np.zeros(control_horizon, dtype=np.float32)

    def compute_optimal_steering(self, current_state, reference_path, constraints):
        """Ultra-fast MPC using grid search with warm start"""
        if not reference_path or len(reference_path) < 2:
            return 0.0

        max_steer = constraints.get("max_steer", 0.06)
        x0, y0, psi0, v = current_state
        
        # Prepare reference path
        ref_path_array = []
        for i in range(min(self.horizon, len(reference_path))):
            ref_path_array.append((reference_path[i][0], reference_path[i][1]))
        
        # Extend reference path if needed
        if len(ref_path_array) < self.horizon:
            last_point = ref_path_array[-1] if ref_path_array else (0.0, 0.0)
            for i in range(len(ref_path_array), self.horizon):
                ref_path_array.append(last_point)
        
        best_cost = float('inf')
        best_steering = 0.0
        
        # Try warm start first (previous solution shifted)
        if np.any(self.last_optimal_sequence != 0):
            warm_start_sequence = np.roll(self.last_optimal_sequence, -1)
            warm_start_sequence[-1] = warm_start_sequence[-2]  # Extend last value
            
            cost = fast_mpc_cost_function(
                warm_start_sequence, x0, y0, psi0, v, 
                ref_path_array, self.horizon, self.dt, self.wheelbase
            )
            
            if cost < best_cost:
                best_cost = cost
                best_steering = warm_start_sequence[0]
                self.last_optimal_sequence = warm_start_sequence
        
        # Grid search with reduced candidates
        search_candidates = self.steering_candidates[::2]  # Every other candidate
        for steering1 in search_candidates:
            for steering2 in search_candidates[::2]:  # Even more sparse for second control
                sequence = np.array([steering1, steering2], dtype=np.float32)
                
                cost = fast_mpc_cost_function(
                    sequence, x0, y0, psi0, v, 
                    ref_path_array, self.horizon, self.dt, self.wheelbase
                )
                
                if cost < best_cost:
                    best_cost = cost
                    best_steering = steering1
                    self.last_optimal_sequence[:len(sequence)] = sequence
        
        return float(np.clip(best_steering, -max_steer, max_steer))

class JetsonCANLKAController:
    def __init__(self, camera_id=0, param_path="data/weights/yolopv2.param", 
                 bin_path="data/weights/yolopv2.bin"):
        print("Starting Jetson Optimized CAN-based LKA Controller")

        # Vehicle parameters
        self.wheelbase_m = 2.6
        self.max_steering_output = 0.7854
        self.max_steer_rate = 0.4  # Reduced for stability
        self.curv2steer_gain = 0.35
        self.STEER_SIGN = +1

        # Adaptive control weights
        self.preview_w = 0.6
        self.near_w = 0.3
        self.heading_w = 0.1

        # Jetson-optimized camera setup
        self.camera = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)  # Reduced resolution
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        self.camera.set(cv2.CAP_PROP_FPS, 25)  # Reduced FPS for stability
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

        # Model setup
        self.param_path = param_path
        self.bin_path = bin_path
        self.img_size = 640
        self.load_model()

        # Minimal state tracking
        self.frame_count = 0
        self.vehicle_center_x = None
        self.last_lane_center_points = []
        self.historical_lane_points = deque(maxlen=15)  # Further reduced
        self.lane_conf = 0.0
        self.prev_steering = 0.0
        self.last_control_time = time.time()
        self.control_active = True
        self.last_lane_detection_time = time.time()

        # Ultra-fast controllers
        self.pid_controller = PIDController(kp=0.8, ki=0.01, kd=0.3, integral_limit=0.1)
        self.mpc_controller = JetsonOptimizedMPCController(horizon=5, control_horizon=2, dt=0.2)
        self.kf = UltraFastKalmanFilter()
        
        # Minimal filtering
        self.steering_filter = deque(maxlen=2)
        self.vision_times = deque(maxlen=3)

        # Speed tracking
        self.speed_mps = 0.0
        self.speed_lock = threading.Lock()
        self.gnss_thread = threading.Thread(target=self._gnss_reader_thread, daemon=True)
        self.gnss_thread.start()

        # Minimal visualization
        self.show_visualization = True
        if self.show_visualization:
            self.window_name = "Jetson LKA"
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 480, 270)  # Very small window

    def load_model(self):
        """Load NCNN model with Jetson optimizations"""
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = True  # Enable GPU acceleration
        self.net.opt.num_threads = 4  # Limit threads for Jetson
        
        if not os.path.exists(self.param_path) or not os.path.exists(self.bin_path):
            print(f"Model files not found: {self.param_path}, {self.bin_path}")
            return False
            
        self.net.load_param(self.param_path)
        self.net.load_model(self.bin_path)
        print("NCNN model loaded successfully with GPU acceleration")
        return True

    def detect_lanes(self, frame):
        """Optimized lane detection for Jetson"""
        # Resize for faster processing
        if frame.shape[0] > 540:
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
        
        h, w = frame.shape[:2]
        
        # Skip some frames for performance
        if self.frame_count % 2 == 0:  # Process every other frame
            # Preprocess
            input_frame = cv2.resize(frame, (self.img_size, self.img_size))
            input_frame = input_frame.astype(np.float32) / 255.0
            input_frame = (input_frame - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            
            # Create NCNN mat
            mat_in = ncnn.Mat.from_pixels(
                (input_frame * 255).astype(np.uint8), 
                ncnn.Mat.PixelType.PIXEL_RGB, 
                self.img_size, 
                self.img_size
            )
            
            # Inference
            ex = self.net.create_extractor()
            ex.input("input", mat_in)
            ret, mat_out = ex.extract("output")
            
            if ret == 0:
                # Extract lane segmentation
                output = np.array(mat_out).reshape((3, self.img_size, self.img_size))
                lane_seg = output[1]  # Lane segmentation channel
                
                # Resize back and apply threshold
                self.cached_lane_mask = cv2.resize(
                    (lane_seg > 0.3).astype(np.uint8) * 255, 
                    (w, h), 
                    interpolation=cv2.INTER_NEAREST
                )
            else:
                # Use cached result if inference fails
                if hasattr(self, 'cached_lane_mask'):
                    pass  # Use existing cached_lane_mask
                else:
                    self.cached_lane_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            # Use cached result for skipped frames
            if not hasattr(self, 'cached_lane_mask'):
                self.cached_lane_mask = np.zeros((h, w), dtype=np.uint8)
        
        return self.cached_lane_mask

    def extract_lane_center_points(self, lane_mask, frame_shape):
        """Ultra-fast lane center extraction"""
        h, w = frame_shape[:2]
        if self.vehicle_center_x is None:
            self.vehicle_center_x = w / 2

        lane_points = []
        
        # Fixed: Ensure y_positions stay within bounds
        start_y = int(h * 0.6)
        step = max(1, h // 15)
        y_positions = range(start_y, h, step)
        
        for y in y_positions:
            if y >= h:  # Safety check
                break
                
            row = lane_mask[y, :]
            lane_pixels = np.where(row > 128)[0]
            
            if len(lane_pixels) > 10:  # Minimum threshold
                # Simple center calculation
                center_x = float(np.mean(lane_pixels))
                lane_points.append((center_x, float(y)))
                
        # Update confidence based on points found
        expected_points = len(y_positions)
        if expected_points > 0:
            self.lane_conf = min(1.0, len(lane_points) / (expected_points * 0.6))
        else:
            self.lane_conf = 0.0
            
        return lane_points

    def _compute_lane_measurements(self, lane_center_points, w, h):
        """Fast measurement computation"""
        if len(lane_center_points) < 3:
            return 0.0, 0.0, 0.0

        center_x = self.vehicle_center_x
        half_width = w / 2.0

        # Use recent points only
        recent_points = lane_center_points[-6:]  # Even fewer points
        if len(recent_points) < 2:
            return 0.0, 0.0, 0.0

        # Lateral error
        near_x = recent_points[0][0]
        y_err = (center_x - near_x) / max(1.0, half_width)

        # Heading error
        if len(recent_points) >= 2:
            far_x = recent_points[-1][0]
            near_y = recent_points[0][1]
            far_y = recent_points[-1][1]
            dy = max(1.0, abs(far_y - near_y))
            psi = -math.atan((near_x - far_x) / dy)
        else:
            psi = 0.0

        # Fast curvature
        if len(lane_center_points) >= 5:
            points_array = np.array(lane_center_points[-10:])  # Use fewer points
            if len(points_array) >= 5:
                kappa = fast_polyfit_curvature(
                    points_array[:, 1], points_array[:, 0], len(points_array)
                )
            else:
                kappa = 0.0
        else:
            kappa = 0.0

        return float(y_err), float(psi), float(kappa)

    def _classify_driving_scenario(self):
        """Simplified scenario classification"""
        if len(self.historical_lane_points) < 5:
            return "NORMAL_DRIVING"
            
        recent_points = list(self.historical_lane_points)[-10:]
        if len(recent_points) < 5:
            return "NORMAL_DRIVING"
            
        # Simple curvature check
        points_array = np.array(recent_points)
        if len(points_array) >= 5:
            curvature = abs(fast_polyfit_curvature(
                points_array[:, 1], points_array[:, 0], len(points_array)
            ))
            if curvature > 0.015:  # Higher threshold
                return "CURVE_DRIVING"
                
        return "NORMAL_DRIVING"

    def _generate_reference_path(self, v_mps, kappa, horizon, dt):
        """Fast reference path generation"""
        path = []
        x, y = 0.0, 0.0
        psi = kappa * v_mps * dt  # Simple approximation
        
        for i in range(horizon):
            path.append((x, y))
            x += v_mps * dt * math.cos(psi)
            y += v_mps * dt * math.sin(psi)
            psi += kappa * v_mps * dt
            
        return path

    def calculate_enhanced_steering_command(self, lane_center_points, frame_shape):
        """Jetson-optimized steering calculation"""
        h, w = frame_shape[:2]
        now = time.time()
        dt = now - self.last_control_time
        dt = max(1.0/30.0, min(dt, 1.0/15.0))  # Clamp dt
        self.last_control_time = now
        
        with self.speed_lock:
            current_speed_mps = self.speed_mps

        # Fast prediction
        self.kf.predict(current_speed_mps, dt)

        # Fast measurement
        y_err, psi_err, kappa = self._compute_lane_measurements(
            list(self.historical_lane_points), w, h
        )

        if len(lane_center_points) >= 2:
            self.kf.update(y_err, psi_err, kappa, self.lane_conf)
            
        y_hat, psi_hat, kappa_hat = self.kf.get_state()
        
        # Simplified scenario detection
        scenario = self._classify_driving_scenario()

        # Fast gain scheduling
        if current_speed_mps < 5.0:
            kp, ki, kd = 0.8, 0.02, 0.3
            weights = (0.4, 0.5, 0.1)
        else:
            kp, ki, kd = 0.6, 0.01, 0.4
            weights = (0.3, 0.6, 0.1)

        self.pid_controller.update_gains(kp, ki, kd)

        # Error calculation
        if len(lane_center_points) >= 2:
            near_err = y_hat
            preview_idx = min(len(lane_center_points) - 1, len(lane_center_points) // 3)
            px = lane_center_points[preview_idx][0]
            preview_err = (self.vehicle_center_x - px) / max(1.0, w / 2.0)
            combined_err = (
                weights[0] * near_err + 
                weights[1] * preview_err + 
                weights[2] * psi_hat
            )
        else:
            combined_err = 0.5 * y_hat

        # Apply deadband
        if abs(combined_err) < 0.01:
            combined_err = 0.0

        # PID control
        pid_out = self.pid_controller.update(combined_err, dt)
        steer_ff = self.curv2steer_gain * kappa_hat
        pid_cmd = 0.85 * pid_out + 0.15 * steer_ff

        # Use MPC sparingly (only every 5th frame in curves)
        use_mpc = (
            scenario == "CURVE_DRIVING" and 
            len(lane_center_points) >= 4 and
            self.lane_conf > 0.7 and
            self.frame_count % 5 == 0  # Every 5th frame only
        )
        
        if use_mpc:
            try:
                current_state = [0.0, float(y_hat), float(psi_hat), current_speed_mps]
                ref_path = self._generate_reference_path(
                    current_speed_mps, kappa_hat, 
                    self.mpc_controller.horizon, self.mpc_controller.dt
                )
                constraints = {"max_steer": self.max_steering_output}
                mpc_cmd = self.mpc_controller.compute_optimal_steering(
                    current_state, ref_path, constraints
                )
                final_cmd = 0.8 * pid_cmd + 0.2 * mpc_cmd  # Less MPC influence
                mode_text = "PID+MPC"
            except:
                final_cmd = pid_cmd
                mode_text = "PID-ONLY"
        else:
            final_cmd = pid_cmd
            mode_text = f"PID({scenario})"

        # Apply constraints
        final_cmd = float(np.clip(final_cmd, -self.max_steering_output, self.max_steering_output))
        
        # Rate limiting
        max_step = self.max_steer_rate * dt
        final_cmd = float(np.clip(
            final_cmd, 
            self.prev_steering - max_step,
            self.prev_steering + max_step
        ))
        
        # Minimal filtering
        self.steering_filter.append(final_cmd)
        smoothed = float(np.mean(self.steering_filter))
        self.prev_steering = smoothed

        # Timeout handling
        time_since_detection = time.time() - self.last_lane_detection_time
        if time_since_detection > 0.8:  # Shorter timeout
            fade_factor = max(0.0, 1.0 - (time_since_detection - 0.8) / 0.5)
            smoothed *= fade_factor
            mode_text = "FADING"

        # Reduced debug output
        if self.frame_count % 90 == 0:  # Every 3 seconds
            print(f"Jetson LKA - {scenario} | {mode_text} | Conf:{self.lane_conf:.2f} | Cmd:{smoothed:.3f}")

        return smoothed, mode_text

    def _gnss_reader_thread(self):
        """GNSS speed reader thread"""
        try:
            with serial.Serial("/dev/ttyUSB0", 9600, timeout=1) as ser:
                while True:
                    try:
                        line = ser.readline().decode("ascii", errors="ignore").strip()
                        if line.startswith("$GPRMC"):
                            speed_kmh = parse_rmc(line)
                            if speed_kmh is not None:
                                with self.speed_lock:
                                    self.speed_mps = speed_kmh / 3.6
                    except:
                        pass
                    time.sleep(0.1)
        except:
            print("GNSS not available - using default speed")
            with self.speed_lock:
                self.speed_mps = 8.0  # Default speed

    def send_can_command(self, steering_angle):
        """Send CAN command"""
        if not self.control_active:
            steering_angle = 0.0
            
        try:
            steering_scaled = int(steering_angle * 1000)  # Scale for CAN
            enqueue_cmd(f"STEER:{steering_scaled}")
        except:
            pass  # Ignore CAN errors for now

    def create_minimal_visualization(self, frame, lane_mask, lane_points, steering, mode_text):
        """Minimal visualization for Jetson"""
        # Resize frame for display
        display_frame = cv2.resize(frame, (480, 270))
        
        # Simple overlay
        if lane_points:
            for x, y in lane_points[-5:]:  # Show only recent points
                x_scaled = int(x * 480 / frame.shape[1])
                y_scaled = int(y * 270 / frame.shape[0])
                cv2.circle(display_frame, (x_scaled, y_scaled), 2, (0, 255, 0), -1)
        
        # Simple text overlay
        cv2.putText(display_frame, f"{mode_text}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display_frame, f"Steer: {steering:.3f}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display_frame, f"Conf: {self.lane_conf:.2f}", (10, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return display_frame

    def run(self):
        """Jetson-optimized main loop"""
        print("Starting Jetson Optimized LKA Controller...")
        print("Controls: 'q' - Quit, 's' - Stop Control, 'g' - Start Control")
        
        # Jetson-specific timing
        target_fps = 20  # Lower target FPS
        frame_time = 1.0 / target_fps
        process_every_n_frames = 1  # Process every frame initially
        performance_counter = 0
        
        while True:
            loop_start = time.time()
            
            ret, frame = self.camera.read()
            if not ret:
                print("Camera read failed")
                break
                
            self.frame_count += 1

            # Adaptive frame skipping based on performance
            if self.frame_count % process_every_n_frames != 0:
                continue

            # Lane detection and processing
            vision_start = time.time()
            lane_mask = self.detect_lanes(frame)
            vision_time = time.time() - vision_start
            self.vision_times.append(vision_time)

            lane_pts = self.extract_lane_center_points(lane_mask, frame.shape)
            if lane_pts:
                self.last_lane_center_points = lane_pts
                self.last_lane_detection_time = time.time()
                self.historical_lane_points.extend(lane_pts[-6:])  # Add recent points only
            else:
                lane_pts = self.last_lane_center_points

            # Control calculation
            steering, mode_text = self.calculate_enhanced_steering_command(
                lane_pts, frame.shape
            )
            self.send_can_command(steering)

            # Minimal visualization (every few frames)
            if self.show_visualization and self.frame_count % 3 == 0:
                vis_frame = self.create_minimal_visualization(
                    frame, lane_mask, lane_pts, steering, mode_text
                )
                cv2.imshow(self.window_name, vis_frame)

            # Performance monitoring and adaptive frame skipping
            loop_time = time.time() - loop_start
            performance_counter += 1
            
            if performance_counter % 30 == 0:  # Check every 30 frames
                avg_vision_time = np.mean(self.vision_times) if self.vision_times else 0.05
                
                # Adaptive performance adjustment
                if avg_vision_time > 0.08:  # If vision is too slow
                    process_every_n_frames = min(3, process_every_n_frames + 1)
                    print(f"Performance adjustment: processing every {process_every_n_frames} frames")
                elif avg_vision_time < 0.04 and process_every_n_frames > 1:
                    process_every_n_frames = max(1, process_every_n_frames - 1)
                    print(f"Performance improvement: processing every {process_every_n_frames} frames")

            # Frame rate control
            if loop_time < frame_time:
                time.sleep(frame_time - loop_time)

            # Handle key input
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                self.control_active = False
                print("Control STOPPED")
            elif key == ord("g"):
                self.control_active = True
                print("Control ACTIVATED")
            elif key == ord("r"):
                self._reset_systems()
                print("Systems RESET")

        self.cleanup()

    def _reset_systems(self):
        """Reset all control systems"""
        self.pid_controller.reset()
        self.kf = UltraFastKalmanFilter()
        self.historical_lane_points.clear()
        self.steering_filter.clear()
        self.prev_steering = 0.0
        print("All systems reset")

    def cleanup(self):
        """Cleanup resources"""
        print("Cleaning up...")
        self.camera.release()
        cv2.destroyAllWindows()
        print("Cleanup completed")


class PIDController:
    """Lightweight PID controller"""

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
        self.kp = kp
        self.ki = ki
        self.kd = kd

    def update(self, error, dt):
        # Proportional term
        proportional = self.kp * error
        
        # Integral term with windup protection
        self.integral += error * dt
        self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        integral = self.ki * self.integral
        
        # Derivative term
        derivative = self.kd * (error - self.prev_error) / max(dt, 1e-6)
        self.prev_error = error
        
        return proportional + integral + derivative


def main():
    """Main entry point with Jetson-specific optimizations"""
    
    # Set Jetson performance mode (if available)
    try:
        os.system("sudo nvpmodel -m 0")  # Max performance mode
        os.system("sudo jetson_clocks")   # Max clock speeds
        print("Jetson set to maximum performance mode")
    except:
        print("Could not set Jetson performance mode (running as non-root?)")
    
    # Camera and model paths
    camera_id = 0  # Adjust based on your camera
    param_path = "data/weights/yolopv2.param"
    bin_path = "data/weights/yolopv2.bin"
    
    # Start controller
    controller = JetsonCANLKAController(
        camera_id=camera_id, 
        param_path=param_path, 
        bin_path=bin_path
    )
    
    try:
        controller.run()
    except KeyboardInterrupt:
        print("\nReceived interrupt signal")
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        controller.cleanup()


if __name__ == "__main__":
    main()
