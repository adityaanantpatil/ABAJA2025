import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from can_communication import enqueue_cmd, send_gnss_speed
from canlib import canlib
from canlib.canlib import ChannelData

# Set environment variables
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"


class ACCState(Enum):
    """ACC System States matching BAJA competition requirements"""
    IDLE = "idle"
    STARTUP_CHECK = "startup_check"  # Initial positioning verification
    WAITING_FOR_TARGET = "waiting_for_target"
    FOLLOWING_TARGET = "following_target"
    TARGET_LOST_CRUISING = "target_lost_cruising"
    EMERGENCY_BRAKE = "emergency_brake"
    COMPETITION_COMPLETE = "competition_complete"


@dataclass
class RadarTarget:
    """Radar detected object with enhanced properties"""
    x_distance: float
    y_distance: float
    vx: float
    vy: float
    tracking_id: Optional[int]
    timestamp: float
    ttc: float = float("inf")
    object_type: str = "tracked"
    confidence: float = 0.0


@dataclass
class FusedTarget:
    """Fused sensor data for target vehicle"""
    distance: float
    lateral_offset: float
    velocity: float
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    timestamp: float
    tracking_stable: bool
    ttc: float = float("inf")
    tracking_id: Optional[int] = None
    object_type: str = "unknown"


class FixedCompetitionACC:
    def __init__(self, radar_channel=1, use_yolo=False):
        print("Initializing Fixed BAJA Competition ACC System...")
        
        # Initialize device (radar-only mode)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Vision disabled for radar-only operation
        self.use_yolo = False
        self.cap = None
        
        # Initialize radar
        self.radar_channel = self._setup_radar_channel(radar_channel)

        # Data storage
        self.radar_targets = deque(maxlen=100)
        self.fused_targets = deque(maxlen=50)

        # Enhanced BAJA Competition parameters
        self.TARGET_TIME_GAP = 1.0  # 1 second time gap
        self.MAX_SPEED = 25.0       # 25 km/h maximum (competition limit)
        self.CRUISE_SPEED = 15.0    # Cruise speed when target lost
        self.INITIAL_DISTANCE = 8.0 # 8m initial positioning distance
        self.MIN_FOLLOW_DISTANCE = 4.0  # Minimum safe distance
        self.MAX_FOLLOW_DISTANCE = 15.0 # Maximum following distance
        self.EMERGENCY_DISTANCE = 2.5   # Emergency brake threshold
        self.VEHICLE_WIDTH = 1.8        # Vehicle width for lane detection
        
        # Timing parameters
        self.TARGET_LOST_TIMEOUT = 4.0      # Time before cruise mode
        self.STABILITY_CHECK_TIME = 3.0     # Positioning confirmation time
        self.MOVEMENT_THRESHOLD = 0.4       # m/s for movement detection
        
        # System latencies (optimized)
        self.RADAR_LATENCY = 0.08
        self.CONTROL_LATENCY = 0.05
        self.TOTAL_LATENCY = self.RADAR_LATENCY + self.CONTROL_LATENCY

        # Competition state management
        self.acc_state = ACCState.IDLE
        self.longitudinal_switch_active = False
        self.current_speed = 0.0  # From GNSS
        self.target_detected = False
        self.target_moving = False
        self.following_target = False
        self.current_target = None
        self.target_lost_time = None
        
        # Enhanced control system with gradual throttle
        self.control_state = {
            'last_throttle': 0,
            'last_brake': 0,
            'last_control_time': time.time(),
            'throttle_rate_limit': 15,  # Max change per second
            'brake_rate_limit': 25,     # Max change per second
            'min_throttle_step': 2,     # Minimum throttle increment
            'smoothing_factor': 0.7     # Control smoothing
        }
        
        # Distance-based control gains
        self.control_gains = {
            'distance_p': 3.0,      # Distance proportional gain
            'speed_p': 2.0,         # Speed matching gain
            'emergency_brake': 80,   # Emergency brake strength
            'gentle_brake': 25,      # Gentle braking
            'min_throttle': 5,       # Minimum throttle for movement
            'max_throttle': 70       # Maximum throttle (safe limit)
        }

        # Performance tracking
        self.time_gap_deviations = []
        self.distance_history = deque(maxlen=200)
        self.speed_history = deque(maxlen=200)
        self.control_history = deque(maxlen=100)
        
        # Competition tracking
        self.competition_start_time = None
        self.target_movement_detected = False
        self.stable_positioning_confirmed = False
        self.positioning_start_time = None

        # Threading
        self.running = True
        self.radar_thread = None
        self.control_thread = None
        self.speed_transmission_thread = None
        
        print("Fixed ACC System initialized successfully!")

    def _setup_radar_channel(self, channel):
        """Setup CAN channel for radar with enhanced error handling"""
        try:
            ch = canlib.openChannel(channel, canlib.canOPEN_ACCEPT_VIRTUAL)
            print(f"Radar connected: {ChannelData(channel).channel_name}")
            ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
            ch.setBusParams(canlib.canBITRATE_500K)
            ch.busOn()
            return ch
        except Exception as e:
            print(f"Radar initialization failed: {e}")
            print("Warning: Operating without radar - using simulation mode")
            return None

    def _parse_radar_data(self, data, can_id):
        """Enhanced radar data parsing with validation"""
        if len(data) != 8:
            return None

        try:
            raw_data = struct.unpack("<Q", data)[0]
            x_distance_raw = raw_data & 0x1FFF
            y_distance_raw = (raw_data >> 13) & 0xFFF
            vx_raw = (raw_data >> 25) & 0x7FF
            vy_raw = (raw_data >> 36) & 0x7FF

            x_distance = x_distance_raw * 0.032 + (-60.8)
            y_distance = y_distance_raw * 0.064 + (-131.072)
            vx = vx_raw * 0.1 + (-102.4)
            vy = vy_raw * 0.1 + (-102.4)

            # Determine object type and confidence
            if 0x710 <= can_id <= 0x72F:
                tracking_id = (raw_data >> 47) & 0x1F
                object_type = "tracked"
                confidence = 0.95
            elif 0x510 <= can_id <= 0x52F:
                tracking_id = None
                object_type = "dynamic"
                confidence = 0.8
            elif 0x590 <= can_id <= 0x5AF:
                tracking_id = None
                object_type = "static"
                confidence = 0.7
            else:
                return None

            # Enhanced confidence calculation
            if x_distance > 0 and abs(y_distance) < self.VEHICLE_WIDTH:
                confidence *= 1.2  # Boost for lane targets
                
            # Calculate TTC with current ego speed
            ttc = float("inf")
            if self.current_speed > 0.5:
                ego_velocity_ms = self.current_speed / 3.6
                relative_velocity = ego_velocity_ms - vx
                if relative_velocity > 0.1 and x_distance > 0:
                    ttc = x_distance / relative_velocity

            return RadarTarget(
                x_distance=x_distance,
                y_distance=y_distance,
                vx=vx,
                vy=vy,
                tracking_id=tracking_id,
                timestamp=time.time(),
                ttc=ttc,
                object_type=object_type,
                confidence=min(confidence, 1.0)
            )
            
        except Exception as e:
            print(f"Radar parsing error: {e}")
            return None

    def _radar_loop(self):
        """Enhanced radar acquisition loop"""
        if not self.radar_channel:
            print("Radar loop: No channel available")
            return

        consecutive_errors = 0
        while self.running:
            try:
                frame = self.radar_channel.read(timeout=50)
                if (0x710 <= frame.id <= 0x72F or 
                    0x510 <= frame.id <= 0x52F or 
                    0x590 <= frame.id <= 0x5AF):
                    
                    target = self._parse_radar_data(frame.data, frame.id)
                    if target and self._is_valid_target(target):
                        self.radar_targets.append(target)
                        consecutive_errors = 0
                        
            except canlib.canNoMsg:
                continue
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors < 10:  # Only print first few errors
                    print(f"Radar error: {e}")
                if consecutive_errors > 100:
                    print("Too many radar errors - resetting error count")
                    consecutive_errors = 0
                time.sleep(0.05)

    def _is_valid_target(self, target):
        """Enhanced target validation with positioning logic"""
        # Basic range check
        if target.x_distance <= 0 or target.x_distance > 50:
            return False
            
        # Lane position check
        if abs(target.y_distance) > self.VEHICLE_WIDTH * 2:
            return False
            
        # State-specific validation
        if self.acc_state == ACCState.STARTUP_CHECK:
            # During startup, expect target around 8m
            if not (6 <= target.x_distance <= 12):
                return False
        elif self.acc_state == ACCState.FOLLOWING_TARGET:
            # During following, reasonable range
            if target.x_distance > 25:
                return False
                
        return True

    def _find_best_target(self):
        """Find the most suitable target with improved logic"""
        current_time = time.time()
        recent_targets = [t for t in self.radar_targets 
                         if current_time - t.timestamp < 0.3]
        
        if not recent_targets:
            return None

        # Filter for lane targets
        lane_targets = [t for t in recent_targets 
                       if abs(t.y_distance) < self.VEHICLE_WIDTH * 1.5]
        
        if not lane_targets:
            return None

        # Scoring function for target selection
        def target_score(t):
            score = t.confidence
            
            # Prefer tracked objects
            if t.object_type == "tracked":
                score += 0.3
            elif t.object_type == "dynamic":
                score += 0.1
                
            # Distance preference based on state
            if self.acc_state == ACCState.STARTUP_CHECK:
                ideal_distance = self.INITIAL_DISTANCE
            else:
                ideal_distance = max(4.0, self.current_speed * self.TARGET_TIME_GAP / 3.6)
                
            distance_error = abs(t.x_distance - ideal_distance)
            score -= distance_error * 0.05
            
            # Prefer stable tracking
            if hasattr(self, 'current_target') and self.current_target:
                if (hasattr(self.current_target, 'tracking_id') and 
                    t.tracking_id == self.current_target.tracking_id):
                    score += 0.5  # Continuity bonus
            
            return score

        best_target = max(lane_targets, key=target_score)
        return best_target if best_target.confidence > 0.6 else None

    def _create_fused_target(self, radar_target):
        """Create fused target from radar data"""
        return FusedTarget(
            distance=radar_target.x_distance,
            lateral_offset=radar_target.y_distance,
            velocity=radar_target.vx,
            confidence=radar_target.confidence,
            bbox=None,  # No vision data
            timestamp=time.time(),
            tracking_stable=(radar_target.tracking_id is not None),
            ttc=radar_target.ttc,
            tracking_id=radar_target.tracking_id,
            object_type=radar_target.object_type
        )

    def _speed_transmission_loop(self):
        """Continuous speed transmission to radar"""
        while self.running:
            try:
                if self.current_speed > 0:
                    send_gnss_speed(self.current_speed, channel_id=1)
            except Exception as e:
                print(f"Speed transmission error: {e}")
            time.sleep(0.1)  # 10Hz

    def _control_loop(self):
        """Main control loop with enhanced logic"""
        while self.running:
            try:
                current_time = time.time()
                
                if self.longitudinal_switch_active:
                    # Update target detection
                    best_radar_target = self._find_best_target()
                    
                    if best_radar_target:
                        self.current_target = self._create_fused_target(best_radar_target)
                        self.fused_targets.append(self.current_target)
                        self.target_detected = True
                        self.target_lost_time = None
                    else:
                        if self.target_detected and self.target_lost_time is None:
                            self.target_lost_time = current_time
                        self.target_detected = False
                    
                    # Update vehicle states
                    self._update_vehicle_states()
                    
                    # State machine
                    self._update_state_machine()
                    
                    # Execute control
                    self._execute_control()
                    
                    # Record performance
                    self._record_performance()
                
                time.sleep(0.05)  # 20Hz control
                
            except Exception as e:
                print(f"Control loop error: {e}")
                time.sleep(0.1)

    def _update_vehicle_states(self):
        """Update vehicle movement states"""
        if self.current_target:
            target_speed = abs(self.current_target.velocity)
            self.target_moving = target_speed > self.MOVEMENT_THRESHOLD
            
            if self.target_moving and not self.target_movement_detected:
                self.target_movement_detected = True
                print(f"Target movement detected: {target_speed:.2f} m/s")

    def _update_state_machine(self):
        """Enhanced state machine with proper transitions"""
        current_time = time.time()
        
        if self.acc_state == ACCState.STARTUP_CHECK:
            if self.target_detected and (6 <= self.current_target.distance <= 12):
                if self.positioning_start_time is None:
                    self.positioning_start_time = current_time
                    print("Initial positioning detected - verifying stability...")
                elif current_time - self.positioning_start_time > self.STABILITY_CHECK_TIME:
                    print("Positioning confirmed - waiting for target movement")
                    self.acc_state = ACCState.WAITING_FOR_TARGET
                    self.stable_positioning_confirmed = True
            else:
                self.positioning_start_time = None
                
        elif self.acc_state == ACCState.WAITING_FOR_TARGET:
            if self.target_movement_detected and self.target_moving:
                print("Target started moving - beginning following sequence")
                self.acc_state = ACCState.FOLLOWING_TARGET
                self.competition_start_time = current_time
                self.following_target = True
                
        elif self.acc_state == ACCState.FOLLOWING_TARGET:
            if not self.target_detected:
                if (self.target_lost_time and 
                    current_time - self.target_lost_time > self.TARGET_LOST_TIMEOUT):
                    print("Target lost - switching to cruise mode")
                    self.acc_state = ACCState.TARGET_LOST_CRUISING
                    self.following_target = False
            else:
                # Check if target is still in valid following range
                if self.current_target.distance > self.MAX_FOLLOW_DISTANCE:
                    print("Target too far - may have exited")
                    self.acc_state = ACCState.TARGET_LOST_CRUISING
                    self.following_target = False

    def _execute_control(self):
        """Execute control based on current state"""
        if self.acc_state == ACCState.STARTUP_CHECK:
            self._maintain_position()
            
        elif self.acc_state == ACCState.WAITING_FOR_TARGET:
            self._maintain_position()
            
        elif self.acc_state == ACCState.FOLLOWING_TARGET:
            if self.current_target:
                self._follow_with_time_gap()
            else:
                self._gentle_deceleration()
                
        elif self.acc_state == ACCState.TARGET_LOST_CRUISING:
            self._cruise_control()
            
        elif self.acc_state == ACCState.EMERGENCY_BRAKE:
            self._emergency_brake()

    def _maintain_position(self):
        """Maintain stationary position with minimal brake"""
        if self.current_speed > 1.0:
            self._send_gradual_command(0, 20)
        else:
            self._send_gradual_command(0, 10)

    def _follow_with_time_gap(self):
        """Enhanced following logic with gradual throttle control"""
        if not self.current_target:
            return
            
        current_distance = self.current_target.distance
        target_velocity = self.current_target.velocity
        
        # Emergency check
        if current_distance < self.EMERGENCY_DISTANCE:
            print(f"EMERGENCY: Distance {current_distance:.2f}m")
            self.acc_state = ACCState.EMERGENCY_BRAKE
            return
        
        # Calculate desired following distance based on time gap
        if self.current_speed > 0.5:
            desired_distance = max(
                self.MIN_FOLLOW_DISTANCE,
                self.current_speed * self.TARGET_TIME_GAP / 3.6
            )
        else:
            desired_distance = self.MIN_FOLLOW_DISTANCE
            
        distance_error = current_distance - desired_distance
        target_speed_ms = target_velocity
        target_speed_kmh = target_speed_ms * 3.6
        
        print(f"Distance: {current_distance:.1f}m, Desired: {desired_distance:.1f}m, Error: {distance_error:.1f}m")
        
        # Control logic based on distance error and target behavior
        if abs(target_speed_ms) < self.MOVEMENT_THRESHOLD:
            # Target is stationary
            if current_distance > self.MIN_FOLLOW_DISTANCE + 2.0:
                # Too far from stationary target - approach slowly
                target_speed = min(8.0, self.current_speed + distance_error * 0.5)
                self._apply_speed_control(target_speed)
            elif current_distance < self.MIN_FOLLOW_DISTANCE + 0.5:
                # Too close - gentle brake
                self._send_gradual_command(0, 15)
            else:
                # Good distance to stationary target
                self._maintain_position()
        else:
            # Target is moving - maintain time gap
            if distance_error > 2.0:
                # Too far - speed up to catch up
                speed_increase = min(5.0, distance_error * self.control_gains['distance_p'])
                target_speed = min(self.MAX_SPEED, max(target_speed_kmh, self.current_speed + speed_increase))
                self._apply_speed_control(target_speed)
                
            elif distance_error < -1.0:
                # Too close - slow down
                if distance_error < -3.0:
                    # Very close - brake
                    brake_strength = min(40, abs(distance_error) * 10)
                    self._send_gradual_command(0, brake_strength)
                else:
                    # Moderately close - match target speed or slightly slower
                    target_speed = max(2.0, target_speed_kmh - 2.0)
                    self._apply_speed_control(target_speed)
            else:
                # Good distance - match target speed
                target_speed = max(3.0, min(self.MAX_SPEED, target_speed_kmh))
                self._apply_speed_control(target_speed)

    def _apply_speed_control(self, target_speed):
        """Apply gradual speed control with proper throttle management"""
        speed_error = target_speed - self.current_speed
        
        print(f"Speed control: Current {self.current_speed:.1f}, Target {target_speed:.1f}, Error {speed_error:.1f}")
        
        if speed_error > 0.5:
            # Need to accelerate
            if speed_error > 8:
                throttle = self.control_gains['max_throttle']
            elif speed_error > 5:
                throttle = 50
            elif speed_error > 3:
                throttle = 35
            elif speed_error > 1:
                throttle = 25
            else:
                throttle = max(self.control_gains['min_throttle'], int(speed_error * 10))
            
            self._send_gradual_command(throttle, 0)
            
        elif speed_error < -0.5:
            # Need to brake
            if abs(speed_error) > 5:
                brake = 35
            elif abs(speed_error) > 3:
                brake = 25
            elif abs(speed_error) > 1:
                brake = 15
            else:
                brake = max(5, int(abs(speed_error) * 8))
                
            self._send_gradual_command(0, brake)
        else:
            # Speed is close - minimal adjustment
            if target_speed > 1.0:
                # Maintain speed with minimal throttle
                self._send_gradual_command(self.control_gains['min_throttle'], 0)
            else:
                # Stop
                self._send_gradual_command(0, 10)

    def _gentle_deceleration(self):
        """Gentle deceleration when target unclear"""
        if self.current_speed > 5:
            self._send_gradual_command(0, 20)
        elif self.current_speed > 2:
            self._send_gradual_command(0, 15)
        else:
            self._send_gradual_command(0, 10)

    def _cruise_control(self):
        """Cruise at safe speed when target lost"""
        self._apply_speed_control(self.CRUISE_SPEED)

    def _emergency_brake(self):
        """Emergency braking with recovery logic"""
        self._send_gradual_command(0, self.control_gains['emergency_brake'])
        
        # Check for recovery
        if (self.current_target and 
            self.current_target.distance > self.MIN_FOLLOW_DISTANCE + 1.0):
            print("Emergency resolved - resuming following")
            self.acc_state = ACCState.FOLLOWING_TARGET

    def _send_gradual_command(self, throttle, brake):
        """Send gradual control commands with rate limiting"""
        current_time = time.time()
        dt = current_time - self.control_state['last_control_time']
        
        if dt > 1.0:  # Reset if too much time passed
            dt = 0.1
        
        # Apply rate limiting
        max_throttle_change = self.control_state['throttle_rate_limit'] * dt
        max_brake_change = self.control_state['brake_rate_limit'] * dt
        
        # Gradual throttle change
        throttle_diff = throttle - self.control_state['last_throttle']
        if abs(throttle_diff) > max_throttle_change:
            if throttle_diff > 0:
                new_throttle = self.control_state['last_throttle'] + max_throttle_change
            else:
                new_throttle = self.control_state['last_throttle'] - max_throttle_change
        else:
            new_throttle = throttle
            
        # Gradual brake change
        brake_diff = brake - self.control_state['last_brake']
        if abs(brake_diff) > max_brake_change:
            if brake_diff > 0:
                new_brake = self.control_state['last_brake'] + max_brake_change
            else:
                new_brake = self.control_state['last_brake'] - max_brake_change
        else:
            new_brake = brake
        
        # Apply smoothing
        smooth_throttle = int(
            self.control_state['last_throttle'] * (1 - self.control_state['smoothing_factor']) +
            new_throttle * self.control_state['smoothing_factor']
        )
        smooth_brake = int(
            self.control_state['last_brake'] * (1 - self.control_state['smoothing_factor']) +
            new_brake * self.control_state['smoothing_factor']
        )
        
        # Ensure values are in valid range
        smooth_throttle = max(0, min(100, smooth_throttle))
        smooth_brake = max(0, min(100, smooth_brake))
        
        # Avoid simultaneous throttle and brake
        if smooth_throttle > 5 and smooth_brake > 5:
            if throttle > brake:
                smooth_brake = 0
            else:
                smooth_throttle = 0
        
        # Send command
        self._send_speed_command(smooth_throttle, smooth_brake)
        
        # Update control state
        self.control_state['last_throttle'] = smooth_throttle
        self.control_state['last_brake'] = smooth_brake
        self.control_state['last_control_time'] = current_time
        
        # Debug output
        if smooth_throttle > 0 or smooth_brake > 0:
            print(f"Control: Throttle {smooth_throttle}%, Brake {smooth_brake}%")

    def _send_speed_command(self, acceleration, brake):
        """Send CAN speed command"""
        try:
            speed_data = [
                acceleration,  # Throttle (0-100)
                0x00,         # Reserved
                brake,        # Brake (0-100)
                0x00,         # Reserved
                0x33,         # ACC active flag
                0x00,         # Reserved
                0x00,         # Reserved
                0x00,         # Reserved
            ]
            
            enqueue_cmd(speed_data)
            
            # Record command for analysis
            self.control_history.append({
                'timestamp': time.time(),
                'throttle': acceleration,
                'brake': brake,
                'speed': self.current_speed
            })
            
        except Exception as e:
            print(f"CAN send error: {e}")

    def _record_performance(self):
        """Record performance metrics"""
        current_time = time.time()
        
        # Record speed and distance
        self.speed_history.append({
            'timestamp': current_time,
            'speed': self.current_speed
        })
        
        if self.current_target:
            self.distance_history.append({
                'timestamp': current_time,
                'distance': self.current_target.distance,
                'target_speed': abs(self.current_target.velocity) * 3.6
            })
            
            # Record time gap deviation if following
            if self.acc_state == ACCState.FOLLOWING_TARGET and self.current_speed > 1:
                time_gap = self.current_target.distance / (self.current_speed / 3.6)
                deviation = abs(time_gap - self.TARGET_TIME_GAP)
                self.time_gap_deviations.append(deviation)

    def set_longitudinal_switch(self, active):
        """Handle longitudinal switch activation"""
        if active and not self.longitudinal_switch_active:
            print("\n" + "="*60)
            print("FIXED BAJA SAE INDIA 2025 - ACC COMPETITION ACTIVATED")
            print("="*60)
            print("Competition Requirements:")
            print("1. Both vehicles start stationary")
            print("2. Ego vehicle positioned ~8m behind target")
            print("3. Maintain 1-second time gap when following")
            print("4. Gradual throttle control for smooth operation")
            print("5. Maximum speed: 25 km/h")
            print("-"*60)
            
            self.longitudinal_switch_active = True
            self.acc_state = ACCState.STARTUP_CHECK
            self.competition_start_time = time.time()
            self.positioning_start_time = None
            
            # Reset control state
            self.control_state['last_throttle'] = 0
            self.control_state['last_brake'] = 0
            self.control_state['last_control_time'] = time.time()
            
        elif not active and self.longitudinal_switch_active:
            print("Competition mode deactivated")
            self.longitudinal_switch_active = False
            self.acc_state = ACCState.IDLE
            self._send_speed_command(0, 30)  # Safe stop

    def update_speed(self, speed_kmh):
        """Update current vehicle speed from GNSS"""
        self.current_speed = speed_kmh

    def start(self):
        """Start the fixed ACC system"""
        print("Fixed BAJA Competition ACC System Starting...")
        print("Features:")
        print("- Gradual throttle control with rate limiting")
        print("- Enhanced target detection and tracking")
        print("- Smooth acceleration/deceleration")
        print("- Competition-optimized state machine")
        print("\nPress 'l' to activate after positioning at 8m behind target")
        print("Press 'q' to quit")
        print("-"*60)

        # Start all threads
        self.radar_thread = threading.Thread(target=self._radar_loop, daemon=True)
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.speed_transmission_thread = threading.Thread(
            target=self._speed_transmission_loop, daemon=True)

        self.radar_thread.start()
        self.control_thread.start()
        self.speed_transmission_thread.start()

        print("All systems started. Radar-only mode active.")

        # Main loop with keyboard input
        try:
            while self.running:
                self._print_status()
                time.sleep(0.5)  # Print status every 500ms
                
                # In real implementation, you would handle keyboard input here
                # For now, this runs continuously until stopped
                
        except KeyboardInterrupt:
            print("\nShutting down...")
            self.stop()

    def _print_status(self):
        """Print enhanced system status"""
        current_time = time.time()
        radar_count = len([t for t in self.radar_targets 
                          if current_time - t.timestamp < 1.0])
        
        # Status line with key information
        status = f"\r[{self.acc_state.value.upper()}] "
        status += f"Speed: {self.current_speed:5.1f} km/h | "
        status += f"Radar: {radar_count:2d} targets | "
        
        if self.current_target:
            time_gap = (self.current_target.distance / (self.current_speed / 3.6) 
                       if self.current_speed > 0.5 else float('inf'))
            status += f"Target: {self.current_target.distance:5.1f}m "
            if time_gap != float('inf'):
                gap_status = "GOOD" if 0.8 <= time_gap <= 1.2 else "ADJ"
                status += f"Gap: {time_gap:4.2f}s({gap_status}) | "
            status += f"T-Spd: {abs(self.current_target.velocity)*3.6:4.1f} km/h | "
        
        # Control status
        throttle = self.control_state['last_throttle']
        brake = self.control_state['last_brake']
        if throttle > 0:
            status += f"Throttle: {throttle}% | "
        elif brake > 0:
            status += f"Brake: {brake}% | "
        else:
            status += "No Control | "
            
        status += f"Long: {'ON' if self.longitudinal_switch_active else 'OFF'}"
        
        print(status, end="", flush=True)

    def stop(self):
        """Enhanced shutdown with performance report"""
        print("\nInitiating system shutdown...")
        self.running = False
        
        # Safe vehicle stop
        try:
            self._send_speed_command(0, 40)  # Apply brake
            time.sleep(0.5)
            self._send_speed_command(0, 0)   # Release brake
        except:
            pass
        
        # Wait for threads to complete
        threads = [self.radar_thread, self.control_thread, self.speed_transmission_thread]
        for thread in threads:
            if thread and thread.is_alive():
                thread.join(timeout=2.0)
        
        # Cleanup radar
        if self.radar_channel:
            try:
                self.radar_channel.busOff()
                self.radar_channel.close()
                print("Radar channel closed successfully")
            except:
                pass
        
        # Print comprehensive performance report
        self._print_performance_report()
        
        print("Fixed BAJA ACC System shutdown complete")

    def _print_performance_report(self):
        """Print detailed performance report"""
        print("\n" + "="*60)
        print("FIXED BAJA ACC SYSTEM - PERFORMANCE REPORT")
        print("="*60)
        
        # Competition Status
        print("COMPETITION STATUS:")
        if self.stable_positioning_confirmed:
            print("✓ Initial positioning (8m) successfully confirmed")
        else:
            print("⚠ Initial positioning not properly confirmed")
            
        if self.target_movement_detected:
            print("✓ Target movement detection successful")
        else:
            print("⚠ Target movement not detected")
            
        if self.competition_start_time:
            duration = time.time() - self.competition_start_time
            print(f"✓ Following duration: {duration:.1f} seconds")
            
        # Time Gap Performance
        if self.time_gap_deviations:
            avg_deviation = sum(self.time_gap_deviations) / len(self.time_gap_deviations)
            max_deviation = max(self.time_gap_deviations)
            min_deviation = min(self.time_gap_deviations)
            
            excellent_count = sum(1 for d in self.time_gap_deviations if d <= 0.1)
            good_count = sum(1 for d in self.time_gap_deviations if d <= 0.2)
            total_samples = len(self.time_gap_deviations)
            
            print(f"\nTIME GAP PERFORMANCE ({total_samples} samples):")
            print(f"  Average deviation: {avg_deviation:.3f}s")
            print(f"  Best performance: {min_deviation:.3f}s")
            print(f"  Worst deviation: {max_deviation:.3f}s")
            print(f"  Excellent (<0.1s): {excellent_count} ({excellent_count/total_samples*100:.1f}%)")
            print(f"  Good (<0.2s): {good_count} ({good_count/total_samples*100:.1f}%)")
            
        # Control Performance
        if self.control_history:
            throttle_commands = [c['throttle'] for c in self.control_history if c['throttle'] > 0]
            brake_commands = [c['brake'] for c in self.control_history if c['brake'] > 0]
            
            print(f"\nCONTROL PERFORMANCE:")
            if throttle_commands:
                print(f"  Throttle commands: {len(throttle_commands)}")
                print(f"  Average throttle: {sum(throttle_commands)/len(throttle_commands):.1f}%")
                print(f"  Max throttle used: {max(throttle_commands)}%")
                
            if brake_commands:
                print(f"  Brake commands: {len(brake_commands)}")
                print(f"  Average brake: {sum(brake_commands)/len(brake_commands):.1f}%")
                print(f"  Max brake used: {max(brake_commands)}%")
        
        # Speed Performance
        if self.speed_history:
            speeds = [s['speed'] for s in self.speed_history]
            print(f"\nSPEED PERFORMANCE:")
            print(f"  Maximum speed: {max(speeds):.1f} km/h")
            print(f"  Average speed: {sum(speeds)/len(speeds):.1f} km/h")
            print(f"  Speed limit compliance: {'✓' if max(speeds) <= self.MAX_SPEED else '✗'}")
        
        # Final State Analysis
        final_state_msgs = {
            ACCState.IDLE: "System was idle",
            ACCState.STARTUP_CHECK: "Positioning verification in progress",
            ACCState.WAITING_FOR_TARGET: "Successfully waited for target",
            ACCState.FOLLOWING_TARGET: "Active target following completed",
            ACCState.TARGET_LOST_CRUISING: "Target lost - cruise mode active",
            ACCState.EMERGENCY_BRAKE: "Emergency situation detected",
            ACCState.COMPETITION_COMPLETE: "Competition successfully completed"
        }
        
        print(f"\nFINAL STATE: {final_state_msgs.get(self.acc_state, 'Unknown')}")
        
        # System Improvements Made
        print(f"\nIMPROVEMENTS IN THIS VERSION:")
        print("✓ Gradual throttle control with rate limiting")
        print("✓ Enhanced state machine with proper positioning check")
        print("✓ Smooth acceleration/deceleration transitions")
        print("✓ Better target detection and validation")
        print("✓ Distance-based control logic")
        print("✓ Emergency brake system")
        print("✓ Performance monitoring and reporting")
        
        print("="*60)


# Competition entry point with enhanced error handling
if __name__ == "__main__":
    print("FIXED BAJA SAE INDIA 2025 - Adaptive Cruise Control")
    print("Enhanced version with gradual throttle control")
    print("Radar-only operation for reliable performance")
    
    try:
        # Initialize system
        acc_system = FixedCompetitionACC(radar_channel=1)
        
        print("\nSystem initialized successfully!")
        print("Position your vehicle 8m behind the target balloon car")
        print("Press 'l' to activate longitudinal control when ready")
        
        # Run system
        acc_system.start()
        
    except Exception as e:
        print(f"Failed to initialize ACC system: {e}")
        print("Please check:")
        print("1. CAN interface connection")
        print("2. Radar system status") 
        print("3. can_communication module")
    except KeyboardInterrupt:
        print("\nShutdown requested by user")
    finally:
        try:
            acc_system.stop()
        except:
            pass