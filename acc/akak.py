#!usrbinenv python3

FIXED THROTTLE-ONLY ADAPTIVE CRUISE CONTROL SYSTEM
Improved distance maintenance and PID control

Key Fixes
1. Better PID tuning for distance control
2. Improved target speed calculation with smoother transitions
3. Better throttle ramping and control
4. Enhanced movement detection logic
5. Distance-based following with proper deadband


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

class ThrottleOnlyACC
    def __init__(self, camera_id=0, radar_channel=1, gnss_port=devttyTHS1)
        Initialize Fixed Throttle-Only ACC

        # === TARGET DETECTION PARAMETERS ===
        self.target_movement_threshold = 0.3
        self.target_is_moving = False
        self.target_was_detected = False
        self.target_movement_confirmed = False
        self.movement_detection_time = 0.0
        self.consecutive_detections = 0  # NEW Count consecutive detections

        # === DISTANCE CONTROL (FIXED VALUES) ===
        self.desired_following_distance = 8.0     # TARGET 8 meters
        self.distance_deadband = 0.5              # ±0.5m tolerance
        self.min_safe_distance = 3.0              # Emergency brake distance
        self.max_control_distance = 25.0          # Max distance to control
        
        # Distance zones for speed adjustment
        self.emergency_zone = 3.0                 #  3m Emergency
        self.close_zone = 5.0                     # 3-5m Very slow
        self.approach_zone = 7.0                  # 5-7m Approaching target
        self.comfort_zone_min = 7.5               # 7.5-8.5m Ideal range
        self.comfort_zone_max = 8.5
        self.moderate_zone = 12.0                 # 8.5-12m Moderate following
        self.far_zone = 20.0                      # 12-20m Normal speed

        # === SPEED CONTROL ===
        self.max_cruise_speed = 25.0
        self.current_speed = 0.0
        self.target_speed = 0.0
        self.speed_deadband = 1.0                 # ±1 kmh deadband

        # === IMPROVED PID CONTROLLER ===
        # Distance-based PID (controls target speed based on distance error)
        self.distance_pid_kp = 2.5                # Proportional gain
        self.distance_pid_ki = 0.3                # Integral gain (lower to prevent overshoot)
        self.distance_pid_kd = 1.5                # Derivative gain
        
        self.distance_pid_integral = 0.0
        self.distance_pid_last_error = 0.0
        
        # Speed-based PID (controls throttle based on speed error)
        self.speed_pid_kp = 4.0
        self.speed_pid_ki = 1.0
        self.speed_pid_kd = 1.8
        
        self.speed_pid_integral = 0.0
        self.speed_pid_last_error = 0.0
        self.throttle_pid_output = 0.0

        # === THROTTLE CONTROL ===
        self.current_throttle = 0.0
        self.throttle_ramp_rate = 3.0             # Smoother ramping
        self.min_throttle_for_movement = 12.0     # Lower minimum
        self.max_throttle_limit = 85.0            # Safety limit

        # === EMERGENCY BRAKE SYSTEM ===
        self.current_brake = 0.0
        self.emergency_brake_active = False
        self.emergency_brake_time = 0.0
        self.emergency_brake_duration = 0.8       # Shorter duration
        self.brake_release_distance = 4.0         # Release when  4m

        # === SYSTEM STATE ===
        self.is_running = True
        self.acc_active = False
        self.emergency_stop = False
        self.current_steering = 0x32

        # === TARGET TRACKING ===
        self.target_object_distance = float('inf')
        self.target_object_velocity = 0.0
        self.target_relative_velocity = 0.0       # NEW Relative velocity
        self.tracked_objects = {}
        self.target_history = []
        self.distance_history = []                # NEW For smoothing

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

    def setup_logging(self)
        Setup logging for ACC session
        timestamp = datetime.datetime.now().strftime(%Y%m%d_%H%M%S)
        log_filename = ffixed_acc_log_{timestamp}.txt
        self.log_file = open(log_filename, 'w')
        self.log_file.write( FIXED THROTTLE-ONLY ACC LOG n)
        self.log_file.write(f TARGET DISTANCE {self.desired_following_distance}m n)
        self.log_file.write(f START TIME {datetime.datetime.now()} n)
        self.log_file.write(-  60 + n)
        self.log_file.flush()
        print(fLogging to {log_filename})

    def log_message(self, message)
        Log message with timestamp
        timestamp = datetime.datetime.now().strftime(%H%M%S.%f)[-3]
        log_entry = f{timestamp} {message}
        self.log_file.write(log_entry + n)
        self.log_file.flush()

    # === HARDWARE INITIALIZATION === 

    def setup_camera(self)
        Initialize camera
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened()
            self.log_message(ERROR Could not open camera)
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.log_message(Camera initialized successfully)
        return True

    def setup_radar(self)
        Initialize radar channel
        try
            self.radar_ch = radar.setUpChannel(channel=self.radar_channel)
            self.log_message(fRadar initialized on channel {self.radar_channel})
            return True
        except Exception as e
            self.log_message(fERROR Could not initialize radar {e})
            return False

    def setup_gnss(self)
        Initialize GNSS for speed reading
        try
            self.gnss_serial = serial.Serial(self.gnss_port, 115200, timeout=1)
            self.log_message(fGNSS initialized on {self.gnss_port})
            return True
        except Exception as e
            self.log_message(fERROR Could not initialize GNSS {e})
            return False

    # === GNSS SPEED READING ===

    def gnss_loop(self)
        Continuous GNSS speed reading
        self.log_message(GNSS monitoring started)

        while self.is_running
            try
                if self.gnss_serial
                    line = self.gnss_serial.readline().decode(errors=ignore).strip()

                    if line.startswith($GNRMC)
                        parts = line.split(,)
                        if len(parts)  7 and parts[7] != 
                            speed_knots = float(parts[7])
                            self.current_speed = speed_knots  1.852

                    elif line.startswith($GNVTG)
                        parts = line.split(,)
                        if len(parts)  7 and parts[7] != 
                            self.current_speed = float(parts[7])

            except Exception as e
                if self.is_running
                    self.log_message(fGNSS error {e})

            time.sleep(0.05)

    # === RADAR TRACKING WITH IMPROVED DETECTION ===

    def radar_loop(self)
        Radar loop with improved target detection
        self.log_message(Radar monitoring started)

        while self.is_running
            try
                frame = self.radar_ch.read(timeout=100)

                # Parse tracked objects
                if 0x710 = frame.id = 0x71F
                    parsed = radar.parse_tracked_object(frame.data)
                    if parsed
                        obj_id = parsed['tracking_id']
                        x_dist = parsed['x_distance']
                        y_dist = parsed['y_distance']
                        distance = np.sqrt(x_dist2 + y_dist2)
                        vx = parsed['vx']

                        # Only consider objects in front with tighter lane filtering
                        if x_dist  0 and abs(y_dist)  2.5  # Narrower lane (2.5m)
                            self.tracked_objects[obj_id] = {
                                'distance' distance,
                                'x_distance' x_dist,
                                'y_distance' y_dist,
                                'vx' vx,
                                'vy' parsed['vy'],
                                'timestamp' time.time()
                            }

                self._process_target_detection()

            except Exception as e
                if self.is_running
                    self.log_message(fRadar error {e})

            time.sleep(0.01)

    def _process_target_detection(self)
        Improved target detection with smoothing
        current_time = time.time()

        # Clean up old objects
        self.tracked_objects = {
            k v for k, v in self.tracked_objects.items()
            if current_time - v['timestamp']  1.0
        }

        if self.tracked_objects
            # Find closest target
            closest_target = min(self.tracked_objects.values(), key=lambda x x['distance'])
            raw_distance = closest_target['distance']
            
            # Smooth distance measurement
            self.distance_history.append(raw_distance)
            if len(self.distance_history)  5
                self.distance_history.pop(0)
            
            # Use median filter for smoothing
            self.target_object_distance = np.median(self.distance_history)
            self.target_object_velocity = abs(closest_target['vx'])
            
            # Calculate relative velocity
            self.target_relative_velocity = closest_target['vx'] - (self.current_speed  3.6)

            # Store target history
            self.target_history.append({
                'distance' self.target_object_distance,
                'velocity' self.target_object_velocity,
                'timestamp' current_time
            })

            # Keep only last 2 seconds
            self.target_history = [
                h for h in self.target_history 
                if current_time - h['timestamp']  2.0
            ]

            # Movement detection
            self._detect_target_movement()
            self.target_was_detected = True
            self.consecutive_detections += 1

        else
            # No target - gradual transition
            if self.consecutive_detections  0
                self.consecutive_detections -= 1
            
            if self.consecutive_detections == 0
                self.target_object_distance = float('inf')
                self.target_object_velocity = 0.0
                self.target_relative_velocity = 0.0
                self.target_is_moving = False
                self.target_movement_confirmed = False

    def _detect_target_movement(self)
        Improved movement detection
        
        # Method 1 Velocity-based
        velocity_moving = self.target_object_velocity  self.target_movement_threshold
        
        # Method 2 Distance change over time
        position_moving = False
        if len(self.target_history) = 10
            old_distances = [h['distance'] for h in self.target_history[-10-5]]
            new_distances = [h['distance'] for h in self.target_history[-5]]
            
            if old_distances and new_distances
                old_avg = np.mean(old_distances)
                new_avg = np.mean(new_distances)
                distance_change = abs(old_avg - new_avg)
                position_moving = distance_change  0.3
        
        # Combined detection
        currently_moving = velocity_moving or position_moving
        
        if currently_moving and not self.target_is_moving
            self.target_is_moving = True
            self.movement_detection_time = time.time()
            self.log_message(fTARGET MOVING Vel={self.target_object_velocity.2f}ms, Dist={self.target_object_distance.1f}m)
        
        elif not currently_moving and self.target_is_moving
            self.target_is_moving = False
            self.target_movement_confirmed = False
            self.log_message(TARGET STOPPED)
        
        # Confirm after 0.5 seconds (faster confirmation)
        if (self.target_is_moving and 
            time.time() - self.movement_detection_time  0.5)
            self.target_movement_confirmed = True

    # === IMPROVED DISTANCE-BASED CONTROL ===

    def calculate_target_speed_from_distance(self)
        Calculate target speed using distance error PID
        
        if not self.acc_active or not self.target_movement_confirmed
            self.target_speed = 0.0
            self.distance_pid_integral = 0.0
            return
        
        distance = self.target_object_distance
        
        # Distance error (positive = too far, negative = too close)
        distance_error = distance - self.desired_following_distance
        
        # Apply deadband
        if abs(distance_error)  self.distance_deadband
            distance_error = 0.0
        
        dt = self.control_dt
        
        # Distance PID
        self.distance_pid_integral += distance_error  dt
        self.distance_pid_integral = np.clip(self.distance_pid_integral, -10, 10)
        
        derivative = (distance_error - self.distance_pid_last_error)  dt
        self.distance_pid_last_error = distance_error
        
        # Calculate speed adjustment from distance error
        speed_adjustment = (
            self.distance_pid_kp  distance_error +
            self.distance_pid_ki  self.distance_pid_integral +
            self.distance_pid_kd  derivative
        )
        
        # Base speed from zone
        if distance = self.emergency_zone
            base_speed = 0.0
        elif distance = self.close_zone
            base_speed = 5.0
        elif distance = self.approach_zone
            base_speed = 12.0
        elif distance = self.comfort_zone_max
            base_speed = 18.0
        elif distance = self.moderate_zone
            base_speed = 22.0
        else
            base_speed = self.max_cruise_speed
        
        # Apply adjustment
        self.target_speed = base_speed + speed_adjustment
        self.target_speed = np.clip(self.target_speed, 0, self.max_cruise_speed)
        
        self.log_message(fDISTANCE CONTROL Dist={distance.1f}m, Error={distance_error.2f}m, 
                        fBase={base_speed.1f}, Adj={speed_adjustment.1f}, Target={self.target_speed.1f}kmh)

    # === IMPROVED THROTTLE PID ===

    def calculate_throttle_from_speed(self)
        Calculate throttle using speed error PID
        
        speed_error = self.target_speed - self.current_speed
        
        # Apply speed deadband
        if abs(speed_error)  self.speed_deadband
            speed_error = 0.0
        
        dt = self.control_dt
        
        # Speed PID
        self.speed_pid_integral += speed_error  dt
        self.speed_pid_integral = np.clip(self.speed_pid_integral, -20, 20)
        
        derivative = (speed_error - self.speed_pid_last_error)  dt
        self.speed_pid_last_error = speed_error
        
        # PID output
        self.throttle_pid_output = (
            self.speed_pid_kp  speed_error +
            self.speed_pid_ki  self.speed_pid_integral +
            self.speed_pid_kd  derivative
        )
        
        self.throttle_pid_output = np.clip(self.throttle_pid_output, 0, 100)
        
        self.log_message(fSPEED PID Error={speed_error.2f}kmh, Output={self.throttle_pid_output.1f}%)

    def apply_throttle_control(self)
        Apply throttle with improved logic
        
        if self.throttle_pid_output  5.0
            # Positive PID Apply throttle
            target_throttle = np.clip(self.throttle_pid_output, 
                                     self.min_throttle_for_movement, 
                                     self.max_throttle_limit)
        elif self.target_speed  0 and self.current_speed  self.target_speed + 2
            # Need to slow down Coast with minimal throttle
            target_throttle = self.min_throttle_for_movement  0.4
        elif self.target_speed  0
            # Maintain minimum throttle
            target_throttle = self.min_throttle_for_movement
        else
            # No throttle
            target_throttle = 0
        
        # Smooth ramping
        if target_throttle  self.current_throttle
            self.current_throttle = min(target_throttle,
                                       self.current_throttle + self.throttle_ramp_rate)
        else
            self.current_throttle = max(target_throttle,
                                       self.current_throttle - self.throttle_ramp_rate)
        
        self.log_message(fTHROTTLE Current={self.current_throttle.1f}%, Target={target_throttle.1f}%)

    # === EMERGENCY BRAKE ===

    def check_emergency_brake(self)
        Improved emergency brake logic
        current_time = time.time()
        
        # Emergency condition
        should_brake = (self.target_movement_confirmed and 
                       self.target_object_distance  self.min_safe_distance)
        
        if should_brake and not self.emergency_brake_active
            # Apply emergency brake
            self.emergency_brake_active = True
            self.emergency_brake_time = current_time
            self.current_brake = 100
            self.current_throttle = 0
            self.reset_all_pid()
            self.log_message(fEMERGENCY BRAKE Distance={self.target_object_distance.1f}m)
        
        elif self.emergency_brake_active
            # Check for release
            time_elapsed = current_time - self.emergency_brake_time
            distance_safe = self.target_object_distance  self.brake_release_distance
            
            if time_elapsed  self.emergency_brake_duration or distance_safe
                self.emergency_brake_active = False
                self.current_brake = 0
                self.reset_all_pid()
                self.log_message(fBRAKE RELEASED Distance={self.target_object_distance.1f}m)

    def send_control_command(self)
        Send control command to vehicle
        
        throttle_cmd = int(np.clip(self.current_throttle, 0, 100))
        brake_cmd = int(np.clip(self.current_brake, 0, 100))
        
        command = [
            throttle_cmd,
            0x00,
            brake_cmd,
            0x00,
            self.current_steering,
            0x00, 0x00, 0x00
        ]
        
        enqueue_cmd(command)
        send_gnss_speed(self.current_speed)
        
        if throttle_cmd  0 or brake_cmd  0
            self.log_message(fCMD T={throttle_cmd}% B={brake_cmd}%  
                           fSpeed={self.current_speed.1f}{self.target_speed.1f}kmh  
                           fDist={self.target_object_distance.1f}m)

    # === MAIN CONTROL LOOP ===

    def control_loop(self)
        Main control loop with improved logic
        self.log_message(CONTROL LOOP STARTED)
        
        while self.is_running and not self.emergency_stop
            current_time = time.time()
            dt = current_time - self.last_control_time
            
            if dt = self.control_dt
                self.last_control_time = current_time
                
                if self.acc_active
                    # Step 1 Calculate target speed from distance
                    self.calculate_target_speed_from_distance()
                    
                    # Step 2 Calculate throttle from speed error
                    self.calculate_throttle_from_speed()
                    
                    # Step 3 Apply throttle control
                    self.apply_throttle_control()
                    
                    # Step 4 Check emergency brake
                    self.check_emergency_brake()
                    
                    # Step 5 Send commands
                    self.send_control_command()
                
                else
                    # ACC inactive
                    self.target_speed = 0.0
                    self.current_throttle = max(0, self.current_throttle - self.throttle_ramp_rate)
                    self.current_brake = 0
                    self.send_control_command()
            
            time.sleep(0.02)

    # === CAMERA DISPLAY ===

    def camera_loop(self)
        Camera display with status
        self.log_message(Camera display started)
        
        while self.is_running
            ret, frame = self.cap.read()
            if not ret
                break
            
            self.draw_status_overlay(frame)
            cv2.imshow('Fixed Throttle-Only ACC - 8m Following Distance', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q')
                self.emergency_stop = True
                break
            elif key == ord('a')
                self.toggle_acc()
            elif key == ord(' ')
                self.manual_emergency_brake()

    def draw_status_overlay(self, frame)
        Draw improved status overlay
        h, w = frame.shape[2]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 400), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        y = 35
        spacing = 25
        
        # Title
        cv2.putText(frame, FIXED THROTTLE-ONLY ACC (8m Following), (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += spacing
        
        # ACC Status
        acc_color = (0, 255, 0) if self.acc_active else (0, 0, 255)
        acc_text = ACTIVE if self.acc_active else INACTIVE
        cv2.putText(frame, fStatus {acc_text}, (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, acc_color, 2)
        y += spacing
        
        # Target status
        if self.target_movement_confirmed
            target_color = (0, 255, 0)
            target_text = fTRACKING ({self.target_object_velocity.2f}ms)
        elif self.target_is_moving
            target_color = (0, 255, 255)
            target_text = DETECTING...
        else
            target_color = (128, 128, 128)
            target_text = WAITING
        
        cv2.putText(frame, fTarget {target_text}, (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, target_color, 2)
        y += spacing
        
        # Distance with error
        if self.target_object_distance != float('inf')
            distance_error = self.target_object_distance - self.desired_following_distance
            
            if abs(distance_error)  self.distance_deadband
                dist_color = (0, 255, 0)  # Perfect
                status = PERFECT
            elif distance_error  0
                dist_color = (0, 255, 255)  # Too far
                status = TOO FAR
            else
                dist_color = (0, 165, 255)  # Too close
                status = TOO CLOSE
            
            cv2.putText(frame, fDistance {self.target_object_distance.1f}m (Target 8.0m) [{status}],
                       (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
            y += spacing
            
            cv2.putText(frame, fError {distance_error+.2f}m, (20, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)
        else
            cv2.putText(frame, Distance No Target, (20, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        y += spacing  2
        
        # Speed
        cv2.putText(frame, fSpeed {self.current_speed.1f}  {self.target_speed.1f} kmh,
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += spacing
        
        # Throttle
        throttle_color = (0, 255, 0) if self.current_throttle  5 else (128, 128, 128)
        cv2.putText(frame, fThrottle {self.current_throttle.1f}% (PID {self.throttle_pid_output.1f}),
                   (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, throttle_color, 2)
        y += spacing
        
        # Brake
        if self.emergency_brake_active
            cv2.putText(frame, fEMERGENCY BRAKE {self.current_brake.0f}%,
                       (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else
            cv2.putText(frame, Emergency Brake OFF,
                       (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        y += spacing
        
        # Control mode
        if self.emergency_brake_active
            mode = EMERGENCY STOP
            mode_color = (0, 0, 255)
        elif self.current_throttle  5
            mode = ACCELERATING
            mode_color = (0, 255, 0)
        elif self.target_speed  0
            mode = COASTING
            mode_color = (255, 255, 0)
        else
            mode = IDLE
            mode_color = (128, 128, 128)
        
        cv2.putText(frame, fMode {mode}, (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
        y += spacing
        
        # Controls
        cv2.putText(frame, Controls 'a'=Toggle ACC, 'q'=Quit, SPACE=E-Brake,
                   (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # === SYSTEM CONTROL ===

    def toggle_acc(self)
        Toggle ACC system
        self.acc_active = not self.acc_active
        if self.acc_active
            self.log_message(ACC ACTIVATED)
            self.reset_all_pid()
        else
            self.log_message(ACC DEACTIVATED)
            self.current_throttle = 0
            self.current_brake = 0

    def manual_emergency_brake(self)
        Manual emergency brake
        self.log_message(MANUAL EMERGENCY BRAKE)
        self.emergency_brake_active = True
        self.emergency_brake_time = time.time()
        self.current_throttle = 0
        self.current_brake = 100
        self.reset_all_pid()

    def reset_all_pid(self)
        Reset all PID controllers
        self.distance_pid_integral = 0.0
        self.distance_pid_last_error = 0.0
        self.speed_pid_integral = 0.0
        self.speed_pid_last_error = 0.0
        self.throttle_pid_output = 0.0

    # === SYSTEM STARTUPSHUTDOWN ===

    def start(self)
        Start the ACC system
        self.log_message(Starting Fixed ACC System)
        
        if not self.setup_camera()
            return False
        if not self.setup_radar()
            return False
        if not self.setup_gnss()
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
        
        self.log_message(All systems started successfully)
        
        # Display startup info
        print(n + =80)
        print(FIXED THROTTLE-ONLY ADAPTIVE CRUISE CONTROL)
        print(=80)
        print(🎯 KEY IMPROVEMENTS)
        print(  ✓ Dual PID control (Distance → Speed → Throttle))
        print(  ✓ Target following distance 8.0 meters)
        print(  ✓ Distance deadband ±0.5m tolerance)
        print(  ✓ Improved target tracking with smoothing)
        print(  ✓ Better throttle ramping and control)
        print()
        print(📏 DISTANCE ZONES)
        print(  •  3m Emergency brake)
        print(  • 3-5m Very slow (5 kmh))
        print(  • 5-7m Approaching (12 kmh))
        print(  • 7.5-8.5m COMFORT ZONE (18 kmh) ← TARGET)
        print(  • 8.5-12m Moderate following (22 kmh))
        print(  •  12m Normal speed (25 kmh))
        print()
        print(🎮 CONTROLS)
        print(  • 'a' key Toggle ACC onoff)
        print(  • 'q' key Emergency stop and quit)
        print(  • SPACE key Manual emergency brake)
        print()
        print(⚙️ PID PARAMETERS)
        print(f  • Distance PID Kp={self.distance_pid_kp}, Ki={self.distance_pid_ki}, Kd={self.distance_pid_kd})
        print(f  • Speed PID Kp={self.speed_pid_kp}, Ki={self.speed_pid_ki}, Kd={self.speed_pid_kd})
        print(=80)
        
        # Wait for camera thread
        try
            self.camera_thread.join()
        except KeyboardInterrupt
            self.log_message(Keyboard interrupt received)
        
        self.stop()
        return True
    
    def stop(self)
        Gracefully stop the system
        self.log_message(Stopping ACC System)
        self.is_running = False
        
        # Send stop command
        stop_command = [0x00, 0x00, 0x64, 0x00, 0x32, 0x00, 0x00, 0x00]
        enqueue_cmd(stop_command)
        
        # Cleanup hardware
        if self.cap
            self.cap.release()
        if self.radar_ch
            radar.tearDownChannel(self.radar_ch)
        if self.gnss_serial
            self.gnss_serial.close()
        
        cv2.destroyAllWindows()
        
        if self.log_file
            self.log_file.write(f END TIME {datetime.datetime.now()} n)
            self.log_file.close()
        
        self.log_message(ACC System stopped successfully)


def main()
    Main function
    print(=== BAJA SAE India 2025 - FIXED THROTTLE-ONLY ACC ===)
    print(n🔧 FIXES IMPLEMENTED)
    print(  1. Dual-stage PID control for better distance maintenance)
    print(  2. Distance error feedback with ±0.5m deadband)
    print(  3. Improved target detection with median filtering)
    print(  4. Better throttle ramping and speed control)
    print(  5. Faster movement confirmation (0.5s))
    print(  6. Narrower lane filtering (2.5m) for better target selection)
    print(  7. Smoother transitions between control zones)
    print(n🎯 Target Following Distance 8.0 meters)
    
    input(nPress Enter to start the FIXED ACC system...)
    
    # Create and start ACC system
    acc = ThrottleOnlyACC(camera_id=0, radar_channel=1, gnss_port=devttyTHS1)
    
    try
        acc.start()
    except Exception as e
        print(fSystem error {e})
        acc.stop()


if __name__ == __main__
    main()