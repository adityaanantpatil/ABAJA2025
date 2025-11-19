#!/usr/bin/env python3
"""
Autonomous Driving Script with Radar-based Object Detection
- Gradual acceleration: 10%, 20%, 40%, 60%, 100%
- Emergency braking when object detected within 10 meters
- Live camera display with status information
"""

import threading
import time
import datetime
import cv2
import numpy as np
from typing import Optional, Dict, Any
import struct
from canlib import Frame, canlib
from canlib.canlib import ChannelData

# Import from existing modules
from can_communication import enqueue_cmd, send_gnss_speed
import radar


class AutonomousDriver:
    def __init__(self, camera_id=0, radar_channel=1):
        # Vehicle control parameters
        self.acceleration_levels = [10, 20, 40, 60, 100]  # Gradual acceleration
        self.current_accel_index = 0
        self.current_acceleration = 0
        self.current_brake = 0
        self.current_steering = 0x32  # Centered steering (50 in decimal)
        self.current_speed = 0.0
        
        # Safety parameters
        self.emergency_brake_distance = 10.0  # meters
        self.is_braking = False
        self.is_running = True
        self.emergency_stop = False
        
        # Object detection
        self.closest_object_distance = float('inf')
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
        self.last_acceleration_increase = time.time()
        self.acceleration_interval = 3.0  # 3 seconds between increases
        
        # Logging
        self.log_file = None
        self.setup_logging()

    def setup_logging(self):
        """Setup logging for the autonomous driving session"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"autonomous_driving_log_{timestamp}.txt"
        self.log_file = open(log_filename, 'w')
        self.log_file.write("*** AUTONOMOUS DRIVING LOG ***\n")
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
                        obj_id = parsed['tracking_id']
                        distance = np.sqrt(parsed['x_distance']**2 + parsed['y_distance']**2)
                        
                        # Update tracked objects
                        self.tracked_objects[obj_id] = {
                            'distance': distance,
                            'x_distance': parsed['x_distance'],
                            'y_distance': parsed['y_distance'],
                            'vx': parsed['vx'],
                            'vy': parsed['vy'],
                            'timestamp': time.time()
                        }
                        
                        # Find closest object
                        self.closest_object_distance = min(
                            [obj['distance'] for obj in self.tracked_objects.values()] + [float('inf')]
                        )
                
                # Clean up old objects (older than 2 seconds)
                current_time = time.time()
                self.tracked_objects = {
                    k: v for k, v in self.tracked_objects.items() 
                    if current_time - v['timestamp'] < 2.0
                }
                
            except Exception as e:
                if self.is_running:  # Only log if we're still supposed to be running
                    self.log_message(f"Radar read error: {e}")
                time.sleep(0.01)

    def control_loop(self):
        """Main vehicle control logic"""
        self.log_message("Control loop started")
        
        while self.is_running and not self.emergency_stop:
            current_time = time.time()
            
            # Check for emergency braking
            if self.closest_object_distance < self.emergency_brake_distance:
                if not self.is_braking:
                    self.log_message(f"EMERGENCY BRAKE! Object detected at {self.closest_object_distance:.2f}m")
                    self.emergency_brake()
            else:
                if self.is_braking:
                    self.log_message("Object cleared, resuming normal operation")
                    self.is_braking = False
                
                # Gradual acceleration if not braking
                if (current_time - self.last_acceleration_increase > self.acceleration_interval and 
                    self.current_accel_index < len(self.acceleration_levels)):
                    
                    self.current_acceleration = self.acceleration_levels[self.current_accel_index]
                    self.log_message(f"Increasing acceleration to {self.current_acceleration}%")
                    self.current_accel_index += 1
                    self.last_acceleration_increase = current_time
            
            # Send CAN command
            self.send_control_command()
            
            # Send GNSS speed (simulate current speed based on acceleration)
            self.update_speed()
            send_gnss_speed(self.current_speed)
            
            time.sleep(0.1)  # 10Hz control loop

    def emergency_brake(self):
        """Apply emergency braking"""
        self.is_braking = True
        self.current_acceleration = 0
        self.current_brake = 100  # Full brake
        self.current_accel_index = 0  # Reset acceleration progression

    def send_control_command(self):
        """Send CAN control command"""
        # Command format: [acceleration, 0x00, brake, 0x00, steering, 0x00, 0x00, 0x00]
        if self.is_braking:
            accel_hex = 0x00
            brake_hex = self.current_brake
        else:
            accel_hex = self.current_acceleration
            brake_hex = 0x00
        
        command = [accel_hex, 0x00, brake_hex, 0x00, self.current_steering, 0x00, 0x00, 0x00]
        enqueue_cmd(command)

    def update_speed(self):
        """Simple speed simulation based on acceleration/braking"""
        if self.is_braking:
            self.current_speed = max(0, self.current_speed - 2.0)  # Decelerate
        else:
            # Accelerate based on current acceleration level
            accel_factor = self.current_acceleration / 100.0
            self.current_speed = min(60.0, self.current_speed + accel_factor * 0.5)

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
            cv2.imshow('Autonomous Driving - Live View', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.log_message("Emergency stop requested by user")
                self.emergency_stop = True
                break
            elif key == ord(' '):  # Spacebar for emergency brake
                self.log_message("Manual emergency brake activated")
                self.emergency_brake()

    def draw_status_overlay(self, frame):
        """Draw status information on camera frame"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status text
        y_offset = 35
        line_height = 25
        
        # Vehicle status
        status_color = (0, 255, 0) if not self.is_braking else (0, 0, 255)
        status_text = "BRAKING" if self.is_braking else "DRIVING"
        cv2.putText(frame, f"Status: {status_text}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        y_offset += line_height
        
        # Speed and acceleration
        cv2.putText(frame, f"Speed: {self.current_speed:.1f} km/h", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height
        
        cv2.putText(frame, f"Acceleration: {self.current_acceleration}%", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height
        
        cv2.putText(frame, f"Brake: {self.current_brake}%", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height
        
        # Object detection
        if self.closest_object_distance != float('inf'):
            distance_color = (0, 0, 255) if self.closest_object_distance < self.emergency_brake_distance else (0, 255, 255)
            cv2.putText(frame, f"Closest Object: {self.closest_object_distance:.1f}m", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, distance_color, 2)
        else:
            cv2.putText(frame, "No Objects Detected", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += line_height
        
        cv2.putText(frame, f"Tracked Objects: {len(self.tracked_objects)}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height
        
        # Controls
        cv2.putText(frame, "Press 'q' to quit, SPACE for emergency brake", (20, h-30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    def start(self):
        """Start the autonomous driving system"""
        self.log_message("Starting Autonomous Driving System")
        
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
        self.log_message("Stopping Autonomous Driving System")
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
    print("=== Autonomous Driving System ===")
    print("Features:")
    print("- Gradual acceleration: 10% -> 20% -> 40% -> 60% -> 100%")
    print("- Emergency braking when object < 10m")
    print("- Live camera display with status")
    print("- CAN communication for vehicle control")
    print("- Radar-based object detection")
    print()
    print("Controls:")
    print("- 'q' key: Emergency stop and quit")
    print("- SPACE key: Manual emergency brake")
    print("- Ctrl+C: Force quit")
    print()
    
    input("Press Enter to start the system...")
    
    # Create and start the autonomous driver
    driver = AutonomousDriver(camera_id=0, radar_channel=1)
    
    try:
        driver.start()
    except Exception as e:
        print(f"System error: {e}")
        driver.stop()


if __name__ == "__main__":
    main()