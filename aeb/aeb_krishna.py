#!/usr/bin/env python3
"""
Autonomous Emergency Braking (AEB) System
- Progressive throttle: 20 → 40 → 60 km/h with 0.5s intervals
- Emergency braking when objects detected within 7 meters
- Continuous radar monitoring with CAN communication
"""

import time
import threading
import struct
import os
from datetime import datetime
from canlib import canlib, Frame
from can_communication import enqueue_cmd, send_gnss_speed, open_channel

class AEBSystem:
    def __init__(self, channel=1):
        """Initialize AEB system with radar and CAN communication"""
        self.channel = channel
        self.ch = None
        self.running = False
        self.aeb_active = False
        self.current_speed = 0.0
        self.target_speed = 20.0  # Start with 20 km/h
        self.speed_stage = 1  # 1=20km/h, 2=40km/h, 3=60km/h
        self.last_speed_increase = time.time()
        
        # AEB parameters
        self.brake_distance = 7.0  # meters
        self.tracked_objects = {}
        
        # Logging
        self.log_file = None
        self.setup_logging()
        
        # Throttle and brake commands
        self.throttle_commands = {
            20: [0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],  # 20% throttle
            40: [0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],  # 40% throttle
            60: [0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],  # 60% throttle
        }
        
        self.brake_command = [0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00]  # Full brake
        self.neutral_command = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]  # Neutral
        
    def setup_logging(self):
        """Setup logging directory and file"""
        os.makedirs("aeb_logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"aeb_logs/aeb_log_{timestamp}.txt"
        self.log_file = open(log_path, 'w')
        print(f"AEB logging to: {log_path}")
        
    def log_message(self, message):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        log_line = f"[{timestamp}] {message}\n"
        self.log_file.write(log_line)
        self.log_file.flush()
        print(f"[{timestamp}] {message}")
        
    def initialize_radar(self):
        """Initialize radar CAN channel"""
        try:
            self.ch = open_channel(self.channel)
            self.log_message(f"Radar initialized on channel {self.channel}")
            return True
        except Exception as e:
            self.log_message(f"Failed to initialize radar: {e}")
            return False
            
    def parse_radar_data(self, frame):
        """Parse radar frame data for tracked objects"""
        if frame.id != 0x752:  # Starkenn radar tracking frame
            return None
            
        if len(frame.data) != 8:
            return None
            
        try:
            # Convert 8 bytes to 64-bit integer
            raw_data = struct.unpack('<Q', frame.data)[0]
            
            # Extract fields according to Starkenn specification
            x_distance_raw = raw_data & 0x1FFF  # 13 bits
            y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
            vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
            vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits
            tracking_id = (raw_data >> 47) & 0x1F  # 5 bits
            
            # Apply conversion factors
            x_distance = x_distance_raw * 0.032 + (-60.8)
            y_distance = y_distance_raw * 0.064 + (-131.072)
            vx = vx_raw * 0.1 + (-102.4)
            vy = vy_raw * 0.1 + (-102.4)
            
            return {
                "x_distance": x_distance,
                "y_distance": y_distance,
                "vx": vx,
                "vy": vy,
                "tracking_id": tracking_id,
            }
        except Exception as e:
            self.log_message(f"Error parsing radar data: {e}")
            return None
            
    def check_emergency_braking(self):
        """Check if emergency braking is needed based on tracked objects"""
        emergency_needed = False
        closest_distance = float('inf')
        
        for obj_id, obj_data in self.tracked_objects.items():
            # Check if object is in front of vehicle (positive X, small Y)
            if obj_data['x_distance'] > 0 and abs(obj_data['y_distance']) < 2.0:
                distance = obj_data['x_distance']
                if distance <= self.brake_distance:
                    emergency_needed = True
                    closest_distance = min(closest_distance, distance)
                    
        if emergency_needed and not self.aeb_active:
            self.log_message(f"AEB ACTIVATED! Object at {closest_distance:.2f}m")
            self.apply_emergency_brake()
            
        return emergency_needed
        
    def apply_emergency_brake(self):
        """Apply emergency braking"""
        self.aeb_active = True
        self.log_message("Applying emergency brake")
        
        # Send brake command
        enqueue_cmd(self.brake_command)
        
        # Send zero speed to radar
        send_gnss_speed(0.0, self.channel)
        
        # Stop throttle progression
        self.target_speed = 0
        self.current_speed = 0
        
    def manage_throttle_progression(self):
        """Manage progressive throttle increase: 20 → 40 → 60 km/h"""
        if self.aeb_active:
            return
            
        current_time = time.time()
        
        # Check if it's time to increase speed (every 0.5 seconds)
        if current_time - self.last_speed_increase >= 0.5:
            if self.speed_stage == 1 and self.target_speed == 20:
                self.target_speed = 40
                self.speed_stage = 2
                self.log_message("Increasing target speed to 40 km/h")
                self.last_speed_increase = current_time
                
            elif self.speed_stage == 2 and self.target_speed == 40:
                self.target_speed = 60
                self.speed_stage = 3
                self.log_message("Increasing target speed to 60 km/h")
                self.last_speed_increase = current_time
                
        # Apply throttle command based on target speed
        if self.target_speed in self.throttle_commands:
            enqueue_cmd(self.throttle_commands[self.target_speed])
            
        # Update current speed (simulated - in real system, get from vehicle CAN)
        if self.current_speed < self.target_speed:
            self.current_speed = min(self.current_speed + 1.0, self.target_speed)
            
        # Send current speed to radar
        send_gnss_speed(self.current_speed, self.channel)
        
    def radar_monitoring_thread(self):
        """Background thread for radar data monitoring"""
        frame_count = 0
        last_stats_time = time.time()
        
        self.log_message("Starting radar monitoring thread")
        
        while self.running:
            try:
                frame = self.ch.read(timeout=100)  # 100ms timeout
                frame_count += 1
                
                # Parse radar data
                radar_data = self.parse_radar_data(frame)
                if radar_data:
                    obj_id = radar_data['tracking_id']
                    self.tracked_objects[obj_id] = radar_data
                    
                    # Log tracked object
                    self.log_message(
                        f"Tracked Object {obj_id}: "
                        f"X={radar_data['x_distance']:.2f}m, "
                        f"Y={radar_data['y_distance']:.2f}m, "
                        f"VX={radar_data['vx']:.2f}m/s, "
                        f"VY={radar_data['vy']:.2f}m/s"
                    )
                    
                    # Check for emergency braking
                    self.check_emergency_braking()
                    
                # Print statistics every 100 frames
                current_time = time.time()
                if frame_count % 100 == 0:
                    elapsed_time = current_time - last_stats_time
                    fps = 100 / elapsed_time if elapsed_time > 0 else 0
                    self.log_message(f"Stats: {frame_count} frames, {fps:.1f} FPS")
                    last_stats_time = current_time
                    
            except canlib.CanNoMsg:
                # No message available, continue
                continue
            except Exception as e:
                self.log_message(f"Error in radar monitoring: {e}")
                time.sleep(0.1)
                
    def control_loop(self):
        """Main control loop"""
        self.log_message("Starting AEB control loop")
        
        while self.running:
            try:
                # Manage throttle progression
                self.manage_throttle_progression()
                
                # Clean up old tracked objects (older than 1 second)
                current_time = time.time()
                objects_to_remove = []
                for obj_id in self.tracked_objects:
                    # In real implementation, add timestamp to tracked objects
                    pass
                    
                # Sleep for control loop timing (50Hz)
                time.sleep(0.02)
                
            except Exception as e:
                self.log_message(f"Error in control loop: {e}")
                time.sleep(0.1)
                
    def start(self):
        """Start the AEB system"""
        if not self.initialize_radar():
            return False
            
        self.running = True
        self.log_message("AEB System starting...")
        self.log_message("Make sure radar is powered (12V) and CAN connections are proper")
        self.log_message("Throttle progression: 20 km/h → 40 km/h → 60 km/h")
        self.log_message(f"Emergency braking distance: {self.brake_distance}m")
        
        # Start radar monitoring thread
        self.radar_thread = threading.Thread(target=self.radar_monitoring_thread)
        self.radar_thread.daemon = True
        self.radar_thread.start()
        
        # Start main control loop
        try:
            self.control_loop()
        except KeyboardInterrupt:
            self.log_message("Received stop signal")
        finally:
            self.stop()
            
        return True
        
    def stop(self):
        """Stop the AEB system"""
        self.log_message("Stopping AEB system...")
        self.running = False
        
        # Apply neutral command
        enqueue_cmd(self.neutral_command)
        
        # Close radar channel
        if self.ch:
            self.ch.busOff()
            self.ch.close()
            
        # Close log file
        if self.log_file:
            self.log_file.close()
            
        self.log_message("AEB system stopped")

def main():
    """Main function"""
    print("=" * 60)
    print("Autonomous Emergency Braking (AEB) System")
    print("=" * 60)
    print("Features:")
    print("- Progressive throttle: 20 → 40 → 60 km/h")
    print("- Emergency braking at 7m distance")
    print("- Continuous radar monitoring")
    print("- CAN communication for vehicle control")
    print("=" * 60)
    
    # Initialize AEB system
    aeb = AEBSystem(channel=1)  # Use channel 1 for radar
    
    try:
        aeb.start()
    except Exception as e:
        print(f"AEB system error: {e}")
    finally:
        print("AEB system terminated")

if __name__ == "__main__":
    main()
