import datetime
import os
import struct
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from canlib import Frame, canlib
from canlib.canlib import ChannelData
from collections import defaultdict
import numpy as np

class RadarVisualizer:
    def __init__(self, channel=1):
        self.channel = channel
        self.ch = None
        
        # Data storage
        self.tracked_objects = {}
        self.dynamic_objects = {}
        self.static_objects = {}
        self.alarm_distances = {}
        self.ego_speed = 0
        self.alert_zone = {'X': 40, 'Xi': 0.5, 'Yw': 3}
        
        # Statistics
        self.stats = {
            'tracked_count': 0,
            'dynamic_count': 0,
            'static_count': 0,
            'last_update': None
        }
        
        # Setup plot
        self.setup_plot()
        
    def setup_channel(self):
        """Setup CAN channel for radar communication"""
        self.ch = canlib.openChannel(self.channel, 0)
        print(f"Using channel: {ChannelData(self.channel).channel_name}")
        print(f"EAN: {ChannelData(self.channel).card_upc_no}")
        self.ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
        self.ch.setBusParams(canlib.canBITRATE_500K)
        self.ch.busOn()
        print("CAN channel initialized successfully")
        
    def setup_plot(self):
        """Setup matplotlib visualization"""
        self.fig, (self.ax_main, self.ax_info) = plt.subplots(1, 2, figsize=(16, 8))
        self.fig.suptitle('Starkenn Orion Radar - Real-time Object Detection', fontsize=16)
        
        # Main radar view
        self.ax_main.set_xlim(-10, 160)
        self.ax_main.set_ylim(-10, 10)
        self.ax_main.set_xlabel('X Distance (m) - Forward', fontsize=12)
        self.ax_main.set_ylabel('Y Distance (m) - Lateral', fontsize=12)
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.set_aspect('equal')
        
        # Info panel
        self.ax_info.axis('off')
        
    def decode_can_message(self, msg):
        """Decode CAN messages from radar"""
        can_id = msg.id
        data = msg.data
        
        try:
            if can_id == 0x701:  # Tracked Object Control
                self.stats['tracked_count'] = data[0]
                
            elif 0x710 <= can_id <= 0x72F:  # Tracked Object Info
                obj = self.parse_object_data(data, has_tracking_id=True)
                if obj:
                    self.tracked_objects[can_id] = obj
                    
            elif can_id == 0x501:  # Dynamic Object Control
                self.stats['dynamic_count'] = data[0]
                
            elif 0x510 <= can_id <= 0x52F:  # Dynamic Object Info
                obj = self.parse_object_data(data)
                if obj:
                    self.dynamic_objects[can_id] = obj
                    
            elif can_id == 0x581:  # Static Object Control
                self.stats['static_count'] = data[0]
                
            elif 0x590 <= can_id <= 0x5AF:  # Static Object Info
                obj = self.parse_object_data(data)
                if obj:
                    self.static_objects[can_id] = obj
                    
            elif can_id == 0x6F1:  # Alarm Distance Message
                self.alarm_distances = {
                    'Level_1_Static': data[0] * 0.5,
                    'Level_2_Static': data[1] * 0.5,
                    'Level_3_Static': data[2] * 0.5,
                    'Level_1_Dynamic': data[3] * 0.5,
                    'Level_2_Dynamic': data[4] * 0.5,
                    'Level_3_Dynamic': data[5] * 0.5,
                }
                
        except Exception as e:
            print(f"Error decoding CAN ID 0x{can_id:X}: {e}")
    
    def parse_object_data(self, data, has_tracking_id=False):
        """Parse object data from CAN message"""
        try:
            # Convert bytes to integer for bit manipulation
            data_int = int.from_bytes(data[:8], byteorder='little')
            
            # Extract X_distance (13 bits, offset -60.8, factor 0.032)
            x_raw = (data_int >> 0) & 0x1FFF
            x_distance = (x_raw * 0.032) - 60.8
            
            # Extract Y_distance (12 bits, offset -131.072, factor 0.064)
            y_raw = (data_int >> 13) & 0xFFF
            y_distance = (y_raw * 0.064) - 131.072
            
            # Extract Vx (11 bits, offset -102.4, factor 0.1)
            vx_raw = (data_int >> 25) & 0x7FF
            vx = (vx_raw * 0.1) - 102.4
            
            # Extract Vy (11 bits, offset -102.4, factor 0.1)
            vy_raw = (data_int >> 36) & 0x7FF
            vy = (vy_raw * 0.1) - 102.4
            
            obj = {
                'x': x_distance,
                'y': y_distance,
                'vx': vx,
                'vy': vy
            }
            
            if has_tracking_id:
                # Extract Tracking ID (5 bits, offset 1)
                tracking_id_raw = (data_int >> 47) & 0x1F
                obj['tracking_id'] = tracking_id_raw + 1
            
            # Filter out invalid readings
            if -60 <= x_distance <= 150 and -7 <= y_distance <= 7:
                return obj
            return None
            
        except Exception as e:
            print(f"Error parsing object data: {e}")
            return None
    
    def send_ego_speed(self, speed_kmph=0):
        """Send ego vehicle speed to radar (CAN ID 0x3F5)"""
        # Speed range: 0 - 327.66 kmph, factor 0.01
        speed_raw = int(speed_kmph / 0.01)
        speed_raw = max(0, min(speed_raw, 32766))  # 15 bits max
        
        data = bytearray(8)
        data[0] = speed_raw & 0xFF
        data[1] = (speed_raw >> 8) & 0x7F
        
        msg = Frame(id_=0x3F5, data=data, dlc=8)
        self.ch.write(msg)
    
    def send_alert_zone_setup(self, x=40, xi=0.5, yw=3):
        """Send alert zone configuration (CAN ID 0x3C3)"""
        # X: 0-163.33m, factor 0.5
        x_raw = int(x / 0.5)
        x_raw = max(0, min(x_raw, 65535))  # 16 bits
        
        # Xi: 0-12.75m, factor 0.05
        xi_raw = int(xi / 0.05)
        xi_raw = max(0, min(xi_raw, 255))  # 8 bits
        
        # Yw: 0-3m, factor 0.2
        yw_raw = int(yw / 0.2)
        yw_raw = max(0, min(yw_raw, 15))  # 4 bits
        
        data = bytearray(8)
        data[0] = x_raw & 0xFF
        data[1] = (x_raw >> 8) & 0xFF
        data[2] = xi_raw
        data[3] = yw_raw
        
        msg = Frame(id_=0x3C3, data=data, dlc=8)
        self.ch.write(msg)
        
        self.alert_zone = {'X': x, 'Xi': xi, 'Yw': yw}
    
    def read_can_messages(self):
        """Read and process CAN messages"""
        try:
            while True:
                try:
                    msg = self.ch.read(timeout=10)  # 10ms timeout
                    self.decode_can_message(msg)
                    self.stats['last_update'] = datetime.datetime.now()
                except canlib.CanNoMsg:
                    break
                except Exception as e:
                    print(f"Error reading message: {e}")
                    break
        except Exception as e:
            print(f"CAN read error: {e}")
    
    def update_plot(self, frame):
        """Update visualization"""
        self.read_can_messages()
        
        self.ax_main.clear()
        self.ax_main.set_xlim(-10, 160)
        self.ax_main.set_ylim(-10, 10)
        self.ax_main.set_xlabel('X Distance (m) - Forward', fontsize=12)
        self.ax_main.set_ylabel('Y Distance (m) - Lateral', fontsize=12)
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.set_aspect('equal')
        
        # Draw radar position
        self.ax_main.plot(0, 0, 'k^', markersize=15, label='Radar')
        
        # Draw detection zone
        zone_rect = patches.Rectangle(
            (self.alert_zone['Xi'], -self.alert_zone['Yw']),
            self.alert_zone['X'] - self.alert_zone['Xi'],
            2 * self.alert_zone['Yw'],
            linewidth=2, edgecolor='blue', facecolor='none',
            linestyle='--', alpha=0.5, label='Alert Zone'
        )
        self.ax_main.add_patch(zone_rect)
        
        # Draw FOV
        fov_angle = 70  # degrees
        fov_range = 150
        fov_left = patches.Wedge((0, 0), fov_range, 90-fov_angle, 90+fov_angle,
                                  facecolor='yellow', alpha=0.1, label='FOV (±70°)')
        self.ax_main.add_patch(fov_left)
        
        # Plot tracked objects (green)
        for can_id, obj in self.tracked_objects.items():
            self.ax_main.plot(obj['x'], obj['y'], 'go', markersize=10)
            tid = obj.get('tracking_id', '?')
            label = f"T{tid}\n({obj['x']:.1f},{obj['y']:.1f})\nV:({obj['vx']:.1f},{obj['vy']:.1f})"
            self.ax_main.annotate(label, (obj['x'], obj['y']), 
                                fontsize=7, ha='center', va='bottom',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
        
        # Plot dynamic objects (red)
        for can_id, obj in self.dynamic_objects.items():
            self.ax_main.plot(obj['x'], obj['y'], 'ro', markersize=12)
            label = f"DYN\n({obj['x']:.1f},{obj['y']:.1f})\nV:({obj['vx']:.1f},{obj['vy']:.1f})"
            self.ax_main.annotate(label, (obj['x'], obj['y']), 
                                fontsize=7, ha='center', va='bottom',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7))
        
        # Plot static objects (blue)
        for can_id, obj in self.static_objects.items():
            self.ax_main.plot(obj['x'], obj['y'], 'bs', markersize=10)
            label = f"STAT\n({obj['x']:.1f},{obj['y']:.1f})"
            self.ax_main.annotate(label, (obj['x'], obj['y']), 
                                fontsize=7, ha='center', va='bottom',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))
        
        self.ax_main.legend(loc='upper right', fontsize=8)
        self.ax_main.set_title(f'Objects Detected: Tracked={self.stats["tracked_count"]}, '
                              f'Dynamic={self.stats["dynamic_count"]}, Static={self.stats["static_count"]}')
        
        # Update info panel
        self.ax_info.clear()
        self.ax_info.axis('off')
        
        info_text = "RADAR INFORMATION\n" + "="*40 + "\n\n"
        info_text += f"Status: {'ACTIVE' if self.stats['last_update'] else 'WAITING'}\n"
        info_text += f"Last Update: {self.stats['last_update'].strftime('%H:%M:%S.%f')[:-3] if self.stats['last_update'] else 'N/A'}\n\n"
        
        info_text += "DETECTION COUNTS\n" + "-"*40 + "\n"
        info_text += f"Tracked Objects: {self.stats['tracked_count']}\n"
        info_text += f"Dynamic Objects: {self.stats['dynamic_count']}\n"
        info_text += f"Static Objects: {self.stats['static_count']}\n\n"
        
        info_text += "ALERT ZONE CONFIG\n" + "-"*40 + "\n"
        info_text += f"Forward Range: {self.alert_zone['X']:.1f} m\n"
        info_text += f"Ignore Zone: {self.alert_zone['Xi']:.2f} m\n"
        info_text += f"Width: ±{self.alert_zone['Yw']:.1f} m\n\n"
        
        if self.alarm_distances:
            info_text += "ALARM THRESHOLDS\n" + "-"*40 + "\n"
            info_text += "Static Objects:\n"
            info_text += f"  Level 1 (Relaxed): {self.alarm_distances.get('Level_1_Static', 0):.1f} m\n"
            info_text += f"  Level 2 (Nominal): {self.alarm_distances.get('Level_2_Static', 0):.1f} m\n"
            info_text += f"  Level 3 (Strict): {self.alarm_distances.get('Level_3_Static', 0):.1f} m\n"
            info_text += "Dynamic Objects:\n"
            info_text += f"  Level 1 (Relaxed): {self.alarm_distances.get('Level_1_Dynamic', 0):.1f} m\n"
            info_text += f"  Level 2 (Nominal): {self.alarm_distances.get('Level_2_Dynamic', 0):.1f} m\n"
            info_text += f"  Level 3 (Strict): {self.alarm_distances.get('Level_3_Dynamic', 0):.1f} m\n\n"
        
        info_text += "LEGEND\n" + "-"*40 + "\n"
        info_text += "🟢 Green Circle = Tracked Object\n"
        info_text += "🔴 Red Circle = Dynamic Object\n"
        info_text += "🔵 Blue Square = Static Object\n"
        info_text += "🔺 Black Triangle = Radar Position\n\n"
        
        info_text += "RADAR SPECS\n" + "-"*40 + "\n"
        info_text += "Detection Range: 0.15 - 150 m\n"
        info_text += "Horizontal FOV: ±70°\n"
        info_text += "Vertical FOV: ±10°\n"
        info_text += "Frequency: 76-81 GHz\n"
        info_text += "CAN Bitrate: 500 kbps\n"
        
        self.ax_info.text(0.05, 0.95, info_text, transform=self.ax_info.transAxes,
                         fontsize=9, verticalalignment='top', fontfamily='monospace',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    def run(self):
        """Start visualization"""
        try:
            self.setup_channel()
            
            # Send initial configuration
            print("Sending initial radar configuration...")
            self.send_alert_zone_setup(x=40, xi=0.5, yw=3)
            time.sleep(0.1)
            self.send_ego_speed(0)
            
            print("\nStarting visualization...")
            print("Press Ctrl+C to stop")
            
            # Start animation
            ani = FuncAnimation(self.fig, self.update_plot, interval=100, cache_frame_data=False)
            plt.show()
            
        except KeyboardInterrupt:
            print("\nStopping visualization...")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            if self.ch:
                self.ch.busOff()
                self.ch.close()
            print("CAN channel closed")

if __name__ == "__main__":
    print("="*60)
    print("Starkenn Orion Radar Visualizer")
    print("="*60)
    print("\nInitializing radar visualization...")
    
    visualizer = RadarVisualizer(channel=1)
    visualizer.run()
