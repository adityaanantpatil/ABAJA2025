import datetime
import os
import struct
import threading
import time
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np

import serial
from canlib import Frame, canlib
from canlib.canlib import ChannelData

from gnss import parse_rmc


class SpeedHandler:
    def __init__(self):
        self.current_speed = 0.0
        self.lock = threading.Lock()

    def update_speed(self, speed_kmh):
        with self.lock:
            self.current_speed = speed_kmh

    def get_speed(self):
        with self.lock:
            return self.current_speed


class RadarObjectManager:
    def __init__(self, max_history=50):
        self.static_objects = {}
        self.dynamic_objects = {}
        self.tracked_objects = {}
        self.object_history = defaultdict(lambda: deque(maxlen=max_history))
        self.lock = threading.Lock()
        self.last_update = time.time()
        
        # Statistics
        self.stats = {
            'static_count': 0,
            'dynamic_count': 0,
            'tracked_count': 0,
            'total_frames': 0
        }

    def update_static_object(self, object_id, data):
        with self.lock:
            self.static_objects[object_id] = {
                **data,
                'timestamp': time.time(),
                'type': 'static'
            }
            self.object_history[f'static_{object_id}'].append(data)
            self.last_update = time.time()

    def update_dynamic_object(self, object_id, data):
        with self.lock:
            self.dynamic_objects[object_id] = {
                **data,
                'timestamp': time.time(),
                'type': 'dynamic'
            }
            self.object_history[f'dynamic_{object_id}'].append(data)
            self.last_update = time.time()

    def update_tracked_object(self, object_id, data):
        with self.lock:
            self.tracked_objects[object_id] = {
                **data,
                'timestamp': time.time(),
                'type': 'tracked'
            }
            self.object_history[f'tracked_{object_id}'].append(data)
            self.last_update = time.time()

    def get_all_objects(self):
        with self.lock:
            current_time = time.time()
            # Remove old objects (older than 2 seconds)
            for obj_dict in [self.static_objects, self.dynamic_objects, self.tracked_objects]:
                to_remove = []
                for obj_id, obj_data in obj_dict.items():
                    if current_time - obj_data['timestamp'] > 2.0:
                        to_remove.append(obj_id)
                for obj_id in to_remove:
                    del obj_dict[obj_id]
            
            return (
                dict(self.static_objects),
                dict(self.dynamic_objects),
                dict(self.tracked_objects)
            )

    def update_stats(self, static_count=None, dynamic_count=None, tracked_count=None):
        with self.lock:
            if static_count is not None:
                self.stats['static_count'] = static_count
            if dynamic_count is not None:
                self.stats['dynamic_count'] = dynamic_count
            if tracked_count is not None:
                self.stats['tracked_count'] = tracked_count
            self.stats['total_frames'] += 1


def gnss_thread_function(speed_handler):
    port = "/dev/ttyTHS1"
    baud = 115200

    try:
        with serial.Serial(port, baud, timeout=1) as ser:
            print(f"GNSS: Listening on {port} at {baud} baud...")
            while True:
                line = ser.readline().decode(errors="ignore").strip()
                if line.startswith("$GNRMC"):
                    speed_kmh = parse_rmc(line)
                    if speed_kmh is not None:
                        speed_handler.update_speed(speed_kmh)
    except Exception as e:
        print(f"GNSS thread error: {e}")


def setUpChannel(channel=1, openFlags=canlib.canOPEN_ACCEPT_VIRTUAL, 
                 bitrate=canlib.canBITRATE_500K, bitrateFlags=canlib.canDRIVER_NORMAL):
    ch = canlib.openChannel(channel, openFlags)
    print(f"Using channel: {ChannelData(channel).channel_name}, EAN: {ChannelData(channel).card_upc_no}")
    ch.setBusOutputControl(bitrateFlags)
    ch.setBusParams(bitrate)
    ch.busOn()
    return ch


def parse_static_object(data):
    """Parse CAN ID 0x590–0x5AF (static object info)"""
    if len(data) != 8:
        return None
    raw_data = struct.unpack("<Q", data)[0]
    
    x_distance_raw = raw_data & 0x1FFF  # 13 bits
    y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
    vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
    vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits

    x_distance = x_distance_raw * 0.032 + (-60.8)
    y_distance = y_distance_raw * 0.064 + (-131.072)
    vx = vx_raw * 0.1 + (-102.4)
    vy = vy_raw * 0.1 + (-102.4)

    return {
        "x_distance": x_distance,
        "y_distance": y_distance,
        "vx": vx,
        "vy": vy,
    }


def parse_dynamic_object(data):
    """Parse CAN ID 0x510–0x52F (dynamic object info)"""
    if len(data) != 8:
        return None
    raw_data = struct.unpack("<Q", data)[0]
    
    x_distance_raw = raw_data & 0x1FFF  # 13 bits
    y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
    vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
    vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits

    x_distance = x_distance_raw * 0.032 + (-60.8)
    y_distance = y_distance_raw * 0.064 + (-131.072)
    vx = vx_raw * 0.1 + (-102.4)
    vy = vy_raw * 0.1 + (-102.4)

    return {
        "x_distance": x_distance,
        "y_distance": y_distance,
        "vx": vx,
        "vy": vy,
    }


def parse_tracked_object(data):
    """Parse CAN ID 0x710–0x72F (tracked object info)"""
    if len(data) != 8:
        return None
    raw_data = struct.unpack("<Q", data)[0]
    
    x_distance_raw = raw_data & 0x1FFF  # 13 bits
    y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
    vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
    vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits
    tracking_id = (raw_data >> 47) & 0x1F  # 5 bits

    x_distance = x_distance_raw * 0.032 + (-60.8)
    y_distance = y_distance_raw * 0.064 + (-131.072)
    vx = vx_raw * 0.1 + (-102.4)
    vy = vy_raw * 0.1 + (-102.4)

    return {
        "x_distance": x_distance,
        "y_distance": y_distance,
        "vx": vx,
        "vy": vy,
        "tracking_id": tracking_id
    }


def send_vehicle_speed(ch, speed_kmh, log_file):
    """Send ego vehicle speed to radar (CAN ID 0x3F5)"""
    speed_raw = int(speed_kmh / 0.01)
    speed_raw = max(0, min(speed_raw, 0x7FFF))
    speed_data = struct.pack("<H6B", speed_raw, 0, 0, 0, 0, 0, 0)
    frame = Frame(id_=0x3F5, data=speed_data, flags=0)
    ch.write(frame)
    
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_message = f"{timestamp} Tx 0x3F5 8 {' '.join(f'{b:02X}' for b in speed_data)} (Vehicle Speed: {speed_kmh} km/h)"
    log_file.write(log_message + "\n")
    log_file.flush()


def send_radar_alert_zone_setup(ch, log_file):
    """Send radar alert zone setup (CAN ID 0x3C3)"""
    x_raw = int(40.0 / 0.5)  # 80
    xi_raw = int(0.5 / 0.05)  # 10
    yw_raw = int(3.0 / 0.2)  # 15
    
    setup_data = struct.pack("<HBBBBBB", x_raw, xi_raw, yw_raw, 0, 0, 0, 0)
    frame = Frame(id_=0x3C3, data=setup_data, flags=0)
    ch.write(frame)
    
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_message = f"{timestamp} Tx 0x3C3 8 {' '.join(f'{b:02X}' for b in setup_data)} (Alert Zone Setup: X=40m, Xi=0.5m, Yw=±3m)"
    log_file.write(log_message + "\n")
    log_file.flush()


class RadarVisualizer:
    def __init__(self, object_manager, speed_handler):
        self.object_manager = object_manager
        self.speed_handler = speed_handler
        
        # Setup matplotlib
        plt.style.use('dark_background')
        self.fig, (self.ax_main, self.ax_stats) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Main radar plot
        self.ax_main.set_xlim(-10, 50)  # X: -10 to 50 meters
        self.ax_main.set_ylim(-10, 10)  # Y: -10 to 10 meters
        self.ax_main.set_xlabel('X Distance (m)', fontsize=12)
        self.ax_main.set_ylabel('Y Distance (m)', fontsize=12)
        self.ax_main.set_title('Starkenn Orion Radar - Object Detection', fontsize=14, fontweight='bold')
        self.ax_main.grid(True, alpha=0.3)
        
        # Add vehicle position
        vehicle = patches.Rectangle((-1, -0.5), 2, 1, linewidth=2, 
                                  edgecolor='white', facecolor='cyan', alpha=0.8)
        self.ax_main.add_patch(vehicle)
        self.ax_main.text(0, 0, 'EGO', ha='center', va='center', fontweight='bold')
        
        # Add detection zone
        detection_zone = patches.Rectangle((0, -7), 40, 14, linewidth=2, 
                                         edgecolor='yellow', facecolor='none', alpha=0.5)
        self.ax_main.add_patch(detection_zone)
        self.ax_main.text(20, -8, 'Detection Zone', ha='center', color='yellow')
        
        # Statistics plot
        self.ax_stats.set_xlim(0, 10)
        self.ax_stats.set_ylim(0, 10)
        self.ax_stats.set_title('Radar Statistics', fontsize=14, fontweight='bold')
        self.ax_stats.axis('off')
        
        # Animation
        self.ani = FuncAnimation(self.fig, self.update_plot, interval=100, blit=False)
        
    def update_plot(self, frame):
        # Clear previous objects
        for artist in self.ax_main.collections + self.ax_main.texts[2:]:  # Keep vehicle and zone labels
            if hasattr(artist, 'remove'):
                artist.remove()
        
        # Clear patches except vehicle and detection zone
        patches_to_keep = self.ax_main.patches[:2]  # Keep first 2 patches (vehicle and detection zone)
        for patch in self.ax_main.patches[2:]:
            patch.remove()
        
        static_objects, dynamic_objects, tracked_objects = self.object_manager.get_all_objects()
        current_speed = self.speed_handler.get_speed()
        
        # Plot static objects (red circles)
        for obj_id, obj in static_objects.items():
            x, y = obj['x_distance'], obj['y_distance']
            if -10 <= x <= 50 and -10 <= y <= 10:  # Within plot bounds
                circle = patches.Circle((x, y), 0.5, color='red', alpha=0.7)
                self.ax_main.add_patch(circle)
                self.ax_main.text(x, y+1, f'S{obj_id}', ha='center', color='red', fontsize=8)
                # Velocity arrow
                if abs(obj['vx']) > 0.1 or abs(obj['vy']) > 0.1:
                    self.ax_main.arrow(x, y, obj['vx'], obj['vy'], 
                                     head_width=0.3, head_length=0.2, 
                                     fc='red', ec='red', alpha=0.6)
        
        # Plot dynamic objects (green squares)
        for obj_id, obj in dynamic_objects.items():
            x, y = obj['x_distance'], obj['y_distance']
            if -10 <= x <= 50 and -10 <= y <= 10:
                square = patches.Rectangle((x-0.5, y-0.5), 1, 1, color='lime', alpha=0.7)
                self.ax_main.add_patch(square)
                self.ax_main.text(x, y+1, f'D{obj_id}', ha='center', color='lime', fontsize=8)
                # Velocity arrow
                if abs(obj['vx']) > 0.1 or abs(obj['vy']) > 0.1:
                    self.ax_main.arrow(x, y, obj['vx'], obj['vy'], 
                                     head_width=0.3, head_length=0.2, 
                                     fc='lime', ec='lime', alpha=0.6)
        
        # Plot tracked objects (blue diamonds)
        for obj_id, obj in tracked_objects.items():
            x, y = obj['x_distance'], obj['y_distance']
            if -10 <= x <= 50 and -10 <= y <= 10:
                diamond = patches.RegularPolygon((x, y), 4, 0.7, orientation=np.pi/4, 
                                               color='cyan', alpha=0.7)
                self.ax_main.add_patch(diamond)
                track_id = obj.get('tracking_id', '?')
                self.ax_main.text(x, y+1, f'T{track_id}', ha='center', color='cyan', fontsize=8)
                # Velocity arrow
                if abs(obj['vx']) > 0.1 or abs(obj['vy']) > 0.1:
                    self.ax_main.arrow(x, y, obj['vx'], obj['vy'], 
                                     head_width=0.3, head_length=0.2, 
                                     fc='cyan', ec='cyan', alpha=0.6)
        
        # Update statistics
        self.ax_stats.clear()
        self.ax_stats.set_xlim(0, 10)
        self.ax_stats.set_ylim(0, 10)
        self.ax_stats.axis('off')
        
        stats_text = f"""
RADAR STATUS
─────────────
Vehicle Speed: {current_speed:.1f} km/h

OBJECT COUNTS
─────────────
🔴 Static Objects: {len(static_objects)}
🟢 Dynamic Objects: {len(dynamic_objects)}
🔵 Tracked Objects: {len(tracked_objects)}
📊 Total Frames: {self.object_manager.stats['total_frames']}

LEGEND
─────────────
🔴 Static Objects (Red Circles)
🟢 Dynamic Objects (Green Squares)  
🔵 Tracked Objects (Blue Diamonds)
→ Velocity Vectors
🚗 Ego Vehicle (White)
📦 Detection Zone (Yellow)

TIME: {datetime.datetime.now().strftime('%H:%M:%S')}
        """
        
        self.ax_stats.text(0.05, 0.95, stats_text, transform=self.ax_stats.transAxes, 
                          fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        return []

    def show(self):
        plt.tight_layout()
        plt.show()


def can_reader_thread(ch, object_manager, speed_handler, log_file):
    """Thread function for reading CAN messages"""
    frame_count = 0
    last_speed_send = time.time()
    last_setup_send = time.time()
    
    while True:
        current_time = time.time()
        
        # Send vehicle speed every 1 second
        if current_time - last_speed_send >= 1:
            speed = speed_handler.get_speed()
            send_vehicle_speed(ch, speed, log_file)
            last_speed_send = current_time
            
        # Send setup every 10 seconds
        if current_time - last_setup_send >= 10:
            send_radar_alert_zone_setup(ch, log_file)
            last_setup_send = current_time
        
        try:
            frame = ch.read(timeout=100)
            frame_count += 1
            
            timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
            data_hex = " ".join(f"{b:02X}" for b in frame.data)
            parsed_info = ""
            
            # Static Objects (0x590-0x5AF)
            if 0x590 <= frame.id <= 0x5AF:
                parsed = parse_static_object(frame.data)
                if parsed:
                    object_id = frame.id - 0x590
                    object_manager.update_static_object(object_id, parsed)
                    parsed_info = f"STATIC_OBJ_{object_id}: X={parsed['x_distance']:.2f}m Y={parsed['y_distance']:.2f}m VX={parsed['vx']:.2f}m/s VY={parsed['vy']:.2f}m/s"
                    
            # Dynamic Objects (0x510-0x52F)
            elif 0x510 <= frame.id <= 0x52F:
                parsed = parse_dynamic_object(frame.data)
                if parsed:
                    object_id = frame.id - 0x510
                    object_manager.update_dynamic_object(object_id, parsed)
                    parsed_info = f"DYNAMIC_OBJ_{object_id}: X={parsed['x_distance']:.2f}m Y={parsed['y_distance']:.2f}m VX={parsed['vx']:.2f}m/s VY={parsed['vy']:.2f}m/s"
                    
            # Tracked Objects (0x710-0x72F)
            elif 0x710 <= frame.id <= 0x72F:
                parsed = parse_tracked_object(frame.data)
                if parsed:
                    object_id = frame.id - 0x710
                    object_manager.update_tracked_object(object_id, parsed)
                    parsed_info = f"TRACKED_OBJ_{object_id}: X={parsed['x_distance']:.2f}m Y={parsed['y_distance']:.2f}m VX={parsed['vx']:.2f}m/s VY={parsed['vy']:.2f}m/s ID={parsed['tracking_id']}"
                    
            # Control messages
            elif frame.id == 0x581:  # Static Object Control
                if len(frame.data) >= 1:
                    count = frame.data[0]
                    object_manager.update_stats(static_count=count)
                    parsed_info = f"STATIC_CONTROL: {count} static objects detected"
                    
            elif frame.id == 0x501:  # Dynamic Object Control
                if len(frame.data) >= 1:
                    count = frame.data[0]
                    object_manager.update_stats(dynamic_count=count)
                    parsed_info = f"DYNAMIC_CONTROL: {count} dynamic objects detected"
                    
            elif frame.id == 0x701:  # Tracked Object Control
                if len(frame.data) >= 1:
                    count = frame.data[0]
                    object_manager.update_stats(tracked_count=count)
                    parsed_info = f"TRACKED_CONTROL: {count} tracked objects detected"
                    
            elif frame.id == 0x6F1:  # Alarm Distance
                if len(frame.data) >= 6:
                    level_1_static = frame.data[0] * 0.5
                    level_2_static = frame.data[1] * 0.5
                    level_3_static = frame.data[2] * 0.5
                    level_1_dynamic = frame.data[3] * 0.5
                    level_2_dynamic = frame.data[4] * 0.5
                    level_3_dynamic = frame.data[5] * 0.5
                    parsed_info = f"ALARM_DISTANCE: Static L1={level_1_static:.1f}m L2={level_2_static:.1f}m L3={level_3_static:.1f}m Dynamic L1={level_1_dynamic:.1f}m L2={level_2_dynamic:.1f}m L3={level_3_dynamic:.1f}m"
            else:
                parsed_info = f"OTHER: Frame ID 0x{frame.id:03X}"
                
            # Log the frame
            log_entry = f"{timestamp}\tRx\t0x{frame.id:03X}\t{len(frame.data)}\t{data_hex:<24}\t{parsed_info}"
            log_file.write(log_entry + "\n")
            log_file.flush()
            
        except canlib.canNoMsg:
            continue
        except canlib.canError as ex:
            print(f"CAN Error: {ex}")
            continue
        except Exception as e:
            print(f"Unexpected error: {e}")
            continue


def create_log_file():
    """Create log file with timestamp"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = "radar_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = f"{log_dir}/radar_complete_visualization_log_{timestamp}.txt"
    return log_filename


def main():
    print("Starkenn Orion Radar - Complete Object Detection & Visualization")
    print("=" * 60)
    
    # Initialize components
    speed_handler = SpeedHandler()
    object_manager = RadarObjectManager()
    
    # Create log file
    log_filename = create_log_file()
    print(f"Logging to: {log_filename}")
    
    # Start GNSS thread
    gnss_thread = threading.Thread(target=gnss_thread_function, args=(speed_handler,), daemon=True)
    gnss_thread.start()
    print("GNSS thread started")
    
    # Setup CAN channel
    try:
        ch = setUpChannel(channel=1)
        print("CAN channel setup successful")
    except Exception as e:
        print(f"CAN setup error: {e}")
        return
    
    # Start visualization
    visualizer = RadarVisualizer(object_manager, speed_handler)
    
    # Create and start CAN reader thread
    try:
        with open(log_filename, "w") as log_file:
            # Write log headers
            log_file.write("***STARKENN ORION RADAR - COMPLETE OBJECT DETECTION LOG***\n")
            log_file.write(f"***START TIME: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}***\n")
            log_file.write("***DETECTION: ALL OBJECTS (Static, Dynamic, Tracked)***\n")
            log_file.write("***VISUALIZATION: Real-time matplotlib***\n")
            log_file.write("***[START LOGGING SESSION]***\n")
            log_file.write("Time\t\tDir\tID\tDLC\tData\t\t\tParsed_Info\n")
            log_file.write("-" * 100 + "\n")
            log_file.flush()
            
            # Initial setup messages
            send_vehicle_speed(ch, speed_handler.get_speed(), log_file)
            send_radar_alert_zone_setup(ch, log_file)
            
            # Start CAN reader thread
            can_thread = threading.Thread(target=can_reader_thread, 
                                        args=(ch, object_manager, speed_handler, log_file), 
                                        daemon=True)
            can_thread.start()
            print("CAN reader thread started")
            
            print("\n" + "=" * 60)
            print("🎯 RADAR VISUALIZATION STARTED")
            print("🔴 Red Circles = Static Objects")
            print("🟢 Green Squares = Dynamic Objects") 
            print("🔵 Blue Diamonds = Tracked Objects")
            print("→ Arrows = Velocity Vectors")
            print("🚗 White Rectangle = Ego Vehicle")
            print("📦 Yellow Box = Detection Zone")
            print("\nPress Ctrl+C to stop...")
            print("=" * 60)
            
            # Show visualization (blocking call)
            visualizer.show()
            
    except KeyboardInterrupt:
        print("\nStopping radar visualization...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        try:
            ch.busOff()
            ch.close()
            print("CAN channel closed")
        except:
            pass
        
        # Final log entry
        try:
            with open(log_filename, "a") as log_file:
                log_file.write("***[END LOGGING SESSION]***\n")
                log_file.write(f"***END TIME: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}***\n")
                log_file.write(f"***TOTAL FRAMES: {object_manager.stats['total_frames']}***\n")
        except:
            pass
            
        print(f"Session ended. Log saved to: {log_filename}")


if __name__ == "__main__":
    main()