import datetime
import struct
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from canlib import Frame, canlib
from canlib.canlib import ChannelData

class SimpleRadarVisualizer:
    def __init__(self, channel=0):
        self.channel = channel
        self.ch = None
        self.objects = {}  # Store all objects with their IDs
        
    def setup_channel(self):
        """Setup CAN channel"""
        self.ch = canlib.openChannel(self.channel, 0)
        print(f"Channel: {ChannelData(self.channel).channel_name}")
        self.ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
        self.ch.setBusParams(canlib.canBITRATE_500K)
        self.ch.busOn()
        print("CAN initialized")
        
    def parse_object(self, data):
        """Parse object data from CAN message"""
        try:
            data_int = int.from_bytes(data[:8], byteorder='little')
            
            # Extract values
            x_raw = (data_int >> 0) & 0x1FFF
            x = (x_raw * 0.032) - 60.8
            
            y_raw = (data_int >> 13) & 0xFFF
            y = (y_raw * 0.064) - 131.072
            
            # Validate
            if 0 <= x <= 40 and -7 <= y <= 7:
                return {'x': x, 'y': y}
            return None
        except:
            return None
    
    def read_messages(self):
        """Read CAN messages"""
        self.objects.clear()
        
        try:
            while True:
                try:
                    msg = self.ch.read(timeout=10)
                    
                    # Tracked objects with IDs
                    if 0x710 <= msg.id <= 0x72F:
                        obj = self.parse_object(msg.data)
                        if obj:
                            # Extract tracking ID
                            data_int = int.from_bytes(msg.data[:8], byteorder='little')
                            tracking_id = ((data_int >> 47) & 0x1F) + 1
                            obj['id'] = f"T{tracking_id}"
                            obj['type'] = 'tracked'
                            self.objects[msg.id] = obj
                    
                    # Dynamic objects
                    elif 0x510 <= msg.id <= 0x52F:
                        obj = self.parse_object(msg.data)
                        if obj:
                            obj['id'] = f"D{msg.id-0x510+1}"
                            obj['type'] = 'dynamic'
                            self.objects[msg.id] = obj
                    
                    # Static objects
                    elif 0x590 <= msg.id <= 0x5AF:
                        obj = self.parse_object(msg.data)
                        if obj:
                            obj['id'] = f"S{msg.id-0x590+1}"
                            obj['type'] = 'static'
                            self.objects[msg.id] = obj
                            
                except canlib.CanNoMsg:
                    break
        except:
            pass
    
    def update(self, frame):
        """Update visualization"""
        self.read_messages()
        
        plt.clf()
        ax = plt.gca()
        
        # Setup axes
        ax.set_xlim(-10, 10)
        ax.set_ylim(0, 40)
        ax.set_xlabel('Y - Lateral (m)', fontsize=12)
        ax.set_ylabel('X - Distance from Radar (m)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=0, color='k', linewidth=2, label='Radar')
        
        # Draw objects
        for obj_id, obj in self.objects.items():
            x = obj['x']
            y = obj['y']
            obj_type = obj['type']
            label = obj['id']
            
            # Size inversely proportional to distance (closer = bigger)
            # Size from 50 (far) to 500 (close)
            size = max(50, min(500, 5000 / max(x, 1)))
            
            # Color based on type
            if obj_type == 'tracked':
                color = 'green'
                marker = 'o'
            elif obj_type == 'dynamic':
                color = 'red'
                marker = 'o'
            else:  # static
                color = 'blue'
                marker = 's'
            
            # Plot object
            ax.scatter(y, x, s=size, c=color, marker=marker, alpha=0.6, edgecolors='black', linewidth=2)
            
            # Add label
            ax.text(y, x, label, fontsize=10, ha='center', va='center', fontweight='bold')
        
        plt.title(f'Radar Objects Detected: {len(self.objects)}', fontsize=14, fontweight='bold')
        plt.legend(['Radar Position', 'Green=Tracked', 'Red=Dynamic', 'Blue=Static'], 
                   loc='upper right', fontsize=9)
    
    def run(self):
        """Start visualization"""
        try:
            self.setup_channel()
            
            # Send initial config
            data = bytearray(8)
            self.ch.write(Frame(id_=0x3F5, data=data, dlc=8))  # Speed = 0
            time.sleep(0.05)
            
            data = bytearray(8)
            data[0] = 80  # X = 40m
            data[2] = 10  # Xi = 0.5m
            data[3] = 15  # Yw = 3m
            self.ch.write(Frame(id_=0x3C3, data=data, dlc=8))
            
            print("\nVisualization started. Press Ctrl+C to stop\n")
            
            fig = plt.figure(figsize=(8, 10))
            ani = FuncAnimation(fig, self.update, interval=100, cache_frame_data=False)
            plt.tight_layout()
            plt.show()
            
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            if self.ch:
                self.ch.busOff()
                self.ch.close()
            print("Closed")

if __name__ == "__main__":
    print("="*50)
    print("Simple Radar Visualizer")
    print("="*50)
    visualizer = SimpleRadarVisualizer(channel=1)
    visualizer.run()
