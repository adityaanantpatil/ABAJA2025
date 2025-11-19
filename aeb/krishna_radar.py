import datetime
import os
import struct
import threading
import time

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


def gnss_thread_function(speed_handler):
    port = "/dev/ttyTHS1"  # Adjust if your port is different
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
                        print(f"GNSS: Vehicle speed updated to {speed_kmh:.1f} km/h")
    except Exception as e:
        print(f"GNSS thread error: {e}")


def setUpChannel(
    channel=1,
    openFlags=canlib.canOPEN_ACCEPT_VIRTUAL,
    bitrate=canlib.canBITRATE_500K,  # Radar uses 500 kbps
    bitrateFlags=canlib.canDRIVER_NORMAL,
):
    ch = canlib.openChannel(channel, openFlags)
    print(
        "Using channel: %s, EAN: %s"
        % (ChannelData(channel).channel_name, ChannelData(channel).card_upc_no)
    )
    ch.setBusOutputControl(bitrateFlags)
    ch.setBusParams(bitrate)
    ch.busOn()
    return ch


def parse_static_object(data):
    """Parse CAN ID 0x590—0x5AF (static object info, Starkenn spec)."""
    if len(data) != 8:
        return None
    # Radar bytes are often in little endian!
    raw_data = struct.unpack("<Q", data)[0]
    # Bit extraction per Starkenn spec:
    x_distance_raw = raw_data & 0x1FFF  # 13 bits
    y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
    vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
    vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits

    # Apply conversion factors and offsets as per spec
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


def send_vehicle_speed(ch, speed_kmh, log_file):
    """Send ego vehicle speed to radar (CAN ID 0x3F5) - MORE FREQUENTLY"""
    # For Starkenn: 15 bits, factor 0.01, offset 0 (0-327.67 km/h)
    speed_raw = int(speed_kmh / 0.01)
    speed_raw = max(0, min(speed_raw, 0x7FFF))
    # Place speed_raw in 2 bytes (little endian). Remaining 6 bytes zero.
    speed_data = struct.pack("<H6B", speed_raw, 0, 0, 0, 0, 0, 0)
    frame = Frame(id_=0x3F5, data=speed_data, flags=0)
    ch.write(frame)
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_message = f"{timestamp} Tx 0x3F5 8 {' '.join(f'{b:02X}' for b in speed_data)} (Vehicle Speed: {speed_kmh} km/h)"
    log_file.write(log_message + "\n")
    log_file.flush()


def send_radar_alert_zone_setup(ch, log_file):
    """
    Send Radar Alert Zone Setup (CAN ID 0x3C3)
    This is CRITICAL for static object detection!
    """
    # Parameters as per Starkenn spec:
    # X: Forward Length of Alert Zone (0-163.33m, factor 0.5, default 40m)
    # Xi: Alert ignore Zone (0-12.75m, factor 0.05, default 0.5m) 
    # Yw: Width of alert Zone (0-3m, factor 0.2, default ±3m)
    
    forward_range = 80.0  # 80m forward detection - INCREASED for highway use
    ignore_zone = 1.0     # 1m ignore zone - slightly increased
    alert_width = 3.0     # ±3m width - full width
    
    # Convert to raw values
    x_raw = int(forward_range / 0.5)        # 16 bits
    xi_raw = int(ignore_zone / 0.05)        # 8 bits  
    yw_raw = int(alert_width / 0.2)         # 4 bits
    
    # Clamp values to valid ranges
    x_raw = max(0, min(x_raw, 0xFFFF))      # 16-bit max
    xi_raw = max(0, min(xi_raw, 0xFF))      # 8-bit max
    yw_raw = max(0, min(yw_raw, 0xF))       # 4-bit max
    
    # Pack the data (little endian)
    # X (16 bits) + Xi (8 bits) + Yw (4 bits) + padding
    alert_data = struct.pack("<HBB4B", x_raw, xi_raw, (yw_raw << 4), 0, 0, 0, 0, 0)
    
    frame = Frame(id_=0x3C3, data=alert_data, flags=0)
    ch.write(frame)
    
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_message = f"{timestamp} Tx 0x3C3 8 {' '.join(f'{b:02X}' for b in alert_data)} (Alert Zone: {forward_range}m forward, {ignore_zone}m ignore, ±{alert_width}m width)"
    log_file.write(log_message + "\n")
    log_file.flush()
    print(f"Radar Alert Zone configured: {forward_range}m forward, {ignore_zone}m ignore, ±{alert_width}m width")


def tearDownChannel(ch):
    ch.busOff()
    ch.close()


def create_log_file():
    """Create log file with timestamp"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = "radar_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = f"{log_dir}/radar_static_log_{timestamp}.txt"
    return log_filename


if __name__ == "__main__":
    # Main radar reading loop
    print("canlib version:", canlib.dllversion())
    log_filename = create_log_file()
    print(f"Logging to: {log_filename}")

    # Create speed handler and start GNSS thread
    speed_handler = SpeedHandler()
    gnss_thread = threading.Thread(
        target=gnss_thread_function, args=(speed_handler,), daemon=True
    )
    gnss_thread.start()

    channel = 1

    ch0 = setUpChannel(channel=1)
    print(f"Successfully connected to CAN channel {channel}")

    print("Starting radar static object data acquisition...")
    print("Make sure radar is powered (12V) and CAN connections are proper")
    print("Press Ctrl+C to stop")
    frame_count = 0
    last_time_printed = 0

    try:
        with open(log_filename, "w") as log_file:
            # Log headers...
            log_file.write("***RADAR STATIC OBJECT DATA LOG***\n")
            log_file.write(
                f"***START DATE AND TIME {datetime.datetime.now().strftime('%m/%d/%Y %H:%M:%S.%f')[:-3]}***\n"
            )
            log_file.write("***HEX***\n")
            log_file.write("***500 KBPS***\n")
            log_file.write("***Kvaser USBcan Light 2xHS***\n")
            log_file.write("***[START LOGGING SESSION]***\n")
            log_file.write("Time\tDir\tID\tDLC\tData\t\t\tParsed_Info\n")
            log_file.write("-" * 80 + "\n")
            log_file.flush()

            # CRITICAL: Send radar configuration FIRST
            print("Configuring radar alert zones...")
            send_radar_alert_zone_setup(ch0, log_file)
            time.sleep(0.1)  # Small delay for radar to process

            # Get initial speed from GNSS and send immediately
            current_speed = speed_handler.get_speed()
            send_vehicle_speed(ch0, current_speed, log_file)
            start_time = time.time()

            # Send speed and config more frequently for better detection
            last_speed_send_time = time.time()
            last_config_send_time = time.time()

            while True:
                current_time = time.time()

                # Send vehicle speed every 100ms (10Hz) - MUCH MORE FREQUENT
                if current_time - last_speed_send_time >= 0.1:
                    current_speed = speed_handler.get_speed()
                    send_vehicle_speed(ch0, current_speed, log_file)
                    last_speed_send_time = current_time

                # Resend radar configuration every 5 seconds to ensure it's active
                if current_time - last_config_send_time >= 5.0:
                    send_radar_alert_zone_setup(ch0, log_file)
                    last_config_send_time = current_time

                # Log status (reduced to every 5 seconds to avoid spam)
                if current_time - last_time_printed >= 5:
                    last_time_printed = current_time
                    elapsed_time = current_time - start_time
                    fps = frame_count / elapsed_time if elapsed_time > 0 else 0

                    current_speed = speed_handler.get_speed()

                    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    status_log = f"{timestamp}\tINFO\t---\t---\t[STATIC FOCUS] Total frames: {frame_count}, FPS: {fps:.1f}, Speed: {current_speed:.1f} km/h, Elapsed: {elapsed_time:.1f}s"
                    log_file.write(status_log + "\n")
                    print(f"[STATIC FOCUS] Frames: {frame_count}, FPS: {fps:.1f}, Speed: {current_speed:.1f} km/h")
                    log_file.flush()

                try:
                    frame = ch0.read(timeout=50)  # Reduced timeout to 50ms for better responsiveness
                    frame_count += 1

                    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    data_hex = " ".join(f"{b:02X}" for b in frame.data)

                    # Parse frame data - Handle static objects (0x590-0x5AF)
                    if 0x590 <= frame.id <= 0x5AF:
                        parsed = parse_static_object(frame.data)
                        if parsed:
                            object_index = frame.id - 0x590
                            
                            # Enhanced logging for static objects
                            distance = (parsed['x_distance']**2 + parsed['y_distance']**2)**0.5
                            
                            print(f"STATIC OBJECT {object_index}: "
                                  f"X={parsed['x_distance']:.2f}m, Y={parsed['y_distance']:.2f}m, "
                                  f"Distance={distance:.2f}m, VX={parsed['vx']:.2f}m/s, VY={parsed['vy']:.2f}m/s")
                            
                            parsed_info = (f"Static_Obj_{object_index}: "
                                         f"X={parsed['x_distance']:.2f}m Y={parsed['y_distance']:.2f}m "
                                         f"Dist={distance:.2f}m VX={parsed['vx']:.2f}m/s VY={parsed['vy']:.2f}m/s")

                    elif frame.id == 0x581:  # Static Object Control message
                        if len(frame.data) >= 1:
                            num_static_objects = frame.data[0]
                            parsed_info = f"Static_Object_Control: {num_static_objects} objects detected"
                            print(f"*** STATIC OBJECTS DETECTED: {num_static_objects} ***")
                        else:
                            parsed_info = "Static_Object_Control: Invalid data"

                    # SKIP dynamic objects - only focus on static objects
                    elif 0x510 <= frame.id <= 0x52F:
                        # Skip dynamic objects for now - only log to file
                        object_index = frame.id - 0x510
                        parsed_info = f"Dynamic_Obj_{object_index}: [SKIPPED - focusing on static only]"
                        # Don't print to console

                    elif frame.id == 0x501:  # Dynamic Object Control
                        if len(frame.data) >= 1:
                            num_dynamic_objects = frame.data[0]
                            parsed_info = f"Dynamic_Object_Control: {num_dynamic_objects} objects [SKIPPED]"
                            # Don't print to console
                        else:
                            parsed_info = "Dynamic_Object_Control: Invalid data [SKIPPED]"

                    # Handle alarm/threshold messages
                    elif frame.id == 0x6F1:
                        # Parse alarm distance message
                        if len(frame.data) >= 6:
                            level1_static = frame.data[0] * 0.5
                            level2_static = frame.data[1] * 0.5
                            level3_static = frame.data[2] * 0.5
                            level1_dynamic = frame.data[3] * 0.5
                            level2_dynamic = frame.data[4] * 0.5
                            level3_dynamic = frame.data[5] * 0.5
                            
                            parsed_info = (f"COLLISION_THRESHOLDS: Static[{level1_static:.1f}, {level2_static:.1f}, {level3_static:.1f}]m "
                                         f"Dynamic[{level1_dynamic:.1f}, {level2_dynamic:.1f}, {level3_dynamic:.1f}]m")
                            print(f"*** COLLISION THRESHOLDS - Static: {level1_static:.1f}m, Dynamic: {level1_dynamic:.1f}m ***")
                        else:
                            parsed_info = "COLLISION_THRESHOLDS: Invalid data"

                    else:
                        parsed_info = f"Other_Frame_ID: 0x{frame.id:03X}"

                    log_entry = f"{timestamp}\tRx\t0x{frame.id:03X}\t{len(frame.data)}\t{data_hex:<24}\t{parsed_info}"
                    log_file.write(log_entry + "\n")
                    log_file.flush()

                except canlib.canNoMsg:
                    # No message received, continue loop
                    continue
                except canlib.canError as ex:
                    error_log = f"{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}\tERROR\t---\t---\tCAN Error: {ex}"
                    log_file.write(error_log + "\n")
                    print(f"CAN Error: {ex}")
                    log_file.flush()
                    continue

    except KeyboardInterrupt:
        print("\nStopping radar acquisition...")
    finally:
        try:
            with open(log_filename, "a") as log_file:
                log_file.write("***[END LOGGING SESSION]***\n")
                log_file.write(
                    f"***END DATE AND TIME {datetime.datetime.now().strftime('%m/%d/%Y %H:%M:%S.%f')[:-3]}***\n"
                )
                log_file.write(f"***TOTAL FRAMES: {frame_count}***\n")
        except Exception:
            pass
        tearDownChannel(ch0)
        print(f"Radar session ended. Log saved to: {log_filename}")