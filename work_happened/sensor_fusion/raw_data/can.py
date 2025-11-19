import datetime
import os
import struct
import time

from canlib import Frame, canlib
from canlib.canlib import ChannelData


def setUpChannel(
    channel=0,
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


def parse_tracked_object(data):
    """Parse CAN ID 0x710–0x71F (tracked object info, Starkenn spec)."""
    if len(data) != 8:
        return None
    # Radar bytes are often in little endian!
    raw_data = struct.unpack("<Q", data)[0]
    # Bit extraction per Starkenn spec:
    x_distance_raw = raw_data & 0x1FFF  # 13 bits
    y_distance_raw = (raw_data >> 13) & 0xFFF  # 12 bits
    vx_raw = (raw_data >> 25) & 0x7FF  # 11 bits
    vy_raw = (raw_data >> 36) & 0x7FF  # 11 bits
    tracking_id = (raw_data >> 47) & 0x1F  # 5 bits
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
        "tracking_id": tracking_id,
    }


def send_vehicle_speed(ch, speed_kmh, log_file):
    """Send ego vehicle speed to radar (CAN ID 0x3F5)"""
    # For Starkenn: 15 bits, factor 0.01, offset 0 (0–327.67 km/h)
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


def tearDownChannel(ch):
    ch.busOff()
    ch.close()


def create_log_file():
    """Create log file with timestamp"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = "radar_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = f"{log_dir}/radar_log_{timestamp}.txt"
    return log_filename


if __name__ == "__main__":
    # Main radar reading loop
    print("canlib version:", canlib.dllversion())
    log_filename = create_log_file()
    print(f"Logging to: {log_filename}")

    ch0 = setUpChannel(channel=0)
    print("Starting radar data acquisition...")
    print("Make sure radar is powered (12V) and CAN connections are proper")
    print("Press Ctrl+C to stop")
    frame_count = 0

    try:
        with open(log_filename, "w") as log_file:
            log_file.write("***RADAR DATA LOG***\n")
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
            send_vehicle_speed(ch0, 0.0, log_file)
            start_time = time.time()
            while True:
                try:
                    frame = ch0.read(timeout=100)  # 100ms timeout
                    frame_count += 1
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    data_hex = " ".join(f"{b:02X}" for b in frame.data)
                    # Only parse/display tracked object info (0x710–0x71F):
                    if 0x710 <= frame.id <= 0x71F:
                        parsed = parse_tracked_object(frame.data)
                        if parsed:
                            print(
                                f"Tracked Object {parsed['tracking_id']}: "
                                f"X={parsed['x_distance']:.2f}m, "
                                f"Y={parsed['y_distance']:.2f}m, "
                                f"VX={parsed['vx']:.2f}m/s, "
                                f"VY={parsed['vy']:.2f}m/s, "
                                f"ID={parsed['tracking_id']}"
                            )
                        parsed_info = (
                            f"Tracked_Obj_{parsed['tracking_id']}: "
                            f"X={parsed['x_distance']:.2f}m Y={parsed['y_distance']:.2f}m VX={parsed['vx']:.2f}m/s VY={parsed['vy']:.2f}m/s"
                        )
                    else:
                        parsed_info = ""
                    log_entry = f"{timestamp}\tRx\t0x{frame.id:03X}\t{len(frame.data)}\t{data_hex:<24}\t{parsed_info}"
                    log_file.write(log_entry + "\n")
                    if frame_count % 10 == 0:
                        log_file.flush()
                    # Periodically send vehicle speed and log stats
                    if frame_count % 100 == 0:
                        elapsed_time = time.time() - start_time
                        fps = frame_count / elapsed_time
                        send_vehicle_speed(ch0, 0.0, log_file)
                        stats_log = f"{timestamp}\tSTATS\t---\t---\tFrames: {frame_count}, FPS: {fps:.1f}, Elapsed: {elapsed_time:.1f}s"
                        log_file.write(stats_log + "\n")
                        print(f"Stats: {frame_count} frames, {fps:.1f} FPS")
                except canlib.canNoMsg:
                    continue
                except canlib.canError as ex:
                    error_log = f"{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}\tERROR\t---\t---\tCAN Error: {ex}"
                    log_file.write(error_log + "\n")
                    print(f"CAN Error: {ex}")
                    break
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
