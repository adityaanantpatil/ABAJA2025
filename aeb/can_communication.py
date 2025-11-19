import queue
import threading
import time

from canlib import Frame, canlib

# ────────────────────────────────────────────────────────────────
# 1) Channel setup (unchanged)
# ────────────────────────────────────────────────────────────────


def open_channel(channel):
    ch = canlib.openChannel(channel, canlib.canOPEN_ACCEPT_VIRTUAL)
    ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
    ch.setBusParams(canlib.canBITRATE_500K)
    ch.busOn()
    return ch


# Open the TX channel once at import time so everyone shares it
ch_send = open_channel(channel=0)

# ────────────────────────────────────────────────────────────────
# 2) Application-level helpers (unchanged public interface)
# ────────────────────────────────────────────────────────────────


def send_command(command):
    """Return the command unchanged (kept for API compatibility)."""
    return command


def send_lka():
    command_1 = [0x20, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
    command_2 = [0x00, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
    command_3 = [0x20, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
    command_4 = [0x00, 0x00, 0x10, 0x00, 0x33, 0x00, 0x00, 0x00]
    return command_1, command_2, command_3, command_4


# ────────────────────────────────────────────────────────────────
# 3) Blocking-until-needed sender logic
# ────────────────────────────────────────────────────────────────

# • Public API:   enqueue_cmd(cmd_bytes: list[int])  → queue a frame to send once
#                 stop_sender()                     → graceful shutdown
#
# • Internal:     _cmd_q    – Queue that the worker blocks on
#                 _worker() – Background thread doing the actual CAN writes


_cmd_q: "queue.Queue[list[int]]" = queue.Queue()


def _worker() -> None:
    """Worker thread: sleeps until a command is queued, then transmits once."""
    while True:
        cmd = _cmd_q.get()  # blocks until something is in the queue
        if cmd is None:  # sentinel → caller requested shutdown
            break
        frame = Frame(id_=4, data=bytearray(cmd))
        ch_send.write(frame)
        _cmd_q.task_done()


# Launch the worker thread when module is imported
_thread = threading.Thread(target=_worker, daemon=True)
_thread.start()


def enqueue_cmd(cmd_bytes: list[int]) -> None:
    """Queue exactly one CAN frame for transmission (non-blocking call)."""
    if not isinstance(cmd_bytes, (list, tuple)) or len(cmd_bytes) != 8:
        raise ValueError("cmd_bytes must be a list/tuple of eight integers (0-255)")
    _cmd_q.put(cmd_bytes)


def stop_sender() -> None:
    """Send sentinel to worker and close the CAN channel."""
    _cmd_q.put(None)
    _thread.join()
    ch_send.busOff()
    ch_send.close()


# ────────────────────────────────────────────────────────────────
# 4) GNSS Speed Sender for channel 1
# ────────────────────────────────────────────────────────────────

# Dictionary to store channel instances
_channel_instances = {}
_channel_locks = {}


def send_gnss_speed(speed_kmh, channel_id=1):
    """
    Send vehicle speed from GNSS via specified CAN channel.

    Args:
        speed_kmh (float): Vehicle speed in km/h
        channel_id (int): CAN channel ID (default: 1 for radar channel)
    """
    global _channel_instances, _channel_locks

    # Initialize channel lock if not exists
    if channel_id not in _channel_locks:
        _channel_locks[channel_id] = threading.Lock()

    with _channel_locks[channel_id]:
        # Create channel if not exists
        if channel_id not in _channel_instances:
            try:
                _channel_instances[channel_id] = open_channel(channel=channel_id)
            except Exception as e:
                print(f"Failed to open channel {channel_id}: {e}")
                return False

        try:
            # Convert speed to radar format (factor 0.01)
            # Convert to centimeters/hour equivalent
            speed_raw = int(speed_kmh * 100)
            speed_raw = max(0, min(speed_raw, 32766))  # Clamp to 15-bit range

            # Pack into 8 bytes (speed uses first 15 bits)
            speed_data = [
                speed_raw & 0xFF,  # LSB
                # MSB (only 7 bits needed for 15-bit value)
                (speed_raw >> 8) & 0x7F,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,  # Remaining bytes
            ]

            # Send to radar on CAN ID 0x3F5
            frame = Frame(id_=0x3F5, data=bytearray(speed_data))
            _channel_instances[channel_id].write(frame)
            return True

        except Exception as e:
            print(f"Failed to send GNSS speed: {e}")
            return False


# ────────────────────────────────────────────────────────────────
# 5) Optional manual test
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Sender ready. Press <Enter> to cycle through the four LKA patterns …")
    commands = send_lka()
    idx = 0
    try:
        while True:
            enqueue_cmd(commands[idx])
            idx = (idx + 1) % len(commands)
            time.sleep(5)
    except KeyboardInterrupt:
        print("\nStopping …")
        stop_sender()
