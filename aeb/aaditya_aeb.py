import threading
import time
import datetime
import serial
import cv2

from radar import setUpChannel, tearDownChannel, parse_tracked_object, send_vehicle_speed
from can_communication import enqueue_cmd, stop_sender, send_gnss_speed

# ───────────────
# Config Constants
# ───────────────
RADAR_CAN_CH = 1
CAMERA_INDEX = 0
SERIAL_PORT = "/dev/ttyTHS1"
SERIAL_BAUD = 115200
BRAKE_CMD = [0x20, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00]
THROTTLE_CAN_ID = 0x05
DIST_THRESHOLD = 10.0  # meters
GNSS_SPEED_INTERVAL = 1.0
BRAKE_COOLDOWN = 1.5

# Throttle settings
throttle_level = 0
throttle_step = 10
throttle_max = 60
throttle_last_sent = 0.0

# ───────────────
# GNSS Thread
# ───────────────
class GNSSReader(threading.Thread):
    def __init__(self, radar_channel_id=1):
        super().__init__(daemon=True)
        self.radar_ch = radar_channel_id
        self.last_speed = 0.0
        self.running = True

    def parse_rmc(self, sentence: str):
        parts = sentence.split(",")
        if len(parts) < 8:
            return None
        try:
            knots = float(parts[7]) if parts[7] else 0.0
            return knots * 1.852
        except:
            return 0.0

    def run(self):
        with serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1) as ser:
            while self.running:
                try:
                    line = ser.readline().decode(errors="ignore").strip()
                    if line.startswith("$GNRMC"):
                        speed_kmh = self.parse_rmc(line)
                        if speed_kmh is not None:
                            self.last_speed = speed_kmh
                            send_gnss_speed(speed_kmh, channel_id=self.radar_ch)
                except Exception as e:
                    print("GNSS error:", e)
                time.sleep(GNSS_SPEED_INTERVAL)

    def stop(self):
        self.running = False

# ───────────────
# Throttle Send Helper
# ───────────────
def send_throttle(percent):
    percent = max(0, min(percent, 100))
    cmd = [percent, 0, 0, 0, 0x44, 0, 0, 0]
    enqueue_cmd(cmd)
    print(f"🟢 THROTTLE {percent}%")

# ───────────────
# AEB Main
# ───────────────
def main():
    global throttle_level

    print("🚦 AEB + GNSS + Camera + Throttle START 🚦")
    radar_ch = setUpChannel(channel=RADAR_CAN_CH)
    gnss_thread = GNSSReader(radar_channel_id=RADAR_CAN_CH)
    gnss_thread.start()

    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        print("⚠️ Camera not available at index 0")
        return

    last_brake_time = 0
    last_sent_brake = False
    brake_active = False

    try:
        while True:
            # Read radar frame
            frame = radar_ch.read(timeout=100)
            if 0x710 <= frame.id <= 0x71F:
                obj = parse_tracked_object(frame.data)
                if obj:
                    x = obj["x_distance"]
                    tid = obj["tracking_id"]
                    speed = gnss_thread.last_speed
                    print(f"[Radar] ID {tid}: X={x:.2f}m | Speed={speed:.1f} km/h")

                    if x <= DIST_THRESHOLD:
                        if not last_sent_brake or (time.time() - last_brake_time > BRAKE_COOLDOWN):
                            enqueue_cmd(BRAKE_CMD)
                            send_throttle(0)  # Cut throttle
                            print(f"🚨 BRAKE TRIGGERED at {x:.2f} m (Object ID {tid})")
                            last_sent_brake = True
                            last_brake_time = time.time()
                            brake_active = True
                    else:
                        last_sent_brake = False
                        brake_active = False
                        if throttle_level < throttle_max:
                            throttle_level += throttle_step
                            send_throttle(throttle_level)
                        else:
                            send_throttle(throttle_level)

            # Camera view
            ret, frame = cam.read()
            if not ret:
                continue

            if brake_active:
                h, w, _ = frame.shape
                cv2.rectangle(frame, (10, 10), (w - 10, h - 10), (0, 0, 255), 10)
                cv2.putText(frame, "BRAKE!", (int(w / 2 - 100), 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)

            # Speed text
            cv2.putText(frame, f"Speed: {gnss_thread.last_speed:.1f} km/h",
                        (10, frame.shape[0] - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("AEB Camera View", frame)
            if cv2.waitKey(1) == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n🛑 Exiting cleanly...")

    gnss_thread.stop()
    gnss_thread.join()
    tearDownChannel(radar_ch)
    stop_sender()
    cam.release()
    cv2.destroyAllWindows()
    print("✅ System shut down.")

if __name__ == "__main__":
    main()