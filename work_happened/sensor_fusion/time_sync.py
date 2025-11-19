# run_fusion_logger.py

import datetime
import subprocess
from pathlib import Path

# Create logs/ directory if it doesn't exist
Path("logs").mkdir(parents=True, exist_ok=True)

# Generate timestamp
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Output file paths
radar_log_path = f"logs/radar_log_{timestamp}.txt"
camera_log_path = f"logs/camera_log_{timestamp}.txt"

# Commands to run both scripts
radar_cmd = f"python3 radar.py > {radar_log_path}"
camera_cmd = f"python3 camera.py > {camera_log_path}"

print(f"[INFO] Starting radar logging → {radar_log_path}")
print(f"[INFO] Starting camera logging → {camera_log_path}")
print("[INFO] Running both processes in parallel. Press Ctrl+C to stop.\n")

try:
    radar_proc = subprocess.Popen(radar_cmd, shell=True)
    camera_proc = subprocess.Popen(camera_cmd, shell=True)

    # Wait until both finish (or user presses Ctrl+C)
    radar_proc.wait()
    camera_proc.wait()

except KeyboardInterrupt:
    print("\n[INFO] Interrupted. Terminating processes...")

    radar_proc.terminate()
    camera_proc.terminate()

    print("[INFO] Logging stopped. Logs saved.")
    print(f" - Radar log:  {radar_log_path}")
    print(f" - Camera log: {camera_log_path}")
