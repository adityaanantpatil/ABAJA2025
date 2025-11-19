#!/usr/bin/env python3
"""
Flask dashboard for USB-CAN vehicle control.
Provides:
 - camera MJPEG stream
 - sliders + keyboard control (W/A/S/D, B, R, Space, arrows)
 - send CAN commands via enqueue_cmd(...) from can_communication.py
 - start/stop models: AEB, LKA, ACC, TLSD (threads/placeholders)
 - radar reader using radar.py
 - history (last 20 commands) and terminal logs
"""

from flask import Flask, render_template, Response, request, jsonify
import threading
import webbrowser
import time
from collections import deque
import cv2
import json
import traceback
import serial
import re

# Import user modules (uploaded)
from can_communication import enqueue_cmd  # send_lka returns example LKA sequences. :contentReference[oaicite:1]{index=1}

# aeb and radar are optional heavy deps. Guard imports.
try:
    from aeb import EnhancedSensorFusionAEB  # :contentReference[oaicite:2]{index=2}
except Exception as e:
    EnhancedSensorFusionAEB = None

try:
    import radar as radar_module  # uses setUpChannel, parse_tracked_object, tearDownChannel. :contentReference[oaicite:3]{index=3}
except Exception as e:
    radar_module = None

app = Flask(__name__, template_folder="templates")

# Config / adjustable
CAM_INDEX = 0         # change if your camera is at different index
RADAR_CHANNEL = 0     # radar CAN channel for radar_module.setUpChannel(...)

# Shared state
state_lock = threading.Lock()
state = {
    "throttle": 0,            # 0..100
    "brake": 0,               # 0..100
    "steering": 50,           # 0..100 where 50 is centre
    "history": deque(maxlen=20),  # stores dicts of last 20 commands
    "logs": deque(maxlen=500),    # terminal logs
    "models": {},             # running model threads and control flags
    "aeb_system": None,
    "radar": None,
    "gnss": None,
    "brake_pressure_reader": None
}

def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    entry = f"[{ts}] {msg}"
    with state_lock:
        state["logs"].append(entry)
    print(entry, flush=True)

# -------------------------
# Utilities: command builder
# -------------------------
def clamp_int(v, a=0, b=100):
    try:
        vi = int(round(float(v)))
    except Exception:
        vi = a
    return max(a, min(b, vi))

def build_can_command(throttle:int, brake:int, steering:int):
    """
    Build 8-byte command:
    [throttle, 0x00, brake, 0x00, steering, 0x00, 0x00, 0x00]
    throttle/brake/steering are 0..100 ints. Steering 50 == center.
    """
    t = clamp_int(throttle)
    b = clamp_int(brake)
    s = clamp_int(steering)
    cmd = [t, 0x00, b, 0x00, s, 0x00, 0x00, 0x00]
    return cmd

def steering_percentage_to_angle(percentage):
    """Convert steering percentage (0-100, where 50=center) to angle (-70 to +70 degrees)"""
    # 50 (0x32) = 0 degrees center
    # 0 = -70 degrees (full left)
    # 100 = +70 degrees (full right)
    return ((percentage - 50) / 50.0) * 70.0

def send_command_and_record(throttle=None, brake=None, steering=None):
    """
    Update state, enqueue CAN frame using enqueue_cmd, record history and logs.
    """
    with state_lock:
        if throttle is None:
            throttle = state["throttle"]
        if brake is None:
            brake = state["brake"]
        if steering is None:
            steering = state["steering"]

        throttle = clamp_int(throttle)
        brake = clamp_int(brake)
        steering = clamp_int(steering)

        state["throttle"] = throttle
        state["brake"] = brake
        state["steering"] = steering

    cmd = build_can_command(throttle, brake, steering)
    hexstr = " ".join(f"{b:02X}" for b in cmd)
    try:
        enqueue_cmd(cmd)  # actual CAN send (non-blocking). :contentReference[oaicite:4]{index=4}
        log(f"Sent CAN: {hexstr} (T={throttle}, B={brake}, S={steering})")
    except Exception as e:
        log(f"Failed sending CAN: {e}")
        traceback.print_exc()

    # push history
    with state_lock:
        state["history"].appendleft({
            "ts": time.time(),
            "throttle": throttle,
            "brake": brake,
            "steering": steering,
            "bytes_hex": hexstr
        })

# -------------------------
# Camera / Video stream
# -------------------------
camera_lock = threading.Lock()
camera = cv2.VideoCapture(CAM_INDEX)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 30)

def get_frame():
    """
    Prefer AEB visual overlay if AEB running and has current_frame.
    Otherwise read from camera.
    Returns a BGR numpy array or None.
    """
    # If AEB running and provides visualization, use it
    try:
        with state_lock:
            aeb_sys = state.get("aeb_system")
        if aeb_sys is not None:
            # aeb.get_visualization_frame returns BGR frame or None.
            try:
                vis = aeb_sys.get_visualization_frame()
                if vis is not None:
                    return vis
            except Exception:
                # fall back to camera
                pass
    except Exception:
        pass

    # default camera capture
    with camera_lock:
        ret, frame = camera.read()
    if not ret or frame is None:
        return None
    return frame

def mjpeg_generator():
    while True:
        frame = get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        ret, jpg = cv2.imencode('.jpg', frame)
        if not ret:
            time.sleep(0.02)
            continue
        data = jpg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
        time.sleep(0.03)

# -------------------------
# Radar Reader
# -------------------------
class RadarReader:
    def __init__(self, channel=RADAR_CHANNEL):
        self.channel = channel
        self.thread = None
        self.running = False
        self.targets = deque(maxlen=50)
        self.ch = None
        if radar_module is None:
            log("radar module not available. Radar disabled.")
            return
        try:
            self.ch = radar_module.setUpChannel(channel=channel)
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            log(f"RadarReader started on channel {channel}")
        except Exception as e:
            log(f"RadarReader init failed: {e}")

    def _loop(self):
        try:
            while self.running:
                try:
                    frame = self.ch.read(timeout=100)
                    if 0x710 <= frame.id <= 0x71F:
                        parsed = radar_module.parse_tracked_object(frame.data)
                        if parsed:
                            parsed['ts'] = time.time()
                            self.targets.appendleft(parsed)
                            log(f"Radar target ID={parsed.get('tracking_id')} X={parsed.get('x_distance'):.2f}m")
                except Exception:
                    # no message or parse error
                    time.sleep(0.01)
        except Exception as e:
            log(f"Radar loop error: {e}")
        finally:
            if self.ch:
                try:
                    radar_module.tearDownChannel(self.ch)
                except Exception:
                    pass

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)

# Start radar reader in background (best-effort)
try:
    state['radar'] = RadarReader(channel=RADAR_CHANNEL)
except Exception as e:
    log(f"Could not start RadarReader: {e}")


# Start GNSS reader
try:
    state['gnss'] = GNSSReader()
except Exception as e:
    log(f"Could not start GNSSReader: {e}")

# Start brake pressure reader
try:
    state['brake_pressure_reader'] = BrakePressureReader()
except Exception as e:
    log(f"Could not start BrakePressureReader: {e}")

# -------------------------
# Models: LKA, AEB, ACC, TLSD
# -------------------------

class GNSSReader:
    def __init__(self, port="/dev/ttyTHS1", baudrate=115200):
        self.port = port
        self.baudrate = baudrate
        self.thread = None
        self.running = False
        self.current_speed = 0.0  # km/h
        self.ser = None
        
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            log(f"GNSSReader started on {port}")
        except Exception as e:
            log(f"GNSSReader init failed: {e}")

    def _loop(self):
        try:
            while self.running:
                try:
                    if self.ser and self.ser.in_waiting:
                        line = self.ser.readline().decode(errors="ignore").strip()
                        if line.startswith("$GNRMC"):
                            parts = line.split(",")
                            if len(parts) > 7 and parts[7] != "":
                                speed_knots = float(parts[7])
                                self.current_speed = speed_knots * 1.852
                        elif line.startswith("$GNVTG"):
                            parts = line.split(",")
                            if len(parts) > 7 and parts[7] != "":
                                self.current_speed = float(parts[7])
                except Exception:
                    time.sleep(0.1)
        except Exception as e:
            log(f"GNSS loop error: {e}")

    def stop(self):
        self.running = False
        if self.ser:
            try:
                self.ser.close()
            except:
                pass
        if self.thread:
            self.thread.join(timeout=1)

class BrakePressureReader:
    def __init__(self, channel=0):  # Use same CAN channel as your main system
        self.channel = channel
        self.thread = None
        self.running = False
        self.brake_pressure = 0.0  # PSI
        self.ch = None
        
        try:
            from canlib import canlib
            self.ch = canlib.openChannel(channel, 0)
            self.ch.setBusOutputControl(canlib.canDRIVER_NORMAL)
            self.ch.setBusParams(canlib.canBITRATE_500K)
            self.ch.busOn()
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            log(f"BrakePressureReader started on CAN channel {channel}")
        except Exception as e:
            log(f"BrakePressureReader init failed: {e}")

    def _loop(self):
        try:
            while self.running:
                try:
                    frame = self.ch.read(timeout=100)
                    # Debug: log all received frames temporarily
                    if frame.id == 0x123:
                        log(f"Received pressure CAN frame: ID={frame.id:03X}, data={[hex(b) for b in frame.data]}")
                        if len(frame.data) >= 3 and frame.data[2] == 0x50:
                            pressure_int = (frame.data[0] << 8) | frame.data[1]
                            self.brake_pressure = pressure_int / 100.0
                            log(f"Brake pressure updated: {self.brake_pressure:.2f} PSI")
                except Exception as e:
                    if "timeout" not in str(e).lower():  # Don't log timeouts
                        log(f"CAN read error: {e}")
                    time.sleep(0.01)
        except Exception as e:
            log(f"Brake pressure CAN loop error: {e}")

    def stop(self):
        self.running = False
        if self.ch:
            try:
                self.ch.busOff()
                self.ch.close()
            except:
                pass
        if self.thread:
            self.thread.join(timeout=1)

    def _loop(self):
        try:
            while self.running:
                try:
                    if self.ser and self.ser.in_waiting:
                        line = self.ser.readline().decode(errors="ignore").strip()
                        # Look for "Pressure: XX.XX PSI" in Arduino output
                        pressure_match = re.search(r'Pressure:\s*([\d.]+)\s*PSI', line)
                        if pressure_match:
                            self.brake_pressure = float(pressure_match.group(1))
                except Exception:
                    time.sleep(0.1)
        except Exception as e:
            log(f"Brake pressure loop error: {e}")

    def stop(self):
        self.running = False
        if self.ser:
            try:
                self.ser.close()
            except:
                pass
        if self.thread:
            self.thread.join(timeout=1)

def start_lka(name="LKA"):
    if name in state['models']:
        return False, "Already running"
    stop_flag = threading.Event()
    def dummy_loop():
        log("LKA placeholder running. No real control applied.")
        while not stop_flag.is_set():
            time.sleep(1)
        log("LKA placeholder stopped")
    t = threading.Thread(target=dummy_loop, daemon=True)
    state['models'][name] = {"thread": t, "stop": stop_flag}
    t.start()
    return True, "LKA placeholder started"


def start_aeb(name="AEB"):
    if name in state['models']:
        return False, "Already running"
    if EnhancedSensorFusionAEB is None:
        return False, "AEB implementation not available (missing dependencies)"
    try:
        aeb_sys = EnhancedSensorFusionAEB(radar_channel=RADAR_CHANNEL, use_yolo=False)
        # Start internal threads without running its imshow loop.
        aeb_sys.running = True
        aeb_sys.radar_thread = threading.Thread(target=aeb_sys._radar_loop, daemon=True)
        aeb_sys.vision_thread = threading.Thread(target=aeb_sys._vision_loop, daemon=True)
        aeb_sys.fusion_thread = threading.Thread(target=aeb_sys._fusion_loop, daemon=True)
        aeb_sys.radar_thread.start()
        aeb_sys.vision_thread.start()
        aeb_sys.fusion_thread.start()
        # initialize throttle via existing AEB method
        try:
            aeb_sys._activate_throttle()
        except Exception:
            pass
        state['aeb_system'] = aeb_sys
        # mark model started
        stop_flag = threading.Event()
        state['models'][name] = {"obj": aeb_sys, "stop": stop_flag}
        log("AEB started (background threads).")
        return True, "AEB started"
    except Exception as e:
        log(f"AEB start failed: {e}")
        return False, f"AEB start failed: {e}"

def stop_model(name):
    if name not in state['models']:
        return False, "Not running"
    entry = state['models'].pop(name)
    # If AEB: call its stop()
    if name == "AEB" and state.get('aeb_system') is not None:
        try:
            state['aeb_system'].stop()
        except Exception:
            pass
        state['aeb_system'] = None
        log("AEB stopped")
        return True, "AEB stopped"
    # For LKA or ACC threads set stop event
    try:
        stop_evt = entry.get('stop')
        if hasattr(stop_evt, 'set'):
            stop_evt.set()
        t = entry.get('thread')
        if t and isinstance(t, threading.Thread):
            t.join(timeout=1)
    except Exception:
        pass
    log(f"{name} stopped")
    return True, f"{name} stopped"

# Placeholder ACC and TLSD
def start_acc(name="ACC"):
    if name in state['models']:
        return False, "Already running"
    stop_flag = threading.Event()
    def loop():
        log("ACC placeholder running.")
        while not stop_flag.is_set():
            time.sleep(1)
        log("ACC placeholder stopped")
    t = threading.Thread(target=loop, daemon=True)
    state['models'][name] = {"thread": t, "stop": stop_flag}
    t.start()
    return True, "ACC placeholder started"


def start_tlsd(name="TLSD"):
    if name in state['models']:
        return False, "Already running"
    stop_flag = threading.Event()
    def loop():
        log("TLSD placeholder running.")
        while not stop_flag.is_set():
            time.sleep(1)
        log("TLSD placeholder stopped")
    t = threading.Thread(target=loop, daemon=True)
    state['models'][name] = {"thread": t, "stop": stop_flag}
    t.start()
    return True, "TLSD placeholder started"

# -------------------------
# Flask routes (API)
# -------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/command", methods=["POST"])
def api_command():
    data = request.get_json() or {}
    throttle = data.get("throttle")
    brake = data.get("brake")
    steering = data.get("steering")
    send_command_and_record(throttle, brake, steering)
    return jsonify(success=True, throttle=state["throttle"], brake=state["brake"], steering=state["steering"])

@app.route("/api/center_steering", methods=["POST"])
def api_center_steering():
    send_command_and_record(steering=50)
    return jsonify(success=True, steering=50)

@app.route("/api/brake_on", methods=["POST"])
def api_brake_on():
    send_command_and_record(brake=100, throttle=0)
    return jsonify(success=True)

@app.route("/api/brake_release", methods=["POST"])
def api_brake_release():
    send_command_and_record(brake=0)
    return jsonify(success=True)

@app.route("/api/adjust_steer", methods=["POST"])
def api_adjust_steer():
    data = request.get_json() or {}
    delta = int(data.get("delta", 0))
    with state_lock:
        s = state["steering"]
    s2 = clamp_int(s + delta, 0, 100)
    send_command_and_record(steering=s2)
    return jsonify(success=True, steering=s2)

@app.route("/api/history")
def api_history():
    with state_lock:
        hist = list(state["history"])
    # convert ts to readable
    for h in hist:
        h['ts_readable'] = time.strftime("%H:%M:%S", time.localtime(h['ts']))
    return jsonify(history=hist)

@app.route("/api/logs")
def api_logs():
    with state_lock:
        logs = list(state["logs"])
    return jsonify(logs=logs)

@app.route("/api/radar")
def api_radar():
    radar = state.get('radar')
    if radar is None:
        return jsonify(targets=[])
    return jsonify(targets=list(radar.targets))

@app.route("/api/status")
def api_status():
    with state_lock:
        throttle = state["throttle"]
        brake = state["brake"]
        steering = state["steering"]
    
    # Get speed from GNSS
    speed_kmh = 0.0
    if state.get('gnss'):
        speed_kmh = state['gnss'].current_speed
    
    # Get brake pressure
    brake_pressure = 0.0
    if state.get('brake_pressure_reader'):
        brake_pressure = state['brake_pressure_reader'].brake_pressure
    
    # Convert steering to angle
    steering_angle = steering_percentage_to_angle(steering)
    
    return jsonify({
        "speed_kmh": round(speed_kmh, 2),
        "steering_angle": round(steering_angle, 1),
        "throttle_percent": throttle,
        "brake_percent": brake,
        "brake_pressure_psi": round(brake_pressure, 1)
    })

@app.route("/api/start_model", methods=["POST"])
def api_start_model():
    data = request.get_json() or {}
    model = (data.get("model") or "").upper()
    if model == "LKA":
        ok, msg = start_lka()
    elif model == "AEB":
        ok, msg = start_aeb()
    elif model == "ACC":
        ok, msg = start_acc()
    elif model == "TLSD":
        ok, msg = start_tlsd()
    else:
        return jsonify(success=False, error="Unknown model"), 400
    return jsonify(success=ok, msg=msg)

@app.route("/api/stop_model", methods=["POST"])
def api_stop_model():
    data = request.get_json() or {}
    model = (data.get("model") or "").upper()
    ok, msg = stop_model(model)
    return jsonify(success=ok, msg=msg)

# -------------------------
# Graceful shutdown helpers
# -------------------------
def shutdown_all_models():
    names = list(state['models'].keys())
    for n in names:
        try:
            stop_model(n)
        except Exception:
            pass
    if state.get('radar'):
        try:
            state['radar'].stop()
        except Exception:
            pass
    if state.get('gnss'):
        try:
            state['gnss'].stop()
        except Exception:
            pass
    if state.get('brake_pressure_reader'):
        try:
            state['brake_pressure_reader'].stop()
        except Exception:
            pass
    if camera:
        try:
            camera.release()
        except Exception:
            pass

import atexit
atexit.register(shutdown_all_models)

# -------------------------
# Start with a neutral command to ensure vehicle is in known state
# -------------------------
send_command_and_record(throttle=0, brake=0, steering=50)

def open_browser():
    webbrowser.open("http://127.0.0.1:5000/")

if __name__ == "__main__":
    # Use threaded Flask server. For production use a WSGI server.
    
    threading.Timer(1.0, open_browser).start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    
    
    
