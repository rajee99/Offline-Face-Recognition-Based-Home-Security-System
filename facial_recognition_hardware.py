
def rfid_read_uid_once(reader):
    """
    UID-only read (no auth). This is the most reliable method.
    Returns UID string or None.
    """
    try:
        if hasattr(reader, "read_id_no_block"):
            uid = reader.read_id_no_block()
            return str(uid) if uid else None
        if hasattr(reader, "read_id"):
            uid = reader.read_id()
            return str(uid) if uid else None
        # fallback (may auth/read blocks)
        rid, _txt = reader.read()
        return str(rid) if rid else None
    except Exception:
        return None

import json
import time
import gc
import pickle
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import face_recognition
from picamera2 import Picamera2

import RPi.GPIO as GPIO

# RFID (your vendor wrapper)
try:
    from SimpleMFRC522 import SimpleMFRC522
except Exception:
    SimpleMFRC522 = None


APP_ROOT = Path(__file__).resolve().parent
SNAP_DIR = APP_ROOT / "snapshots"
LOG_DIR = APP_ROOT / "logs"
SNAP_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
ERR_LOG = LOG_DIR / "hardware_errors.log"


def log_exc(prefix=""):
    with open(ERR_LOG, "a") as f:
        f.write(f"\n[{datetime.now().isoformat()}] {prefix}\n")
        f.write(traceback.format_exc())
        f.write("\n")


def now_ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_cfg():
    with open(APP_ROOT / "config.json", "r") as f:
        return json.load(f)


def authorized_map(cfg):
    # {"jaryd": {"4335..","..."}}
    m = {}
    for item in cfg.get("authorized", []):
        name = item.get("name")
        if not name:
            continue
        m[name] = set(str(x) for x in item.get("rfid_uids", []))
    return m


# ---------- Servo (RPi.GPIO PWM) ----------
class Servo:
    def __init__(self, pin, hz, locked_duty, unlocked_duty):
        self.pin = int(pin)
        self.hz = float(hz)
        self.locked = float(locked_duty)
        self.unlocked = float(unlocked_duty)

        GPIO.setup(self.pin, GPIO.OUT)
        self.pwm = GPIO.PWM(self.pin, self.hz)
        self.pwm.start(0)
        time.sleep(0.2)

        # Always start locked
        self.lock()

    def _move(self, duty, hold=0.6):
        self.pwm.ChangeDutyCycle(duty)
        time.sleep(hold)
        self.pwm.ChangeDutyCycle(0)
        time.sleep(0.4)

    def lock(self):
        self._move(self.locked)

    def unlock(self):
        self._move(self.unlocked)

    def cleanup(self):
        try:
            self.pwm.ChangeDutyCycle(0)
        except Exception:
            pass
        try:
            self.pwm.stop()
        except Exception:
            pass


# ---------- Camera ----------
def init_camera(size=(1280, 720), retries=3):
    """
    Robust camera init for Pi 5 / Picamera2.
    Retries because libcamera can take a moment to release after close().
    """
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            picam2 = Picamera2()
            picam2.configure(picam2.create_preview_configuration(main={"format": "XRGB8888", "size": size}))
            picam2.start()
            time.sleep(0.6)
            return picam2
        except Exception as e:
            last_err = e
            # If partially constructed, try to stop/close it
            try:
                stop_camera(locals().get("picam2", None))
            except Exception:
                pass
            time.sleep(1.0)
    raise RuntimeError(f"Camera init failed after {retries} tries: {last_err}")

def stop_camera(picam2):
    """
    IMPORTANT: stop() alone is not enough.
    close() + small delay + gc helps release camera back to Available.
    """
    try:
        if picam2 is None:
            return
        try:
            picam2.stop()
        except Exception:
            pass
        try:
            picam2.close()
        except Exception:
            pass
    finally:
        # Force cleanup of internal threads/buffers
        try:
            del picam2
        except Exception:
            pass
        gc.collect()
        time.sleep(1.2)
def capture_frame(picam2):
    return picam2.capture_array()


# ---------- Face recognition ----------
def load_encodings():
    with open("encodings.pickle", "rb") as f:
        data = pickle.loads(f.read())
    return data["encodings"], data["names"]


def recognize_faces(frame_bgr, known_enc, known_names, cv_scaler=4):
    """
    Returns list of detections: [(box, name, distance)]
    box is (top,right,bottom,left) in ORIGINAL frame coordinates.
    """
    small = cv2.resize(frame_bgr, (0, 0), fx=1/cv_scaler, fy=1/cv_scaler)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    locs = face_recognition.face_locations(rgb_small)
    encs = face_recognition.face_encodings(rgb_small, locs, model="large")

    detections = []
    for (top, right, bottom, left), enc in zip(locs, encs):
        name = "Unknown"
        dist = 1.0

        if len(known_enc) > 0:
            dists = face_recognition.face_distance(known_enc, enc)
            best_idx = int(np.argmin(dists))
            dist = float(dists[best_idx])
            # threshold: lower is better; 0.6 is common; we use 0.55 for fewer false positives
            if dist <= 0.55:
                name = known_names[best_idx]

        # scale coords back to original
        top *= cv_scaler; right *= cv_scaler; bottom *= cv_scaler; left *= cv_scaler
        detections.append(((top, right, bottom, left), name, dist))

    return detections


def draw_preview(frame, detections, status_line):
    out = frame.copy()

    for (top, right, bottom, left), name, dist in detections:
        cv2.rectangle(out, (left, top), (right, bottom), (0, 255, 0) if name != "Unknown" else (0, 0, 255), 2)
        label = f"{name}"
        cv2.rectangle(out, (left, top - 25), (right, top), (0, 255, 0) if name != "Unknown" else (0, 0, 255), cv2.FILLED)
        cv2.putText(out, label, (left + 6, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    cv2.putText(out, status_line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(out, "Press q to close preview", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return out


def ensure_bgr(frame):
    """
    Picamera2 preview can deliver XRGB8888 (4 channels).
    Convert to BGR for OpenCV saving/processing.
    """
    import cv2
    if frame is None:
        return None
    if getattr(frame, "ndim", 0) == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame

def save_snapshot(frame):
    fn = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
    cv2.imwrite(str(SNAP_DIR / fn), ensure_bgr(frame))
    return fn


# ---------- RFID with real timeout (thread) ----------
import threading
from notifications import notify_event
def rfid_read_uid_with_timeout(reader, timeout_s: float):
    result = {"uid": None}

    def worker():
        try:
            rid, _txt = reader.read()
            result["uid"] = str(rid)
        except Exception:
            result["uid"] = None

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout_s)
    return result["uid"]


# ---------- Door session state machine ----------
def door_session(cfg, known_enc, known_names, servo):
    amap = authorized_map(cfg)


    # BLACKLIST_5S_LOGIC: per-door-session blacklist state
    blacklisted = {u.get("name") for u in cfg.get("authorized", []) if u.get("blacklisted") is True}
    bl_delay = float(cfg.get("door", {}).get("blacklist_alarm_delay_seconds", 5))
    bl_buzz_s = float(cfg.get("door", {}).get("blacklist_buzzer_seconds", 2))
    bl_first_seen = None
    bl_last_seen = None
    bl_alarm_done = False
    bl_gap_reset_s = 0.6  # if not seen for > this, timer resets
    # Always force lock at start of each door event (safety)
    try:
        servo.lock()
    except Exception:
        log_exc("servo lock at session start failed")

    # Setup RFID reader only if available
    reader = None
    if SimpleMFRC522 is not None:
        try:
            reader = SimpleMFRC522()
        except Exception:
            log_exc("RFID reader init failed")
            reader = None

    session_seconds = float(cfg["door"].get("session_seconds", 3))
    rfid_timeout = float(cfg["door"].get("rfid_timeout_seconds", 8))
    unlock_seconds = float(cfg["door"].get("unlock_seconds", 3))

    # Camera ON for this session only
    picam2 = init_camera(size=(1280, 720))
    cv_scaler = int(cfg.get("face", {}).get("cv_scaler", 4))
    window_name = "Door Camera Preview"

    best_candidate = None  # (name, best_dist)
    best_frame = None
    best_detections = []

    t_end = time.time() + session_seconds
    status = "Scanning faces..."

    try:
        while time.time() < t_end:
            frame = capture_frame(picam2)
            dets = recognize_faces(frame, known_enc, known_names, cv_scaler=cv_scaler)
            now = time.time()
            # BLACKLIST_5S_LOGIC: confirm blacklisted face persists >= bl_delay
            seen_blacklisted = any((name in blacklisted) for (_box, name, _dist) in dets)
            if not bl_alarm_done:
                if seen_blacklisted:
                    if bl_first_seen is None:
                        bl_first_seen = now
                    if (bl_last_seen is not None) and ((now - bl_last_seen) > bl_gap_reset_s):
                        bl_first_seen = now
                    bl_last_seen = now
                    if (now - bl_first_seen) >= bl_delay:
                        print(f"[SECURITY] Blacklisted face confirmed (>= {bl_delay:.1f}s). Buzzing...")
                        try:
                            GPIO.output(cfg['pins']['buzzer'], 1)
                            time.sleep(bl_buzz_s)
                        finally:
                            GPIO.output(cfg['pins']['buzzer'], 0)
                        bl_alarm_done = True
                else:
                    if (bl_last_seen is not None) and ((now - bl_last_seen) > bl_gap_reset_s):
                        bl_first_seen = None
                        bl_last_seen = None

            # choose best authorized face if any appears (ignore Unknown if authorized present)
            # Among authorized names: pick the lowest distance (most confident)
            for (_box, name, dist) in dets:
                if name in amap:
                    if best_candidate is None or dist < best_candidate[1]:
                        best_candidate = (name, dist)
                        best_frame = frame
                        best_detections = dets

            # If we never saw an authorized face, keep last frame for snapshot
            if best_frame is None:
                best_frame = frame
                best_detections = dets

            if best_candidate is not None:
                status = f"Authorized face seen: {best_candidate[0]} (tap RFID soon)"
            else:
                status = "No authorized face seen yet"

            prev = draw_preview(frame, dets, status)
            cv2.imshow(window_name, prev)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # keep camera running a little longer if we need RFID
        pass

    # Decision:
    ts = now_ts()

    chosen_name = best_candidate[0] if best_candidate else "Unknown"
    face_ok = (chosen_name in amap)
    # BLACKLIST_5S_LOGIC: never allow unlock for blacklisted identity
    if chosen_name in blacklisted:
        face_ok = False


    rfid_val = None
    rfid_ok = False

    # Only read RFID if an authorized face was seen at least once
    if face_ok and reader is not None:
        status = f"BLACKLISTED ({chosen_name}) - NO UNLOCK" if (chosen_name in blacklisted) else f"Face OK ({chosen_name}). Waiting for RFID..."
        t_rfid_end = time.time() + rfid_timeout

        while time.time() < t_rfid_end and rfid_val is None:
            frame = capture_frame(picam2)
            dets = recognize_faces(frame, known_enc, known_names, cv_scaler=cv_scaler)
            prev = draw_preview(frame, dets, status)
            cv2.imshow(window_name, prev)
            cv2.waitKey(1)

            # Non-blocking real timeout read
            uid = rfid_read_uid_once(reader)
            if uid is not None:
                rfid_val = str(uid)
                break

        if rfid_val is not None:
            rfid_ok = (rfid_val in amap.get(chosen_name, set()))

    # STRICT AUTH: must match BOTH face and that face's RFID
    unlock = bool((chosen_name != "Unknown") and face_ok and rfid_ok)

    # Snapshot: prefer the best authorized frame when available
    snap_frame = best_frame if best_frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    snap_fn = save_snapshot(snap_frame)

    msg = ""
    if unlock:
        try:
            servo.unlock()
            time.sleep(unlock_seconds)
        except Exception:
            log_exc("servo unlock failed")
            msg = "Servo unlock failed"
        finally:
            try:
                servo.lock()
            except Exception:
                log_exc("servo relock failed")
                msg = (msg + " | " if msg else "") + "Servo relock failed"
        if not msg:
            msg = "Unlocked then relocked"
    else:
        if not face_ok:
            msg = "Unauthorized face (no unlock)"
        else:
            msg = "RFID mismatch/timeout (no unlock)"

    # Close preview + camera AFTER lock decision
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        pass
    stop_camera(picam2)

    # Dashboard logging (simple local append to JSONL if no dashboard endpoint)
    # If your repo already posts to Flask dashboard endpoint, keep your existing logic there.
    # For now, write to a local file too.
    event = {
        "ts": ts,
        "zone": "Door",
        "name": chosen_name,
        "authorized": bool(unlock),
        "rfid": rfid_val,
        "snapshot_path": snap_fn,
        "message": msg
    }
    with open(LOG_DIR / "events.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")

    print("DOOR EVENT:", event)
    notify_event(event)

    return event


def window_event(cfg):
    ts = now_ts()
    delay_s = float(cfg["window"].get("delay_seconds", 2))
    buzz_s = float(cfg["window"].get("buzzer_seconds", 5))
    buzzer_pin = int(cfg["pins"]["buzzer"])

    time.sleep(delay_s)
    GPIO.output(buzzer_pin, 1)
    time.sleep(buzz_s)
    GPIO.output(buzzer_pin, 0)

    event = {
        "ts": ts,
        "zone": "Window",
        "name": None,
        "authorized": None,
        "rfid": None,
        "snapshot_path": None,
        "message": "Window Motion"
    }
    with open(LOG_DIR / "events.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
    print("WINDOW EVENT:", event)
    notify_event(event)
    return event


def main():
    cfg = load_cfg()
    pins = cfg["pins"]

    door_pir = int(pins["door_pir"])
    win_pir = int(pins["window_pir"])
    buzzer_pin = int(pins["buzzer"])
    servo_pin = int(pins["servo"])

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)

    GPIO.setup(door_pir, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
    GPIO.setup(win_pir, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)

    GPIO.setup(buzzer_pin, GPIO.OUT)
    GPIO.output(buzzer_pin, 0)

    known_enc, known_names = load_encodings()

    servo = Servo(
        pin=servo_pin,
        hz=cfg.get("servo", {}).get("pwm_hz", 50),
        locked_duty=cfg.get("servo", {}).get("locked_duty", 2.5),
        unlocked_duty=cfg.get("servo", {}).get("unlocked_duty", 7.5),
    )

    print("[INFO] Running. Door PIR triggers camera preview + recognition.")
    print("[INFO] Window PIR triggers buzzer.")
    print("[INFO] Press Ctrl+C to stop.")

    last_door = 0.0
    last_win = 0.0
    debounce = float(cfg.get("system", {}).get("pir_debounce_seconds", 2))

    try:
        while True:
            t = time.time()

            if GPIO.input(door_pir) == 1 and (t - last_door) > debounce:
                last_door = t
                try:
                    door_session(cfg, known_enc, known_names, servo)
                except Exception:
                    log_exc("door_session failed")

            if GPIO.input(win_pir) == 1 and (t - last_win) > debounce:
                last_win = t
                try:
                    window_event(cfg)
                except Exception:
                    log_exc("window_event failed")

            time.sleep(0.05)

    finally:
        try:
            servo.lock()
        except Exception:
            pass
        try:
            servo.cleanup()
        except Exception:
            pass
        try:
            GPIO.output(buzzer_pin, 0)
        except Exception:
            pass
        GPIO.cleanup()


if __name__ == "__main__":
    main()
