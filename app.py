import os
import uuid
import cv2
import numpy as np
import sqlite3
import requests
import threading
import time
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from hybrid_inference import analyze_video

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# --- TELEGRAM CONFIGURATION (READ FROM .env / ENVIRONMENT VARIABLES) ---
TELEGRAM_BOT_TOKEN = (
    os.environ.get("TELEGRAM_BOT_TOKEN", "").strip().strip('"').strip("'").strip("<>")
)
TELEGRAM_CHAT_ID = (
    os.environ.get("TELEGRAM_CHAT_ID", "").strip().strip('"').strip("'").strip("<>")
)

if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
    print(f"[*] Telegram Alerts: ENABLED (Chat ID: {TELEGRAM_CHAT_ID})")
else:
    print(
        "[!] Telegram Alerts: DISABLED — set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env "
        f"(looked in: {os.path.join(BASE_DIR, '.env')})"
    )


def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM SKIP] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is empty in .env")
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env"
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        resp = requests.post(url, json=payload, timeout=8)
        if resp.ok:
            print(f"[TELEGRAM OK] Alert sent to chat {TELEGRAM_CHAT_ID}")
            return True, "Sent successfully"
        err_detail = resp.text[:200]
        print(f"[TELEGRAM ERROR {resp.status_code}] {err_detail}")
        return False, f"HTTP {resp.status_code}: {err_detail}"
    except Exception as e:
        print(f"[TELEGRAM EXCEPTION] Failed to send Telegram alert: {e}")
        return False, str(e)


# --- DATABASE INITIALIZATION ---
def init_db():
    """Creates a local SQLite database for event logging if it doesn't exist."""
    conn = sqlite3.connect(os.path.join(BASE_DIR, "surveillance.db"), timeout=10)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS security_events
           (id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event_type TEXT,
            track_id INTEGER)"""
    )
    conn.commit()
    conn.close()


init_db()

# Load tracking model once at startup
yolo_tracker = YOLO("yolov8s.pt")


# --- MODE 1: FORENSIC FILE UPLOAD ---
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/test_telegram")
def test_telegram():
    """Quick browser check (http://127.0.0.1:5000/test_telegram) to verify .env credentials."""
    ok, detail = send_telegram_alert("Test Alert: Hybrid Surveillance Telegram Bot is connected!")
    return jsonify({"ok": ok, "detail": detail, "chat_id_loaded": bool(TELEGRAM_CHAT_ID)}), (
        200 if ok else 400
    )


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    safe_name = secure_filename(file.filename)
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported video format '{ext}'. Allowed: MP4, AVI, MOV, MKV, WEBM."}), 400

    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)

    try:
        file.save(filepath)
        result = analyze_video(filepath)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {str(exc)}"}), 500
    finally:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass


# --- THREAD-SAFE CAMERA STATE MANAGEMENT ---
camera_lock = threading.Lock()
camera_active = False


@app.route("/toggle_camera", methods=["POST"])
def toggle_camera():
    global camera_active
    with camera_lock:
        camera_active = not camera_active
        active_state = camera_active
    return jsonify({"status": "success", "camera_active": active_state})


# --- MODE 2: LIVE SURVEILLANCE FEED ---
def generate_live_frames():
    """Captures live webcam feed, runs YOLOv8 tracking, checks fence intrusions, and logs events."""
    cap = None
    logged_intruders = set()
    alarm_cooldown = 0

    try:
        while True:
            with camera_lock:
                is_active = camera_active

            if not is_active:
                if cap is not None:
                    cap.release()
                    cap = None

                black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    black_frame,
                    "CAMERA OFFLINE",
                    (180, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    black_frame,
                    "Click 'Initialize Camera Feed' to start",
                    (100, 280),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 200, 200),
                    1,
                )
                _, buffer = cv2.imencode(".jpg", black_frame)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
                time.sleep(0.5)
                continue

            if cap is None:
                cap = cv2.VideoCapture(0)

            success, frame = cap.read()
            if not success:
                time.sleep(0.1)
                continue

            h, w = frame.shape[:2]
            fence = np.array(
                [[int(w * 0.5), 0], [w, 0], [w, h], [int(w * 0.5), h]], np.int32
            ).reshape((-1, 1, 2))

            results = yolo_tracker.track(
                frame, classes=[0], conf=0.6, iou=0.45, persist=True, verbose=False
            )
            annotated_frame = frame.copy()
            zone_color = (255, 0, 0)
            intrusion_detected = False

            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy()
                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = box
                    if (x2 - x1) < 50 or (y2 - y1) < 50:
                        continue

                    cv2.rectangle(
                        annotated_frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (255, 165, 0),
                        2,
                    )
                    cx = int((x1 + x2) / 2)
                    cy = int(y2)
                    points_to_test = [
                        (x1, y1),
                        (x2, y1),
                        (x1, y2),
                        (x2, y2),
                        (cx, cy),
                        (cx, int((y1 + y2) / 2)),
                    ]
                    inside = any(
                        cv2.pointPolygonTest(fence, (int(pt[0]), int(pt[1])), False) >= 0
                        for pt in points_to_test
                    )

                    if inside:
                        intrusion_detected = True
                        cv2.circle(annotated_frame, (cx, cy), 8, (0, 0, 255), -1)
                        cv2.putText(
                            annotated_frame,
                            f"ID:{int(track_id)} INTRUDER",
                            (int(x1), max(25, int(y1) - 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )

                        if track_id not in logged_intruders:
                            conn = sqlite3.connect("surveillance.db", timeout=10)
                            c = conn.cursor()
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            c.execute(
                                "INSERT INTO security_events (timestamp, event_type, track_id) VALUES (?, ?, ?)",
                                (timestamp, "Virtual Fence Breach", int(track_id)),
                            )
                            conn.commit()
                            conn.close()
                            logged_intruders.add(track_id)
                            alert_msg = (
                                f"SECURITY ALERT\n\n"
                                f"Event: Virtual Fence Breach\n"
                                f"Intruder ID: {int(track_id)}\n"
                                f"Time: {timestamp}"
                            )
                            threading.Thread(
                                target=send_telegram_alert, args=(alert_msg,), daemon=True
                            ).start()
                    else:
                        cv2.circle(annotated_frame, (cx, cy), 8, (0, 255, 0), -1)
                        cv2.putText(
                            annotated_frame,
                            f"ID:{int(track_id)}",
                            (int(x1), max(20, int(y1) - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )
                        if track_id in logged_intruders:
                            logged_intruders.remove(track_id)

            if intrusion_detected:
                alarm_cooldown = 30

            if alarm_cooldown > 0:
                zone_color = (0, 0, 255)
                cv2.putText(
                    annotated_frame,
                    "CRITICAL: VIRTUAL FENCE BREACHED",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3,
                )
                alarm_cooldown -= 1
            else:
                cv2.putText(
                    annotated_frame,
                    "LIVE SURVEILLANCE: ACTIVE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

            cv2.polylines(annotated_frame, [fence], isClosed=True, color=zone_color, thickness=3)
            _, buffer = cv2.imencode(".jpg", annotated_frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        if cap is not None:
            cap.release()


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_live_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    # use_reloader=False prevents loading CLIP + YOLOv8 + Bi-LSTM twice into GPU VRAM
    app.run(debug=debug_enabled, use_reloader=False, port=5000)
