from flask import Flask, render_template, Response, request, jsonify
from flask_socketio import SocketIO, emit
import cv2
import threading
import time
import os
import sqlite3
from ultralytics import YOLO
from collections import defaultdict, deque
import traceback
import queue
import numpy as np
from datetime import datetime, timedelta
from config_final import TWILIO_SETTINGS, VIDEO_SETTINGS, DETECTION_SETTINGS, MODEL_SETTINGS, WEB_SETTINGS, DATABASE_SETTINGS

# Twilio import
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except Exception:
    TWILIO_AVAILABLE = False

app = Flask(__name__)
app.secret_key = os.urandom(24)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ==================== GLOBAL STATE ====================
detection_running = False
stop_event = threading.Event()
detection_thread = None
stats_thread = None
frame_queue = queue.Queue(maxsize=2)
latest_frame = None
cap = None
model = None
uploaded_video_path = None

# Thread-safe stats
stats_lock = threading.Lock()
stats_dict = {
    'total_detections': 0,
    'suspicious_objects': 0,
    'loitering_events': 0,
    'fps': 0.0,
    'start_time': None
}

# FPS tracking (rolling average of last 30 frames)
fps_deque = deque(maxlen=30)

# ==================== CONFIGURATION ====================
MODEL_PATH = MODEL_SETTINGS['MODEL_SIZE']
CONF_THRESHOLD = DETECTION_SETTINGS['CONFIDENCE_THRESHOLD']
WIDTH = VIDEO_SETTINGS['FRAME_WIDTH']
HEIGHT = VIDEO_SETTINGS['FRAME_HEIGHT']
ALERT_COOLDOWN_S = DETECTION_SETTINGS['ALERT_COOLDOWN']

# Class names and display map (from detect.py)
CLASS_NAMES = {
    0: "car",
    1: "face hiding",
    2: "gun",
    3: "human",
    4: "human in hurry",
    5: "human_brakingdoor",
    6: "human_lockunlocking",
    7: "knife"
}

DISPLAY_MAP = {
    "gun": "SUSPICIOUS ACTIVITY",
    "knife": "SUSPICIOUS ACTIVITY",
    "face hiding": "SUSPICIOUS PERSON"
}

# Suspicious labels
SUSPICIOUS_RAW = {"gun", "knife", "face hiding"}
SUSPICIOUS_MAPPED = set(DISPLAY_MAP.values())
SUSPICIOUS_LABELS_NORMALIZED = set([s.lower() for s in SUSPICIOUS_RAW]) | set([s.lower() for s in SUSPICIOUS_MAPPED])
SUSPICIOUS_SUBSTRINGS = ["suspicious", "danger", "mask", "masked"]

last_alert_time = defaultdict(lambda: 0.0)

# Twilio settings from config
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", TWILIO_SETTINGS['ACCOUNT_SID'])
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", TWILIO_SETTINGS['AUTH_TOKEN'])
TWILIO_FROM = os.getenv("TWILIO_FROM", TWILIO_SETTINGS['WHATSAPP_NUMBER'])
TWILIO_TO = os.getenv("TWILIO_TO", TWILIO_SETTINGS['RECEIVER_WHATSAPP_NUMBER'])

# ==================== DATABASE FUNCTIONS ====================
def init_db():
    """Initialize database with detections table"""
    conn = sqlite3.connect(DATABASE_SETTINGS['DATABASE_FILE'])
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            detection_type TEXT,
            object_name TEXT,
            confidence REAL,
            location_x INTEGER,
            location_y INTEGER,
            alert_sent BOOLEAN
        )
    ''')
    conn.commit()
    conn.close()

def insert_detection(detection_type, object_name, confidence, location_x, location_y, alert_sent):
    """Insert detection into database"""
    try:
        conn = sqlite3.connect(DATABASE_SETTINGS['DATABASE_FILE'])
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO detections (timestamp, detection_type, object_name, confidence, location_x, location_y, alert_sent)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (timestamp, detection_type, object_name, confidence, location_x, location_y, alert_sent))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[ERROR] Failed to insert detection: {e}")

def get_analytics_data():
    """Get analytics data from database"""
    try:
        conn = sqlite3.connect(DATABASE_SETTINGS['DATABASE_FILE'])
        cursor = conn.cursor()
        
        # Object counts
        cursor.execute('''
            SELECT object_name, COUNT(*) as count
            FROM detections
            GROUP BY object_name
            ORDER BY count DESC
        ''')
        object_counts = dict(cursor.fetchall())
        
        # Time series (last 24 hours, grouped by hour)
        cursor.execute('''
            SELECT strftime('%Y-%m-%d %H:00:00', timestamp) as hour, COUNT(*) as count
            FROM detections
            WHERE timestamp >= datetime('now', '-24 hours')
            GROUP BY hour
            ORDER BY hour
        ''')
        time_series = cursor.fetchall()
        
        # Suspicious object counts
        suspicious_list = list(SUSPICIOUS_RAW) + list(SUSPICIOUS_MAPPED)
        placeholders = ','.join(['?' for _ in suspicious_list])
        cursor.execute(f'''
            SELECT object_name, COUNT(*) as count
            FROM detections
            WHERE object_name IN ({placeholders})
            GROUP BY object_name
            ORDER BY count DESC
        ''', suspicious_list)
        suspicious_counts = dict(cursor.fetchall())
        
        # Hourly distribution (all time)
        cursor.execute('''
            SELECT strftime('%H', timestamp) as hour, COUNT(*) as count
            FROM detections
            GROUP BY hour
            ORDER BY hour
        ''')
        hourly_distribution = dict(cursor.fetchall())
        
        conn.close()
        
        return {
            'object_counts': object_counts,
            'time_series': time_series,
            'suspicious_counts': suspicious_counts,
            'hourly_distribution': hourly_distribution
        }
    except Exception as e:
        print(f"[ERROR] Failed to get analytics data: {e}")
        return {
            'object_counts': {},
            'time_series': [],
            'suspicious_counts': {},
            'hourly_distribution': {}
        }

# ==================== TWILIO ALERT FUNCTIONS ====================
def send_whatsapp_alert_async(text):
    """Send WhatsApp alert asynchronously"""
    if not TWILIO_AVAILABLE:
        socketio.emit('log', {'message': '[ALERT] Twilio not available. Cannot send WhatsApp.'})
        return False

    def _send():
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            msg = client.messages.create(from_=TWILIO_FROM, body=text, to=TWILIO_TO)
            socketio.emit('log', {'message': f'[ALERT] WhatsApp sent, sid: {getattr(msg, "sid", None)}'})
        except Exception:
            socketio.emit('log', {'message': '[ALERT ERROR] Failed to send WhatsApp.'})
            traceback.print_exc()

    t = threading.Thread(target=_send, daemon=True)
    t.start()
    return True

def is_label_suspicious(label):
    """Check if label is suspicious"""
    if label is None:
        return False
    lbl = label.lower()
    if lbl in SUSPICIOUS_LABELS_NORMALIZED:
        return True
    for sub in SUSPICIOUS_SUBSTRINGS:
        if sub in lbl:
            return True
    return False

def maybe_alert(detected_names):
    """Send alert if suspicious object detected (with cooldown)"""
    now = time.time()
    for name in detected_names:
        if name is None:
            continue
        normalized = name.lower()
        if is_label_suspicious(name):
            key = normalized
            last = last_alert_time.get(key, 0.0)
            if now - last > ALERT_COOLDOWN_S:
                last_alert_time[key] = now
                text = f"ALERT: Suspicious object/person detected: {name}. Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                socketio.emit('log', {'message': f'[ALERT] Triggering alert: {text}'})
                send_whatsapp_alert_async(text)

# ==================== DETECTION HELPER FUNCTIONS ====================
def safe_cls_value(box):
    """Return integer class id from box.cls"""
    try:
        if hasattr(box.cls, "item"):
            return int(box.cls.item())
        val = box.cls[0] if isinstance(box.cls, (list, tuple)) else box.cls
        return int(val)
    except Exception:
        try:
            return int(box.cls)
        except Exception:
            return None

def safe_conf_value(box):
    """Return float confidence from box.conf"""
    try:
        if hasattr(box.conf, "item"):
            return float(box.conf.item())
        val = box.conf[0] if isinstance(box.conf, (list, tuple)) else box.conf
        return float(val)
    except Exception:
        try:
            return float(box.conf)
        except Exception:
            return 0.0

def draw_custom_boxes(frame, results):
    """Draw custom colored bounding boxes on frame"""
    detected_names = set()
    
    for r in results:
        for box in r.boxes:
            try:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                cls_id = safe_cls_value(box)
                if cls_id is None:
                    continue
                    
                conf = safe_conf_value(box)
                
                # Get label
                name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                display_name = DISPLAY_MAP.get(name, name)
                detected_names.add(display_name)
                
                # Color: Red for suspicious, Green for normal
                is_suspicious = is_label_suspicious(display_name)
                color = (0, 0, 255) if is_suspicious else (0, 255, 0)  # BGR format
                
                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                label = f"{display_name} {conf:.2f}"
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    frame,
                    (x1, y1 - label_height - baseline - 5),
                    (x1 + label_width, y1),
                    color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - baseline - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )
                
                # Store detection in database
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                insert_detection(
                    detection_type='suspicious' if is_suspicious else 'normal',
                    object_name=display_name,
                    confidence=conf,
                    location_x=center_x,
                    location_y=center_y,
                    alert_sent=is_suspicious
                )
                
            except Exception as e:
                print(f"[ERROR] Failed to draw box: {e}")
                continue
    
    return frame, detected_names

def detect_frame(frame):
    """Run YOLO detection on frame and draw custom boxes"""
    global model
    if model is None:
        return frame, set()

    try:
        frame_resized = cv2.resize(frame, (WIDTH, HEIGHT))
        results = model(frame_resized, conf=CONF_THRESHOLD, verbose=False)
        
        # Draw custom boxes instead of using .plot()
        annotated_frame, detected_names = draw_custom_boxes(frame_resized, results)
        
        return annotated_frame, detected_names
    except Exception as e:
        print(f"[ERROR] Detection failed: {e}")
        return frame, set()

# ==================== DETECTION LOOP ====================
def detection_loop():
    """Main detection loop with FPS tracking and stats updates"""
    global detection_running, latest_frame, cap, stats_dict, fps_deque
    
    print("[INFO] Detection loop started")
    
    while detection_running and not stop_event.is_set():
        try:
            if cap and cap.isOpened():
                frame_start = time.time()
                
                ret, frame = cap.read()
                if not ret:
                    print("[WARN] Failed to read frame, stopping detection")
                    break
                
                # Run detection
                annotated_frame, detected_names = detect_frame(frame)
                
                # Calculate FPS
                frame_time = time.time() - frame_start
                if frame_time > 0:
                    fps = 1.0 / frame_time
                    fps_deque.append(fps)
                    avg_fps = sum(fps_deque) / len(fps_deque)
                else:
                    avg_fps = 0.0
                
                # Draw FPS on frame with color coding
                fps_color = (0, 255, 0) if avg_fps >= 20 else (0, 165, 255) if avg_fps >= 10 else (0, 0, 255)
                cv2.putText(
                    annotated_frame,
                    f"FPS: {avg_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    fps_color,
                    2
                )
                
                # Update stats
                with stats_lock:
                    stats_dict['fps'] = avg_fps
                    if detected_names:
                        stats_dict['total_detections'] += len(detected_names)
                        suspicious_count = sum(1 for name in detected_names if is_label_suspicious(name))
                        stats_dict['suspicious_objects'] += suspicious_count
                
                # Log detections
                if detected_names:
                    socketio.emit('log', {'message': f'Detected: {", ".join(detected_names)}'})
                    maybe_alert(detected_names)
                
                # Encode frame
                ret, buffer = cv2.imencode('.jpg', annotated_frame)
                if ret:
                    latest_frame = buffer.tobytes()
                
                # Small delay to prevent CPU overload
                time.sleep(0.01)
            else:
                print("[WARN] Camera not available, stopping detection")
                break
                
        except Exception as e:
            print(f"[ERROR] Detection loop error: {e}")
            traceback.print_exc()
            break
    
    print("[INFO] Detection loop ended")

def stats_update_loop():
    """Emit stats updates via SocketIO every 1 second"""
    global detection_running, stats_dict
    
    while detection_running and not stop_event.is_set():
        try:
            with stats_lock:
                # Calculate uptime
                uptime = 0
                if stats_dict['start_time']:
                    uptime = int(time.time() - stats_dict['start_time'])
                
                socketio.emit('stats_update', {
                    'total_detections': stats_dict['total_detections'],
                    'suspicious_objects': stats_dict['suspicious_objects'],
                    'loitering_events': stats_dict['loitering_events'],
                    'fps': stats_dict['fps'],
                    'uptime': uptime
                })
            
            time.sleep(1)
        except Exception as e:
            print(f"[ERROR] Stats update error: {e}")
            break

# ==================== ROUTES ====================
@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/analytics')
def analytics():
    """Analytics dashboard page"""
    return render_template('analytics.html')

@app.route('/start_detection', methods=['POST'])
def start_detection():
    """Start camera detection"""
    global detection_running, cap, latest_frame, detection_thread, stats_thread, stats_dict, fps_deque
    
    if detection_running:
        return jsonify({"status": "error", "message": "Detection already running"}), 400

    # Try to open camera
    cap = None
    for i in range(5):
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"[INFO] Camera {i} opened successfully")
                    break
                else:
                    cap.release()
        except Exception as e:
            print(f"[ERROR] Camera {i} error: {e}")
            if cap:
                cap.release()

    if not cap or not cap.isOpened():
        return jsonify({"status": "error", "message": "Could not open webcam"}), 500

    # Reset state
    detection_running = True
    stop_event.clear()
    latest_frame = None
    fps_deque.clear()
    
    with stats_lock:
        stats_dict = {
            'total_detections': 0,
            'suspicious_objects': 0,
            'loitering_events': 0,
            'fps': 0.0,
            'start_time': time.time()
        }
    
    # Start threads
    detection_thread = threading.Thread(target=detection_loop, daemon=True)
    detection_thread.start()
    
    stats_thread = threading.Thread(target=stats_update_loop, daemon=True)
    stats_thread.start()
    
    socketio.emit('status_update', {'status': 'Camera Detection Started'})
    return jsonify({"status": "success", "message": "Camera Detection Started"})

@app.route('/upload_and_start', methods=['POST'])
def upload_and_start():
    """Upload video and start detection"""
    global detection_running, cap, latest_frame, uploaded_video_path, detection_thread, stats_thread, stats_dict, fps_deque
    
    if detection_running:
        return jsonify({"status": "error", "message": "Detection already running"}), 400

    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400

    # Save file
    os.makedirs('uploads', exist_ok=True)
    filepath = os.path.join('uploads', file.filename)
    file.save(filepath)
    uploaded_video_path = filepath

    # Open video
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return jsonify({"status": "error", "message": "Could not open video file"}), 500

    # Reset state
    detection_running = True
    stop_event.clear()
    latest_frame = None
    fps_deque.clear()
    
    with stats_lock:
        stats_dict = {
            'total_detections': 0,
            'suspicious_objects': 0,
            'loitering_events': 0,
            'fps': 0.0,
            'start_time': time.time()
        }
    
    # Start threads
    detection_thread = threading.Thread(target=detection_loop, daemon=True)
    detection_thread.start()
    
    stats_thread = threading.Thread(target=stats_update_loop, daemon=True)
    stats_thread.start()
    
    socketio.emit('status_update', {'status': f'Video Detection Started: {file.filename}'})
    return jsonify({"status": "success", "message": f"Video Detection Started: {file.filename}"})

@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    """Stop detection and cleanup resources"""
    global detection_running, cap, latest_frame, uploaded_video_path, detection_thread, stats_thread, fps_deque
    
    print("[INFO] Stopping detection...")
    
    # Signal threads to stop
    detection_running = False
    stop_event.set()
    
    # Wait for threads to finish (with timeout)
    if detection_thread and detection_thread.is_alive():
        detection_thread.join(timeout=2.0)
    if stats_thread and stats_thread.is_alive():
        stats_thread.join(timeout=2.0)
    
    # Release camera/video
    if cap:
        cap.release()
        cap = None
    
    # Clear frame
    latest_frame = None
    
    # Clear FPS tracking
    fps_deque.clear()
    
    # Delete uploaded video if exists
    if uploaded_video_path and os.path.exists(uploaded_video_path):
        try:
            os.remove(uploaded_video_path)
            print(f"[INFO] Deleted uploaded video: {uploaded_video_path}")
        except Exception as e:
            print(f"[WARN] Could not delete uploaded video: {e}")
        uploaded_video_path = None
    
    # Reset stats
    with stats_lock:
        stats_dict['fps'] = 0.0
    
    socketio.emit('status_update', {'status': 'Detection Stopped'})
    print("[INFO] Detection stopped successfully")
    
    return jsonify({"status": "success", "message": "Detection Stopped"})

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        global latest_frame, detection_running
        while True:
            if not detection_running:
                break
            if latest_frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
            time.sleep(0.033)  # ~30 FPS
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def api_stats():
    """Get current statistics"""
    with stats_lock:
        return jsonify(stats_dict)

@app.route('/api/analytics')
def api_analytics():
    """Get analytics data for charts"""
    data = get_analytics_data()
    return jsonify(data)

@app.route('/api/project-info')
def api_project_info():
    """Get project information"""
    return jsonify({
        'name': 'AI Theft Detection Surveillance System',
        'version': '2.0.0',
        'description': 'Advanced AI-powered surveillance system with GPU acceleration, real-time object detection, and intelligent alert management.',
        'technologies': [
            'Python 3.8+',
            'Flask',
            'YOLOv8',
            'OpenCV',
            'Flask-SocketIO',
            'SQLite',
            'Bootstrap 5',
            'Chart.js',
            'Twilio API'
        ],
        'system_requirements': {
            'python': '3.8 or higher',
            'gpu': 'NVIDIA GPU with CUDA (optional, for acceleration)',
            'ram': '8GB minimum, 16GB recommended',
            'storage': '2GB for model and dependencies'
        },
        'features': [
            {
                'icon': 'microchip',
                'title': 'GPU Acceleration',
                'description': 'CUDA-powered inference for 5-10x faster processing with YOLOv8 model.'
            },
            {
                'icon': 'eye',
                'title': 'Real-time Detection',
                'description': 'Detects suspicious objects, weapons, and loitering behavior in real-time.'
            },
            {
                'icon': 'bell',
                'title': 'Multi-channel Alerts',
                'description': 'WhatsApp notifications and instant alerts for security response.'
            },
            {
                'icon': 'chart-line',
                'title': 'Analytics Dashboard',
                'description': 'Comprehensive analytics with live charts and detection statistics.'
            }
        ]
    })

@app.route('/api/system-info')
def api_system_info():
    """Get system information"""
    gpu_available = False
    gpu_name = "N/A"
    
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except:
        pass
    
    return jsonify({
        'gpu_available': gpu_available,
        'gpu_name': gpu_name,
        'fps_target': '20-30 FPS (GPU) / 10-15 FPS (CPU)',
        'model_loaded': model is not None
    })

@app.route('/api/help')
def api_help():
    """Get help information"""
    return jsonify({
        'getting_started': [
            {
                'step': 1,
                'title': 'Choose Detection Source',
                'description': 'Click "Start Camera Detection" for live webcam monitoring or "Upload CCTV Video File" to analyze recorded footage.'
            },
            {
                'step': 2,
                'title': 'Monitor Detections',
                'description': 'Watch the video feed for real-time object detection. Green boxes indicate normal objects, red boxes indicate suspicious items.'
            },
            {
                'step': 3,
                'title': 'Review Statistics',
                'description': 'Check the statistics cards below the video for total detections, suspicious objects, and system uptime.'
            },
            {
                'step': 4,
                'title': 'View Analytics',
                'description': 'Click the Analytics link to view detailed charts and detection patterns over time.'
            },
            {
                'step': 5,
                'title': 'Stop Detection',
                'description': 'Click "Stop Detection" to end the surveillance session and free up system resources.'
            }
        ]
    })

# ==================== SOCKETIO EVENTS ====================
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('[INFO] Client connected')
    emit('log', {'message': 'Connected to surveillance system'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('[INFO] Client disconnected')

# ==================== MAIN ====================
if __name__ == '__main__':
    # Initialize database
    init_db()
    
    # Load model
    try:
        print(f"[INFO] Loading model from: {MODEL_PATH}")
        model = YOLO(MODEL_PATH)
        
        # Try to use CUDA if available
        try:
            import torch
            if torch.cuda.is_available():
                model.to("cuda")
                print("[INFO] Model moved to CUDA for faster inference")
            else:
                model.to("cpu")
                print("[INFO] Using CPU for inference")
        except:
            print("[INFO] Using CPU for inference")
        
        print("[INFO] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        model = None

    # Run app
    print("[INFO] Starting Flask-SocketIO server...")
    socketio.run(app, host=WEB_SETTINGS['HOST'], port=WEB_SETTINGS['PORT'], debug=WEB_SETTINGS['DEBUG'], allow_unsafe_werkzeug=True)
