#!/usr/bin/env python3
"""
Fixed detect.py — includes debug logs, robust Twilio handling, and corrected suspicious-label logic.

Usage examples:
  python detect.py --mode webcam --model best.onnx --use_cuda --debug
  python detect.py --mode video --source "SCVD/SCVD_converted/Test/Violence/t_v001_converted.avi" --model best.onnx --debug
  python detect.py --force_alert   # send a test WhatsApp and exit
"""

from ultralytics import YOLO
import cv2
import argparse
import os
import time
import platform
from collections import defaultdict
import threading
import os as _os
import traceback
from config_final import TWILIO_SETTINGS, DETECTION_SETTINGS, MODEL_SETTINGS, VIDEO_SETTINGS

# Twilio import
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except Exception:
    TWILIO_AVAILABLE = False

# ----------------------------
# ARGPARSE
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, default=None, help="webcam | image | video")
parser.add_argument("--source", type=str, default=None, help="image or video path (ignored for webcam)")
parser.add_argument("--conf", type=float, default=DETECTION_SETTINGS['CONFIDENCE_THRESHOLD'], help="confidence threshold")
parser.add_argument("--model", type=str, default=MODEL_SETTINGS['MODEL_SIZE'], help="model path (.pt or .onnx)")
parser.add_argument("--width", type=int, default=VIDEO_SETTINGS['FRAME_WIDTH'], help="resize width for inference (lower = faster)")
parser.add_argument("--height", type=int, default=VIDEO_SETTINGS['FRAME_HEIGHT'], help="resize height for inference (lower = faster)")
parser.add_argument("--alert_cooldown_s", type=int, default=DETECTION_SETTINGS['ALERT_COOLDOWN'], help="cooldown seconds between repeated alerts per label")
parser.add_argument("--use_cuda", action="store_true", help="force using CUDA (if available)")
parser.add_argument("--debug", action="store_true", help="enable debug printing")
parser.add_argument("--force_alert", action="store_true", help="send a single test WhatsApp alert and exit (for debugging)")
args = parser.parse_args()

# ----------------------------
# TWILIO / WhatsApp settings
# ----------------------------
TWILIO_ACCOUNT_SID = _os.getenv("TWILIO_ACCOUNT_SID", TWILIO_SETTINGS['ACCOUNT_SID'])
TWILIO_AUTH_TOKEN = _os.getenv("TWILIO_AUTH_TOKEN", TWILIO_SETTINGS['AUTH_TOKEN'])
TWILIO_FROM = _os.getenv("TWILIO_FROM", TWILIO_SETTINGS['WHATSAPP_NUMBER'])
TWILIO_TO = _os.getenv("TWILIO_TO", TWILIO_SETTINGS['RECEIVER_WHATSAPP_NUMBER'])

if args.debug:
    print("[DEBUG] Twilio available:", TWILIO_AVAILABLE)
    print("[DEBUG] TWILIO_FROM:", TWILIO_FROM, "TWILIO_TO:", TWILIO_TO)

def send_whatsapp_alert_async(text):
    """Send WhatsApp message in a background thread (non-blocking) with detailed error logging."""
    if not TWILIO_AVAILABLE:
        print("[ALERT] Twilio library not installed. Cannot send WhatsApp message.")
        return False

    def _send():
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            msg = client.messages.create(from_=TWILIO_FROM, body=text, to=TWILIO_TO)
            print("[ALERT] WhatsApp sent, sid:", getattr(msg, "sid", None))
        except Exception:
            print("[ALERT ERROR] Failed to send WhatsApp. Traceback:")
            traceback.print_exc()

    t = threading.Thread(target=_send, daemon=True)
    t.start()
    return True

# If user requested a forced test alert, send and exit early
if args.force_alert:
    print("[INFO] Sending forced test WhatsApp alert...")
    send_whatsapp_alert_async("TEST ALERT from detect.py (force_alert). If you receive this, Twilio is configured correctly.")
    # give a moment for thread to send
    time.sleep(2)
    print("[INFO] Exiting after forced alert.")
    exit(0)

# ----------------------------
# LOAD MODEL
# ----------------------------
MODEL_PATH = args.model
print(f"[INFO] Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# Try to use CUDA if available and requested
try:
    if args.use_cuda:
        model.to("cuda")
        print("[INFO] Model moved to CUDA (requested).")
    else:
        try:
            model.to("cuda")
            print("[INFO] CUDA available and model moved to CUDA for faster inference.")
        except Exception:
            model.to("cpu")
            print("[INFO] Using CPU for inference.")
except Exception as e:
    print("[WARN] Could not set device for model:", e)
    try:
        model.to("cpu")
    except Exception:
        pass

# ----------------------------
# CLASS NAMES & DISPLAY MAP
# ----------------------------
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

# Attempt to override model names if supported (harmless if fails)
try:
    if hasattr(model, "model") and hasattr(model.model, "names"):
        model.model.names = CLASS_NAMES
        if args.debug:
            print("[DEBUG] Overrode model.model.names with custom CLASS_NAMES")
except Exception:
    if args.debug:
        print("[DEBUG] Could not override model.model.names (ONNX or other format).")

DISPLAY_MAP = {
    "gun": "SUSPICIOUS ACTIVITY",
    "knife": "SUSPICIOUS ACTIVITY",
    "face hiding": "SUSPICIOUS PERSON"
}

# Build a set of suspicious labels that includes raw + mapped + lowercase variants for fast checks
SUSPICIOUS_RAW = {"gun", "knife", "face hiding"}
SUSPICIOUS_MAPPED = set(DISPLAY_MAP.values())
SUSPICIOUS_LABELS_NORMALIZED = set([s.lower() for s in SUSPICIOUS_RAW]) | set([s.lower() for s in SUSPICIOUS_MAPPED])
# Also check substrings
SUSPICIOUS_SUBSTRINGS = ["suspicious", "danger", "mask", "masked"]

if args.debug:
    print("[DEBUG] Suspicious labels (normalized):", SUSPICIOUS_LABELS_NORMALIZED)
    print("[DEBUG] Suspicious substrings:", SUSPICIOUS_SUBSTRINGS)

# ----------------------------
# Helper functions
# ----------------------------
def safe_cls_value(box):
    """Return integer class id from box.cls regardless of type."""
    try:
        if hasattr(box.cls, "item"):
            return int(box.cls.item())
        # box.cls may be numpy array or list
        val = box.cls[0] if isinstance(box.cls, (list, tuple)) else box.cls
        return int(val)
    except Exception:
        # fallback
        try:
            return int(box.cls)
        except Exception:
            return None

def safe_conf_value(box):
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

def apply_custom_labels(results):
    """Apply the display label remapping on results (Ultralytics results)."""
    for r in results:
        for box in r.boxes:
            try:
                cls_id = safe_cls_value(box)
                if cls_id is None:
                    continue
                orig_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                # override the result name mapping if supported
                if hasattr(r, "names") and isinstance(r.names, dict):
                    if orig_name in DISPLAY_MAP:
                        r.names[cls_id] = DISPLAY_MAP[orig_name]
                    else:
                        r.names[cls_id] = orig_name
            except Exception:
                continue

# ----------------------------
# ALERTING LOGIC
# ----------------------------
last_alert_time = defaultdict(lambda: 0.0)

def is_label_suspicious(label):
    """Return True if label (any form) is suspicious."""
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
    """Send WhatsApp alert (non-blocking) when suspicious labels detected and cooldown passed."""
    now = time.time()
    triggered = False
    for name in detected_names:
        if name is None:
            continue
        # name here is display name (e.g. 'WEAPON' or 'gun')
        normalized = name.lower()
        if is_label_suspicious(name):
            key = normalized  # use normalized label as key for cooldown
            last = last_alert_time.get(key, 0.0)
            if now - last > args.alert_cooldown_s:
                last_alert_time[key] = now
                text = f"ALERT: Suspicious object/person detected: {name}. Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                print("[ALERT] Triggering WhatsApp alert:", text)
                try:
                    send_whatsapp_alert_async(text)
                except Exception:
                    print("[ALERT ERROR] Exception while calling send_whatsapp_alert_async:")
                    traceback.print_exc()
                triggered = True
            else:
                if args.debug:
                    print(f"[DEBUG] Alert for '{name}' suppressed by cooldown ({now-last:.1f}s elapsed).")
    return triggered

# ----------------------------
# FRAME PROCESSING
# ----------------------------
def detect_frame(frame):
    """
    Run model on a single BGR frame (numpy array).
    Returns (annotated_frame, detected_names_set).
    """
    frame_resized = cv2.resize(frame, (args.width, args.height))
    results = model(frame_resized, conf=args.conf)
    # Apply mapping for display
    apply_custom_labels(results)

    detected_names = set()
    for r in results:
        try:
            for box in r.boxes:
                cls_id = safe_cls_value(box)
                if cls_id is None:
                    continue
                # get class name from CLASS_NAMES if exists, otherwise try model names
                name = CLASS_NAMES.get(cls_id, None)
                if name is None:
                    # try to read from model if available
                    try:
                        if hasattr(model, "model") and hasattr(model.model, "names"):
                            name = model.model.names.get(cls_id, f"class_{cls_id}")
                        else:
                            # some formats (results.names) may exist
                            name = r.names.get(cls_id, f"class_{cls_id}") if hasattr(r, "names") else f"class_{cls_id}"
                    except Exception:
                        name = f"class_{cls_id}"

                # map for display
                display_name = DISPLAY_MAP.get(name, name)
                detected_names.add(display_name)
                if args.debug:
                    conf = safe_conf_value(box)
                    print(f"[DEBUG] Detected: cls_id={cls_id}, name='{name}', display='{display_name}', conf={conf:.3f}")
        except Exception:
            if args.debug:
                print("[DEBUG] Exception iterating boxes:")
                traceback.print_exc()
            continue

    # Annotated image
    try:
        annotated = results[0].plot()
    except Exception:
        annotated = frame_resized

    return annotated, detected_names

# ----------------------------
# RUN MODES
# ----------------------------
def run_webcam():
    cap = cv2.VideoCapture(0)
    print("🎥 Webcam started. Press 'Q' to quit.")
    time.sleep(0.5)
    fps_smooth = 0.0
    alpha = 0.9
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Webcam frame not read.")
            break
        annotated, detected = detect_frame(frame)
        if args.debug:
            print("[DEBUG] Frame detected names:", detected)
        maybe_alert(detected)
        t1 = time.time()
        frame_time = t1 - t0
        fps = 1.0 / frame_time if frame_time > 0 else 0.0
        fps_smooth = fps_smooth * alpha + fps * (1.0 - alpha)
        cv2.putText(annotated, f"FPS: {fps_smooth:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("YOLO Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def run_on_image(path):
    if not os.path.exists(path):
        print("❌ Image not found:", path)
        return
    print("🖼 Running on Image:", path)
    img = cv2.imread(path)
    annotated, detected = detect_frame(img)
    if args.debug:
        print("[DEBUG] Detected:", detected)
    maybe_alert(detected)
    cv2.imshow("YOLO Image Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_on_video(path):
    if not os.path.exists(path):
        print("❌ Video not found:", path)
        return
    print("🎞 Running video detection... Press Q to stop.")
    cap = cv2.VideoCapture(path)
    fps_smooth = 0.0
    alpha = 0.9
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        annotated, detected = detect_frame(frame)
        if args.debug:
            print("[DEBUG] Detected:", detected)
        maybe_alert(detected)
        t1 = time.time()
        frame_time = t1 - t0
        fps = 1.0 / frame_time if frame_time > 0 else 0.0
        fps_smooth = fps_smooth * alpha + fps * (1.0 - alpha)
        cv2.putText(annotated, f"FPS: {fps_smooth:.1f}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("YOLO Video Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

# ----------------------------
# ENTRY
# ----------------------------
if args.mode is None:
    print("[INFO] No mode specified. Use --mode webcam|image|video or use --force_alert. Exiting.")
    exit(0)

if args.mode == "webcam":
    run_webcam()
elif args.mode == "image":
    if not args.source:
        print("❌ For image mode you must pass --source <image_path>")
    else:
        run_on_image(args.source)
elif args.mode == "video":
    if not args.source:
        print("❌ For video mode you must pass --source <video_path>")
    else:
        run_on_video(args.source)
else:
    print("❌ Invalid mode. Use: webcam | image | video")
