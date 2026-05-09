import cv2
import numpy as np
import time
import joblib
from collections import deque
import threading
import sys
import os

# ===== PATH FIX =====
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ===== IMPORTS =====
from utils import initialize_pose, extract_keypoints
from config import *
from extract_keypoints import calculate_derived_features
from alert_manager import AlertManager

# ===== LOAD MODEL =====
model = joblib.load(MODEL_PATH)
print("✅ Model Loaded")
print("Expected input shape:", model.n_features_in_)

# ===== INIT =====
pose, mp_pose = initialize_pose()
alert_manager = AlertManager()

frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_buffer = deque(maxlen=5)
prev_features = {}

# ===== STATE MACHINE =====
state = "NORMAL"
fall_start_time = None
recovery_start_time = None

# ===== MODE =====
USE_ESP32 = True

# 🔥 DYNAMIC SETTINGS BASED ON CAMERA SOURCE
if USE_ESP32:
    print("🔌 ESP32 Mode: Optimizing for network stream...")
    CONF_THRESHOLD = 0.60        # Lowered (was 0.7)
    VEL_THRESHOLD = 0.015        # Lowered (was 0.03)
    ACC_THRESHOLD = 0.010        # Lowered (was 0.02)
    FALL_CONFIRM_TIME = 2.0      # Faster confirmation (was 3)
    RECOVERY_CONFIRM_TIME = 4.0  # Faster recovery (was 5)
    RESIZE_DIM = (480, 360)      # Smaller = faster WiFi transfer
else:
    print("📹 Webcam Mode: Standard settings...")
    CONF_THRESHOLD = 0.70
    VEL_THRESHOLD = 0.03
    ACC_THRESHOLD = 0.02
    FALL_CONFIRM_TIME = 3.0
    RECOVERY_CONFIRM_TIME = 5.0
    RESIZE_DIM = (640, 480)

# ===== CAMERA SETUP =====
if USE_ESP32:
    cap = cv2.VideoCapture("http://10.93.194.200/stream")
    if not cap.isOpened():
        print("❌ Failed to connect to ESP32 stream")
        exit()
    print("✅ ESP32 Stream Connected")
else:
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Prevents massive network lag buildup

# 🔥 FIX 1: THREADED FRAME CAPTURE (Solves ESP32 Lag completely)
latest_frame = None
lock = threading.Lock()
running = True

def capture_thread():
    global latest_frame
    while running:
        ret, frame = cap.read()
        if ret:
            with lock:
                latest_frame = frame
        else:
            time.sleep(0.01) # Prevent CPU spike if stream drops

threading.Thread(target=capture_thread, daemon=True).start()

# Wait for first frame
print("⏳ Waiting for stream...")
while latest_frame is None:
    time.sleep(0.1)
print("✅ Receiving frames!\n")

# ===== MAIN LOOP =====
while running:

    # 🔥 FIX 2: Get frame WITHOUT blocking the main loop
    with lock:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()

    # ===== RESIZE =====
    frame = cv2.resize(frame, RESIZE_DIM)

    # 🔥 FIX 3: REMOVED frame_count % 2 skip! 
    # (You need every frame you can get from ESP32 to fill the 25-frame buffer fast)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        continue

    keypoints = extract_keypoints(results.pose_landmarks)
    derived, _, _, prev_features = calculate_derived_features(
        results.pose_landmarks, prev_features
    )

    frame_features = keypoints + derived
    frame_buffer.append(frame_features)

    if len(frame_buffer) < SEQUENCE_LENGTH:
        continue

    # ===== BUILD INPUT =====
    row = []
    for f in frame_buffer:
        row.extend(f)

    velocities = [fd[133] for fd in frame_buffer]
    tilts = [fd[134] for fd in frame_buffer]
    motions = [fd[137] for fd in frame_buffer]
    bb_changes = [fd[138] for fd in frame_buffer]
    hip_vels = [fd[140] for fd in frame_buffer]
    accels = [fd[136] for fd in frame_buffer]

    row.extend([
        max(velocities),
        np.mean(tilts),
        np.sum(motions),
        np.mean(bb_changes),
        max(accels),
        np.std(hip_vels)
    ])

    if len(row) != model.n_features_in_:
        continue

    # ===== PREDICTION =====
    proba = model.predict_proba([row])[0]
    pred = np.argmax(proba)
    conf = np.max(proba)

    prediction_buffer.append(pred)
    smoothed_pred = round(np.mean(prediction_buffer))

    print(f"Prediction: {smoothed_pred}, Confidence: {conf:.2f}")

    now = time.time()

    # 🔥 FIX 4: USE DYNAMIC THRESHOLDS
    motion_strong = (
        max(velocities) > VEL_THRESHOLD and
        max(accels) > ACC_THRESHOLD
    )

    # ===== STATE MACHINE =====
    if state == "NORMAL":
        if smoothed_pred == 1 and conf > CONF_THRESHOLD and motion_strong:
            state = "FALLING"
            fall_start_time = now
            print("🔴 FALL DETECTED")

    elif state == "FALLING":
        if smoothed_pred == 1:
            if now - fall_start_time > FALL_CONFIRM_TIME:
                state = "FALLEN"
                print("🚨 FALL CONFIRMED")
                alert_manager.send_alert_fall()
        else:
            state = "NORMAL"

    elif state == "FALLEN":
        if smoothed_pred == 0:
            state = "RECOVERING"
            recovery_start_time = now
            print("🟡 RECOVERING")

    elif state == "RECOVERING":
        if smoothed_pred == 0:
            if now - recovery_start_time > RECOVERY_CONFIRM_TIME:
                state = "NORMAL"
                print("✅ RECOVERY CONFIRMED")
                alert_manager.send_alert_recovery()
        else:
            state = "FALLEN"

    # ===== DISPLAY =====
    colors = {
        "NORMAL": (0,255,0),
        "FALLING": (0,165,255),
        "FALLEN": (0,0,255),
        "RECOVERING": (255,255,0)
    }

    cv2.putText(frame, f"{state} ({conf:.2f})", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, colors[state], 2)

    cv2.imshow("Fall Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ===== CLEANUP =====
running = False
cap.release()
cv2.destroyAllWindows()