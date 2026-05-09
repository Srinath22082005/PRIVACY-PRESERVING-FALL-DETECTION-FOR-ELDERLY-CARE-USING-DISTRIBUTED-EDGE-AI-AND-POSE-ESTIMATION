import cv2
import numpy as np
import time
import joblib
from collections import deque
import threading
import sys
import os
import signal

# ===== FORCE CPU ONLY (CRITICAL FOR RASPBERRY PI) =====
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Hides TF warnings to save CPU

# ==========================================
# 1. CONFIGURATION
# ==========================================
SEQUENCE_LENGTH = 25
MOTION_THRESHOLD = 0.01

# Look for model.pkl in the same folder as this script
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")

# ESP32 Settings
ESP32_URL = "http://10.93.194.200/stream"

# Raspberry Pi Optimized Settings
CONF_THRESHOLD = 0.60        
VEL_THRESHOLD = 0.015        
ACC_THRESHOLD = 0.010        
FALL_CONFIRM_TIME = 2.0      
RECOVERY_CONFIRM_TIME = 4.0  
RESIZE_DIM = (320, 240)      # Low res saves Pi CPU

# ==========================================
# 2. ALERT MANAGER (Twilio)
# ==========================================
class AlertManager:
    def __init__(self):
        self.twilio_client = None
        # Using environment variables with dummy fallback values for safe public sharing
        TWILIO_ACCOUNT_SID = os.getenv("TWILIO_SID", "ACXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
        TWILIO_AUTH_TOKEN = os.getenv("TWILIO_TOKEN", "your_auth_token_here")
        TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE", "+12025550123")
        
        CARETAKER_NUMBERS = [
            n.strip() for n in [
                os.getenv("TWILIO_CARETAKER1", "+10000000000")  # Dummy caretaker number
                # os.getenv("TWILIO_CARETAKER2", "+10000000001"),
                # os.getenv("TWILIO_CARETAKER3", "+10000000002")
            ] if n and n.strip()
        ]
        self.caretaker_numbers = CARETAKER_NUMBERS

        try:
            from twilio.rest import Client
            self.twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            print("✅ Twilio enabled")
        except Exception:
            print("⚠️ Twilio import failed - SMS alerts may not work")

    def _send_message(self, body, number):
        if not self.twilio_client: return False
        try:
            self.twilio_client.messages.create(body=body, from_=TWILIO_PHONE_NUMBER, to=number)
            print(f"✅ SMS sent to {number}")
            return True
        except Exception as e:
            print(f"❌ SMS failed to {number}: {e}")
            return False

    def send_alert_fall(self):
        msg = "⚠️ ALERT: Person has fallen. Please check immediately."
        for num in self.caretaker_numbers: self._send_message(msg, num)

    def send_alert_recovery(self):
        msg = "✅ UPDATE: Person has recovered and is now normal. All is well."
        for num in self.caretaker_numbers: self._send_message(msg, num)

# ==========================================
# 3. POSE & FEATURE EXTRACTION FUNCTIONS
# ==========================================
def initialize_pose():
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    # model_complexity=0 is fastest, essential for Raspberry Pi
    pose = mp_pose.Pose(
        static_image_mode=False, 
        model_complexity=0, 
        smooth_landmarks=True,
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5
    )
    return pose, mp_pose

def extract_keypoints(landmarks):
    if not landmarks: return []
    keypoints = []
    for lm in landmarks.landmark:
        keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
    return keypoints

def calculate_derived_features(landmarks, prev_features=None):
    if not landmarks or len(landmarks.landmark) == 0:
        return [0.0]*10, None, None, {}

    x_coords = [lm.x for lm in landmarks.landmark]
    y_coords = [lm.y for lm in landmarks.landmark]
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    height = max_y - min_y
    width = max_x - min_x
    bb_area = width * height if width > 0 else 0
    aspect_ratio = height / width if width > 0 else 0.0

    nose = landmarks.landmark[0]
    nose_y = nose.y
    nose_vel = 0.0
    nose_accel = 0.0
    bb_change = 0.0
    hip_vel = 0.0
    tilt_delta = 0.0

    if prev_features:
        nose_vel = nose_y - prev_features.get('nose_y', nose_y)
        nose_accel = nose_vel - prev_features.get('nose_vel', 0.0)
        prev_bb = prev_features.get('bb_area', 0)
        if prev_bb > 0:
            bb_change = abs(bb_area - prev_bb) / prev_bb
        prev_tilt = prev_features.get('tilt_angle', 0)
        tilt_delta = abs(0 - prev_tilt)

        if len(landmarks.landmark) > 24 and prev_features.get('lh_y') and prev_features.get('rh_y'):
            lh = landmarks.landmark[23]
            rh = landmarks.landmark[24]
            hip_y = (lh.y + rh.y) / 2
            prev_hip_y = (prev_features['lh_y'] + prev_features['rh_y']) / 2
            hip_vel = hip_y - prev_hip_y

    tilt_angle = 0.0
    cog_height = nose_y
    if len(landmarks.landmark) > 24:
        ls, rs = landmarks.landmark[11], landmarks.landmark[12]
        lh, rh = landmarks.landmark[23], landmarks.landmark[24]
        shoulder_y = (ls.y + rs.y) / 2
        hip_y = (lh.y + rh.y) / 2
        cog_height = 1.0 - (shoulder_y + hip_y) / 2
        dy = hip_y - shoulder_y
        dx = ((lh.x + rh.x)/2 - (ls.x + rs.x)/2)
        tilt_angle = np.degrees(np.arctan2(dy, dx)) if dx != 0 else 0.0

    motion_flag = 1.0 if abs(nose_vel) > MOTION_THRESHOLD else 0.0
    head_drop = nose_vel
    posture_change = tilt_delta

    features = [aspect_ratio, nose_vel, tilt_angle, cog_height, nose_accel,
                motion_flag, bb_change, head_drop, hip_vel, posture_change]

    prev_dict = {
        'nose_y': nose_y, 'nose_vel': nose_vel, 'tilt_angle': tilt_angle,
        'bb_area': bb_area, 'lh_y': lh.y if len(landmarks.landmark)>23 else 0, 
        'rh_y': rh.y if len(landmarks.landmark)>24 else 0
    }
    return features, nose_y, nose_vel, prev_dict

# ==========================================
# 4. GRACEFUL EXIT HANDLER
# ==========================================
running = True
def signal_handler(sig, frame):
    global running
    print("\n🛑 Stopping gracefully...")
    running = False

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# ==========================================
# 5. INITIALIZATION
# ==========================================
if not os.path.exists(MODEL_PATH):
    print(f"❌ FATAL: Model not found at {MODEL_PATH}")
    print("Please put 'model.pkl' in the same folder as this script!")
    sys.exit(1)

model = joblib.load(MODEL_PATH)
print("✅ Model Loaded")
print(f"Expected input shape: {model.n_features_in_}")

pose, mp_pose = initialize_pose()
alert_manager = AlertManager()

frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_buffer = deque(maxlen=5)
prev_features = {}

state = "NORMAL"
fall_start_time = None
recovery_start_time = None

# ==========================================
# 6. ESP32 THREADED CAMERA CAPTURE
# ==========================================
print(f"🔌 Connecting to ESP32: {ESP32_URL}...")
cap = cv2.VideoCapture(ESP32_URL)

if not cap.isOpened():
    print("❌ Failed to connect to ESP32 stream")
    sys.exit(1)
    
print("✅ ESP32 Stream Connected")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

latest_frame = None
lock = threading.Lock()

def capture_thread():
    global latest_frame
    while running:
        ret, frame = cap.read()
        if ret:
            with lock:
                latest_frame = frame
        else:
            time.sleep(0.01)

threading.Thread(target=capture_thread, daemon=True).start()

print("⏳ Waiting for first frame...")
while latest_frame is None and running:
    time.sleep(0.1)
    
if not running: sys.exit(0)
print("✅ Receiving frames! Starting detection loop...\n")

# ==========================================
# 7. MAIN DETECTION LOOP
# ==========================================
fps_time = time.time()
frame_count = 0

try:
    while running:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        frame = cv2.resize(frame, RESIZE_DIM)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if not results.pose_landmarks:
            continue

        keypoints = extract_keypoints(results.pose_landmarks)
        derived, _, _, prev_features = calculate_derived_features(results.pose_landmarks, prev_features)

        frame_features = keypoints + derived
        frame_buffer.append(frame_features)

        if len(frame_buffer) < SEQUENCE_LENGTH:
            continue

        # ===== BUILD INPUT ROW =====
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
            max(velocities), np.mean(tilts), np.sum(motions),
            np.mean(bb_changes), max(accels), np.std(hip_vels)
        ])

        if len(row) != model.n_features_in_:
            continue

        # ===== PREDICTION =====
        proba = model.predict_proba([row])[0]
        pred = np.argmax(proba)
        conf = np.max(proba)

        prediction_buffer.append(pred)
        smoothed_pred = round(np.mean(prediction_buffer))

        now = time.time()
        motion_strong = (max(velocities) > VEL_THRESHOLD and max(accels) > ACC_THRESHOLD)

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

        # ===== PRINT STATUS EVERY 5 SECONDS (No GUI to save CPU) =====
        frame_count += 1
        if now - fps_time >= 5.0:
            fps = frame_count / (now - fps_time)
            print(f"📊 Pi Status: {fps:.1f} FPS | State: {state} | Conf: {conf:.2f}")
            frame_count = 0
            fps_time = now

except Exception as e:
    print(f"❌ Error occurred: {e}")

# ===== CLEANUP =====
running = False
cap.release()
print("👋 Exited cleanly")