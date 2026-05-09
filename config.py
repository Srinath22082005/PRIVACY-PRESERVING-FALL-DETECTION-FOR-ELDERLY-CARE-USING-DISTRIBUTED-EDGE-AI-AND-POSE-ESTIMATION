# Configuration for Fall Detection Project

# Sequence length for model input
SEQUENCE_LENGTH = 25

# Dataset path
DATASET_PATH = 'data/keypoints/dataset.csv'

# Model path
MODEL_PATH = 'data/models/fall_detector.joblib'

# ESP32 stream URL
ESP32_STREAM_URL = "http://10.93.194.200/stream"
ESP32_SNAPSHOT_URL = ESP32_STREAM_URL.replace('/stream', '/shot.jpg')
ESP32_FRAME_TIMEOUT = 3.0  # seconds to wait for a valid MJPEG frame
ESP32_SNAPSHOT_TIMEOUT = 5.0
ESP32_RECONNECT_DELAY = 2.0
MIN_DERIVED_DT = 0.05  # minimum time delta for pose velocity calculations
MAX_MISSING_POSES = 6  # clear buffers after repeated missing pose detections

# Motion threshold for fall detection
MOTION_THRESHOLD = 0.01

# Smoothing window for predictions
SMOOTHING_WINDOW = 5

# Fall confidence threshold
FALL_CONFIDENCE_THRESHOLD = 0.8

# Impact thresholds for physics confirmation
IMPACT_VELOCITY_THRESHOLD = 0.1
IMPACT_ACCEL_THRESHOLD = 0.05

# Alert settings
ALARM_SOUND_PATH = 'alarm.wav'
ESCALATION_TIME = 10  # seconds to SMS
CALL_DELAY = 30  # seconds to call

# Alert cooldown
ALERT_COOLDOWN = 5  # seconds

# Performance tuning to reduce device heat
PROCESS_EVERY_N_FRAMES = 2  # process only every Nth frame
IDLE_SLEEP = 0.05  # seconds to sleep between loop iterations
FRAME_WIDTH = 320
FRAME_HEIGHT = 240