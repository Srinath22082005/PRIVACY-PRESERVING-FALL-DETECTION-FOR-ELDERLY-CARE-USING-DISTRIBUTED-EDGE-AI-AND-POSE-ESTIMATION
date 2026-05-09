import cv2
import pandas as pd
import os
import sys
import numpy as np
import glob
from pathlib import Path

# Add parent dir for utils/config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import initialize_pose, extract_keypoints
from config import SEQUENCE_LENGTH, MOTION_THRESHOLD

def calculate_derived_features(landmarks, prev_features=None):
    """
    10 features:
    0. Aspect Ratio
    1. Vertical Velocity (nose)
    2. Tilt Angle 
    3. COG height
    4. Acceleration (nose)
    5. Motion Duration flag
    6. BB Area Change
    7. Head Drop Speed (=nose vel)
    8. Hip Drop Speed
    9. Posture Change Rate (tilt std proxy)
    """
    if not landmarks or len(landmarks.landmark) == 0:
        return [0.0]*10, None, None, {}

    # BB
    x_coords = [lm.x for lm in landmarks.landmark]
    y_coords = [lm.y for lm in landmarks.landmark]
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    height = max_y - min_y
    width = max_x - min_x
    bb_area = width * height if width > 0 else 0
    aspect_ratio = height / width if width > 0 else 0.0

    # Nose/Head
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
        tilt_delta = abs(0 - prev_tilt)  # current tilt delta

        if len(landmarks.landmark) > 24 and prev_features.get('lh_y') and prev_features.get('rh_y'):
            lh = landmarks.landmark[23]
            rh = landmarks.landmark[24]
            hip_y = (lh.y + rh.y) / 2
            prev_hip_y = (prev_features['lh_y'] + prev_features['rh_y']) / 2
            hip_vel = hip_y - prev_hip_y

    # Body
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
    head_drop = nose_vel  # negative is down
    posture_change = tilt_delta

    features = [aspect_ratio, nose_vel, tilt_angle, cog_height, nose_accel,
                motion_flag, bb_change, head_drop, hip_vel, posture_change]

    prev_dict = {
        'nose_y': nose_y, 'nose_vel': nose_vel, 'tilt_angle': tilt_angle,
        'bb_area': bb_area, 'lh_y': lh.y if len(landmarks.landmark)>23 else 0, 
        'rh_y': rh.y if len(landmarks.landmark)>24 else 0
    }

    return features, nose_y, nose_vel, prev_dict

def frames_to_sequences(frames_dir, label):
    """Process frame directory to sequences (match live detection)"""
    pose, _ = initialize_pose()
    frame_paths = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
    
    if not frame_paths:
        print(f"No frames in {frames_dir}")
        return []

    all_sequences = []
    prev_nose_y = None
    prev_velocity = None
    prev_features = {}
    frame_buffer = []
    
    print(f"Processing {len(frame_paths)} frames from {frames_dir}")

    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        
        kps = extract_keypoints(results.pose_landmarks if results.pose_landmarks else None)
        
        derived, ny, nv, prev_features = calculate_derived_features(
            results.pose_landmarks if results.pose_landmarks else None, 
            prev_features
        )
        prev_nose_y = ny
        prev_velocity = nv
        
        frame_data = kps + derived
        frame_buffer.append(frame_data)
        
        # Sliding window
        while len(frame_buffer) >= SEQUENCE_LENGTH:
            window = frame_buffer[:SEQUENCE_LENGTH]
            
            # Temporal features (match detect_fall.py indices)
            velocities = [fd[133] for fd in window]  # nose vel
            tilts = [fd[134] for fd in window]
            motions = [fd[137] for fd in window]
            bb_changes = [fd[138] for fd in window]
            hip_vels = [fd[140] for fd in window]
            accels = [fd[136] for fd in window]
            
            sequence_row = []
            for fd in window:
                sequence_row.extend(fd)
            
            sequence_row.extend([
                max(velocities),
                np.mean(tilts),
                np.sum(motions),
                np.mean(bb_changes),
                max(accels),
                np.std(hip_vels)
            ])
            sequence_row.append(label)
            
            all_sequences.append(sequence_row)
            frame_buffer = frame_buffer[1:]  # Overlap stride=1 for density

    return all_sequences

if __name__ == "__main__":
    from config import DATASET_PATH
    
    keypoints_dir = 'data/keypoints'
    os.makedirs(keypoints_dir, exist_ok=True)
    
    # Load existing or start new
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), DATASET_PATH)
    
    normal_frames = 'data/raw_frames/normal'
    fall_frames = 'data/raw_frames/fall'
    
    all_sequences = []
    
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        all_sequences = df.values.tolist()
        print(f"Loaded existing dataset: {len(all_sequences)} sequences")
    
    # Process new frames
    if os.path.exists(normal_frames):
        seqs = frames_to_sequences(normal_frames, 0)
        all_sequences.extend(seqs)
        print(f"Added {len(seqs)} normal sequences")
    
    if os.path.exists(fall_frames):
        seqs = frames_to_sequences(fall_frames, 1)
        all_sequences.extend(seqs)
        print(f"Added {len(seqs)} fall sequences")
    
    if all_sequences:
        # Columns match dataset.csv
        columns = []  # (SEQUENCE_LENGTH * 142 + 6 + 1)
        for i in range(SEQUENCE_LENGTH):
            columns.extend([f'frame_{i}_kp_{j//4}_{["x","y","z","v"][j%4]}' for j in range(132)])
            columns.extend([f'frame_{i}_{f}' for f in ['aspect_ratio','nose_vel','tilt_angle','cog_height','nose_accel','motion_flag','bb_change','head_drop','hip_vel','posture_change']])
        columns.extend(['max_vel','mean_tilt','sum_motion','mean_bb_change','max_accel','std_hip_vel','label'])
        
        df = pd.DataFrame(all_sequences, columns=columns)
        df.to_csv(dataset_path, index=False)
        print(f"Saved dataset: {len(all_sequences)} sequences to {dataset_path}")
        print(f"✅ Dataset updated: {dataset_path} ({len(df)} sequences)")
    else:
        print("No frames found. Run collection first.")

