import pandas as pd
import numpy as np
import os
import random
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATASET_PATH

# SEQUENCE_LENGTH should match extract_keypoints.py
SEQUENCE_LENGTH = 25


# 🔥 NEW: Noise function
def add_noise(value, std=0.02):
    return value + np.random.normal(0, std)


def augment_sequence(sequence_row, augmentation_type):
    """
    Apply augmentation to a sequence row.
    sequence_row: list of 1376 values, last is label
    """
    frame_size = 132 + 10  # keypoints + derived
    frames = []

    for i in range(SEQUENCE_LENGTH):
        start = i * frame_size
        frames.append(sequence_row[start:start + frame_size])

    augmented_frames = []
    for frame in frames:
        augmented_frames.append(augment_frame(frame, augmentation_type))

    # Flatten frames
    sequence_row_aug = []
    for af in augmented_frames:
        sequence_row_aug.extend(af)

    # Recompute temporal features
    velocities = [af[133] for af in augmented_frames]
    tilts = [af[134] for af in augmented_frames]
    motions = [af[137] for af in augmented_frames]
    bb_changes = [af[138] for af in augmented_frames]
    accels = [af[136] for af in augmented_frames]
    hip_vels = [af[140] for af in augmented_frames]

    sequence_row_aug.extend([
        max(velocities),
        np.mean(tilts),
        np.sum(motions),
        np.mean(bb_changes),
        max(accels),
        np.std(hip_vels)
    ])
    sequence_row_aug.append(sequence_row[-1])  # label

    return sequence_row_aug


def augment_frame(frame, augmentation_type):
    """
    Augment a single frame with noise + posture simulation
    """
    keypoints = frame[:132]   # 33 × (x,y,z,v)
    derived = frame[132:142]  # 10 derived features

    new_keypoints = []

    for i in range(0, 132, 4):
        x, y, z, v = keypoints[i:i+4]

        # 🔥 ADD NOISE (THIS WAS YOUR CONFUSION POINT)
        x = add_noise(x)
        y = add_noise(y)
        z = add_noise(z)

        if augmentation_type == 'sitting' and i >= 23 * 4:
            y = min(1.0, y + 0.2)

        elif augmentation_type == 'sleeping':
            y = 0.8  # lying down

        new_keypoints.extend([x, y, z, v])

    # Modify derived features
    if augmentation_type == 'sitting':
        derived[2] = min(90, derived[2] + 20)   # tilt
        derived[3] = max(0, derived[3] - 0.1)   # cog height
        derived[1] *= 0.5                       # velocity

    elif augmentation_type == 'sleeping':
        derived[2] = 80     # horizontal tilt
        derived[3] = 0.2    # low cog
        derived[1] = 0.0    # no velocity
        derived[0] = 0.5    # wide aspect ratio

    return new_keypoints + derived


def main():
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), DATASET_PATH)
    
    if not os.path.exists(dataset_path):
        print("Dataset not found. Run extract_keypoints.py first.")
        return

    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} sequences. Normal: {len(df[df['label']==0])}, Fall: {len(df[df['label']==1])}")

    if len(df[df['label']==1]) == 0:
        print("⚠️ No fall data. Run collection first.")
        return
        
    normal_sequences = df[df['label'] == 0].values.tolist()
    augmented_sequences = []

    # Sitting augmentation (normal → edge cases)
    n_sit = min(100, len(normal_sequences) // 2)
    for seq in random.sample(normal_sequences, n_sit):
        augmented_sequences.append(augment_sequence(seq, 'sitting'))

    # Sleeping augmentation
    n_sleep = min(100, len(normal_sequences) // 2)
    for seq in random.sample(normal_sequences, n_sleep):
        augmented_sequences.append(augment_sequence(seq, 'sleeping'))

    aug_df = pd.DataFrame(augmented_sequences, columns=df.columns)
    combined_df = pd.concat([df, aug_df], ignore_index=True)
    combined_df.to_csv(dataset_path, index=False)

    print(f"✅ Added {len(aug_df)} augmented sequences (sitting:{n_sit}, sleeping:{n_sleep})")
    print(f"New total: {len(combined_df)} sequences")


if __name__ == "__main__":
    main()
