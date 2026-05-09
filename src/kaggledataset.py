import cv2
import os
import pandas as pd

video_root = "dataset"
output_root = "data/raw_frames"
label_csv = "dataset/grid_3x3chutesort.csv"

TARGET_FALL = 1500
TARGET_NORMAL = 1500

fall_count = 0
normal_count = 0

labels = pd.read_csv(label_csv)

for index, row in labels.iterrows():
    chute = int(row['chute'])
    start = int(row['start'])
    end = int(row['end'])

    chute_folder = os.path.join(video_root, f"chute{chute}")

    if not os.path.exists(chute_folder):
        continue

    for video_file in os.listdir(chute_folder):
        if not video_file.endswith(".avi"):
            continue

        video_path = os.path.join(chute_folder, video_file)
        print("Processing:", video_path)

        cap = cv2.VideoCapture(video_path)
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_id % 5 == 0:
                # Correct fall labeling
                if start <= frame_id <= end:
                    label = "fall"
                else:
                    label = "normal"

                # Balance dataset
                if label == "fall" and fall_count >= TARGET_FALL:
                    frame_id += 1
                    continue

                if label == "normal" and normal_count >= TARGET_NORMAL:
                    frame_id += 1
                    continue

                save_dir = os.path.join(output_root, label)
                os.makedirs(save_dir, exist_ok=True)

                filename = f"{label}_chute{chute}_{video_file}_{frame_id}.jpg"
                cv2.imwrite(os.path.join(save_dir, filename), frame)

                if label == "fall":
                    fall_count += 1
                else:
                    normal_count += 1

                print(f"Fall: {fall_count} | Normal: {normal_count}")

                if fall_count >= TARGET_FALL and normal_count >= TARGET_NORMAL:
                    print("Target reached. Stopping extraction.")
                    cap.release()
                    exit()

            frame_id += 1

        cap.release()

print("Frame extraction completed!")