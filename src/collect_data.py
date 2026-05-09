# //Normal Activities

# Record at least:

# Walking
# Standing
# Sitting on chair
# Sitting on floor
# Sleeping
# Picking object
# Turning
# Slow lying down (important)
# Getting up from bed
# Fall Activities

# Record:

# Forward fall
# Backward fall
# Side fall (left)
# Side fall (right)
# Fall from chair
# Sudden collapse (like fainting)

import cv2
import os
import time
import requests
import numpy as np
import glob

ESP32_STREAM_URL = "http://10.93.194.200/stream"

RESOLUTION = (640, 480)
BLUR_THRESHOLD = 15   # Reduced


def record_data(label, duration=10):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(script_dir, "..", "data", "raw_frames", label)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n📸 Recording '{label}' for {duration} seconds and saving every ESP32 stream frame")

    try:
        response = requests.get(ESP32_STREAM_URL, stream=True, timeout=10)
    except Exception as e:
        print("❌ Cannot connect to ESP32:", e)
        return

    buffer = b''
    start_time = time.time()
    frame_id = len(glob.glob(os.path.join(save_dir, "*.jpg")))
    frame_count = 0
    stop = False

    for chunk in response.iter_content(chunk_size=4096):
        buffer += chunk

        while True:
            a = buffer.find(b'\xff\xd8')
            b = buffer.find(b'\xff\xd9')
            if a == -1 or b == -1:
                break

            jpg = buffer[a:b+2]
            buffer = buffer[b+2:]

            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # Save the raw stream JPEG bytes exactly as received
            frame_path = os.path.join(save_dir, f"{label}_{frame_id:06d}.jpg")
            with open(frame_path, "wb") as f:
                f.write(jpg)
            frame_id += 1
            frame_count += 1

            # Resize and brightness only for display/quality checking
            display_frame = cv2.resize(frame, RESOLUTION)
            display_frame = cv2.convertScaleAbs(display_frame, alpha=1.2, beta=20)

            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
            blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()

            if blur_value < BLUR_THRESHOLD:
                print(f"⚠️ Low quality frame (blur={blur_value:.1f}) - Saving exact stream frame")

            cv2.putText(display_frame, f"{label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Saved: {frame_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Blur: {blur_value:.1f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow("Recording", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop = True
                break

            if time.time() - start_time >= duration:
                stop = True
                break

        if stop:
            break

        if time.time() - start_time >= duration:
            break

    cv2.destroyAllWindows()

    if frame_count > 0:
        print(f"✅ Saved {frame_count} frames for '{label}'")
    else:
        print("❌ No frames saved. Increase lighting or check ESP32 stream.")


def check_frame_counts():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "..", "data", "raw_frames")

    normal_count = len(glob.glob(os.path.join(data_dir, 'normal', '*.jpg')))
    fall_count = len(glob.glob(os.path.join(data_dir, 'fall', '*.jpg')))

    print("\n📊 Dataset Status:")
    print(f"Normal Frames: {normal_count}")
    print(f"Fall Frames: {fall_count}")
    print(f"Total Frames: {normal_count + fall_count}")


if __name__ == "__main__":

    print("=== ESP32 Frame Collection ===")

    while True:
        print("\n1. Record NORMAL (10 sec)")
        print("2. Record FALL (6 sec)")
        print("3. Check frame counts")
        print("4. Exit")

        choice = input("Choose: ")

        if choice == '1':
            record_data('normal', 10)
        elif choice == '2':
            record_data('fall', 6)
        elif choice == '3':
            check_frame_counts()
        elif choice == '4':
            break