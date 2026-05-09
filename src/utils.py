import cv2
import numpy as np
import mediapipe as mp

def initialize_pose():
    """Initialize MediaPipe Pose with 33 keypoints"""
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        enable_segmentation=False,
    )
    return pose, mp_pose

def extract_keypoints(pose_landmarks, visibility_thresh=0.5):
    """Extract 33 skeletal keypoints with visibility filtering"""
    if not pose_landmarks:
        return [0.0] * 132

    keypoints = []
    for lm in pose_landmarks.landmark:
        if lm.visibility < visibility_thresh:
            keypoints.extend([0.0, 0.0, 0.0, 0.0])
        else:
            keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
    return keypoints


def draw_stick_figure(image, results, mp_pose):
    """Draw only stick figure on black background (Privacy mode)"""
    # Create black background
    black_bg = np.zeros_like(image)
    
    if results.pose_landmarks:
        # Draw connections (bones) in green
        mp.solutions.drawing_utils.draw_landmarks(
            black_bg,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=None,  # Don't draw keypoint dots
            connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                color=(0, 255, 0), thickness=3)
        )
    return black_bg