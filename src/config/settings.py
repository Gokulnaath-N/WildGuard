# src/config/settings.py

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────

# Root of the Animal Kingdom dataset (set in .env)
AK_ROOT = Path(os.getenv("AK_ROOT", "data/raw/Animal_Kingdom"))

# Project root
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", "."))

# Annotation paths inside AK
AK_AR_ANNOTATION_DIR = AK_ROOT / "action_recognition" / "annotation"
AK_AR_VIDEO_DIR      = AK_ROOT / "action_recognition" / "dataset" / "video"
AK_AR_IMAGE_DIR      = AK_ROOT / "action_recognition" / "dataset" / "image"
AK_AR_METADATA = AK_ROOT / "action_recognition" / "annotation" / "AR_metadata.xlsx"
AK_PE_ANNOTATION_DIR = AK_ROOT / "pose_estimation" / "annotation"
AK_PE_IMAGE_DIR      = AK_ROOT / "pose_estimation" / "dataset"

# Our processed data paths
PROCESSED_DIR        = PROJECT_ROOT / "data" / "processed"
DETECTION_DIR        = PROCESSED_DIR / "detection"
CLIPS_DIR            = PROCESSED_DIR / "clips"
BEHAVIOR_DIR         = PROCESSED_DIR / "behavior"
ANNOTATIONS_DIR      = PROJECT_ROOT / "data" / "annotations"
SPLITS_DIR           = PROJECT_ROOT / "data" / "splits"

# Model weights
DETECTOR_WEIGHTS     = PROJECT_ROOT / os.getenv("DETECTOR_WEIGHTS", "models/weights/detector/best.pt")
BEHAVIOR_WEIGHTS     = PROJECT_ROOT / os.getenv("BEHAVIOR_WEIGHTS", "models/weights/behavior/best.pt")

# Logs
LOGS_DIR             = PROJECT_ROOT / "logs"
INFERENCE_LOG        = LOGS_DIR / "inference_log.jsonl"
ALERT_LOG            = LOGS_DIR / "alert_log.jsonl"

# ─── Target Species ────────────────────────────────────────────────────────────

# These are the 3 species you are monitoring.
# Keys must match substrings in clip_path from the AK CSV.
TARGET_SPECIES = {
    "elephant": 0,   # class index for YOLO
    "deer":     1,
    "tiger":    2,
}

# Reverse: index → name
IDX_TO_SPECIES = {v: k for k, v in TARGET_SPECIES.items()}

# ─── Detection Settings ────────────────────────────────────────────────────────

DETECTION_CONF_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
DETECTION_IOU_THRESHOLD  = 0.45
DETECTION_IMG_SIZE       = 640          # YOLO input resolution
DETECTION_BATCH_SIZE     = 8
DETECTION_EPOCHS         = 50
DETECTION_PRETRAINED     = "yolov8m.pt" # Start from medium YOLOv8

# ─── Tracking Settings ────────────────────────────────────────────────────────

TRACK_THRESH       = 0.5    # Detection confidence to start a new track
TRACK_BUFFER       = 30     # Frames to keep a lost track alive
MATCH_THRESH       = 0.8    # IoU match threshold between frames
MIN_BOX_AREA       = 1000   # Pixels² — ignore tiny detections

# ─── Behavior Settings ─────────────────────────────────────────────────────────

BEHAVIOR_WINDOW_FRAMES  = 16   # How many frames to analyze at once
BEHAVIOR_WINDOW_STRIDE  = 8    # Step between windows (overlap)
BEHAVIOR_FRAME_SIZE     = 112  # Resize frames to this for behavior model
BEHAVIOR_BATCH_SIZE     = 4
BEHAVIOR_EPOCHS         = 30
BEHAVIOR_LEARNING_RATE  = 1e-4

# ─── Alert Settings ────────────────────────────────────────────────────────────

ALERT_COOLDOWN_SECONDS   = int(os.getenv("ALERT_COOLDOWN_SECONDS", 30))
INACTIVITY_THRESHOLD_SEC = int(os.getenv("INACTIVITY_ALERT_SECONDS", 120))
FALL_CONFIDENCE_MIN      = 0.7   # Minimum behavior confidence to trigger fall alert

# ─── Dashboard ────────────────────────────────────────────────────────────────

DASHBOARD_REFRESH_MS = 100   # How often Streamlit refreshes (milliseconds)
MAX_ALERTS_DISPLAY   = 50    # Max alerts shown in the alert panel

# ─── Reproducibility ──────────────────────────────────────────────────────────

RANDOM_SEED = 42

# ─── Keypoint Names (23 points) ───────────────────────────────────────────────

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "neck", "head_top", "left_big_toe", "right_big_toe",
    "left_small_toe", "right_small_toe"
]

# Skeleton connections for visualization (pairs of keypoint indices)
SKELETON_CONNECTIONS = [
    (0, 17),   # nose → neck
    (17, 5),   # neck → left_shoulder
    (17, 6),   # neck → right_shoulder
    (5, 7),    # left_shoulder → left_elbow
    (7, 9),    # left_elbow → left_wrist
    (6, 8),    # right_shoulder → right_elbow
    (8, 10),   # right_elbow → right_wrist
    (5, 11),   # left_shoulder → left_hip
    (6, 12),   # right_shoulder → right_hip
    (11, 13),  # left_hip → left_knee
    (13, 15),  # left_knee → left_ankle
    (12, 14),  # right_hip → right_knee
    (14, 16),  # right_knee → right_ankle
]

# ─── Create all directories if they don't exist ───────────────────────────────

def create_dirs():
    """Call once at project start to create all required directories."""
    dirs = [
        PROCESSED_DIR, DETECTION_DIR, CLIPS_DIR, BEHAVIOR_DIR,
        ANNOTATIONS_DIR, SPLITS_DIR, LOGS_DIR,
        DETECTION_DIR / "images" / "train",
        DETECTION_DIR / "images" / "val",
        DETECTION_DIR / "images" / "test",
        DETECTION_DIR / "labels" / "train",
        DETECTION_DIR / "labels" / "val",
        DETECTION_DIR / "labels" / "test",
        CLIPS_DIR / "elephant",
        CLIPS_DIR / "deer",
        CLIPS_DIR / "tiger",
        PROJECT_ROOT / "models" / "weights" / "detector",
        PROJECT_ROOT / "models" / "weights" / "behavior",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("✅ All directories created.")


if __name__ == "__main__":
    create_dirs()