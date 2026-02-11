"""
Configuration settings for Person-Centric Video Summarization System
"""
import os

# ============================================
# Model Settings
# ============================================
YOLO_MODEL = 'yolov8n.pt'  # Options: yolov8n.pt (fast), yolov8m.pt (accurate), yolov8l.pt (very accurate)
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for person detection
IOU_THRESHOLD = 0.45  # IoU threshold for NMS
TRACKER_TYPE = 'bytetrack'  # Options: 'bytetrack', 'botsort'

# ============================================
# Video Settings
# ============================================
OUTPUT_FPS = 30  # Output video frame rate
BACKGROUND_METHOD = 'median'  # Options: 'median', 'mode', 'first_frame'
FRAME_SKIP = 1  # Process every Nth frame (1 = process all frames, 2 = every other frame)

# ============================================
# Composition Settings
# ============================================
OVERLAP_HANDLING = 'transparency'  # Options: 'transparency', 'shift', 'batch'
TRANSPARENCY_ALPHA = 0.7  # Alpha value for overlapping persons (0.0-1.0)
MAX_PERSONS_PER_FRAME = 20  # Maximum persons to composite in a single frame

# ============================================
# Visualization Settings
# ============================================
TIMESTAMP_FONT_SIZE = 0.6  # Font scale for timestamp text
TIMESTAMP_FONT_THICKNESS = 2
TIMESTAMP_COLOR = (255, 255, 255)  # White
TIMESTAMP_BG_COLOR = (0, 0, 0)  # Black background
TIMESTAMP_BG_ALPHA = 0.7  # Background transparency

BBOX_COLOR = (0, 255, 0)  # Green bounding boxes
BBOX_THICKNESS = 2
SHOW_BBOXES = False  # Whether to draw bounding boxes (disabled for cleaner output)
SHOW_PERSON_IDS = False  # Whether to show person IDs (disabled for cleaner output)
TIMESTAMP_FORMAT = 'video_time'  # Options: 'video_time' (0:05), 'hms' (00:00:05), 'ampm' (12:00 AM)

# ============================================
# Path Settings
# ============================================
OUTPUT_DIR = 'output'
TEMP_DIR = 'temp'
LOGS_DIR = 'logs'

# Create directories if they don't exist
for directory in [OUTPUT_DIR, TEMP_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================
# Trajectory Settings
# ============================================
SHOW_TRAJECTORIES = True  # Whether to draw movement paths
TRAJECTORY_THICKNESS = 1
TRAJECTORY_ALPHA = 0.5
TRAJECTORY_COLOR_SCHEME = 'random'
TRAJECTORY_STYLE = 'dotted'  # Options: 'solid', 'dotted'
TRAJECTORY_SMOOTHING = 5  # Window size for smoothing points (1 = no smoothing)
SHOW_DIRECTION_ARROWS = False  # Removed per user request

# ============================================
# Summarization / Density Settings
# ============================================
MAX_SUMMARY_DENSITY = 5  # Max persons on screen simultaneously in summary
STAGGER_PERSONS = True   # Shift start times to maintain density
SUMMARY_DURATION_FACTOR = 1.0 # Multiplier for target duration (future)

# ============================================
# Performance Settings
# ============================================
USE_CUDA = True  # Use GPU acceleration if available
BATCH_SIZE = 1  # Batch size for detection (increase for better GPU utilization)
NUM_WORKERS = 4  # Number of workers for data loading
