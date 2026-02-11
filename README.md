# 🎥 Person-Centric Video Summarization System

A **BriefCam-style** intelligent video analysis system that detects, tracks, and summarizes person activity in videos by compositing people from different timestamps into single frames and dynamic summary videos.

![Project Status](https://img.shields.io/badge/status-ready-brightgreen)
![Python](https://img.shields.io/badge/python-3.11.9-blue)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green)

---

## 🌟 Features

- **Summary Video Generation**: Create condensed videos where people from different times appear together.
- **Anti-Clutter Logic (Density Control)**: Intelligent packing algorithm staggers person appearances to maintain visibility.
- **Trajectory Visualization**: Animated "dotted" movement paths with jitter smoothing.
- **Person Detection**: YOLOv8 (COCO pretrained) with CUDA acceleration.
- **Multi-Object Tracking**: ByteTrack/BoTSORT with track merging to handle fragmented IDs.
- **Interactive Web App**: Streamlit-based UI for easy processing and "Person Investigation".
- **Statistics Generation**: Detailed JSON reports with person counts, timestamps, and metadata.

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.11.9** (CUDA 11.8 compatibility)
- **CUDA 11.8** (for GPU acceleration)

### 2. Installation
```powershell
# Activate virtual environment
.\venv3.11\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Web Application (Recommended)
The web app provides a user-friendly interface to upload videos, adjust density, and investigate individual persons.
```powershell
streamlit run app.py
```

### 4. Run via Command Line
```powershell
cd src
python main.py --input path/to/video.mp4 --save-intermediate
```

---

## 📉 Anti-Clutter & Density Control

When a video has many people, the summary can become cluttered. This system implements a **Packing Algorithm** to control density.

- **How it works**: Instead of showing everyone at once, the system calculates the first available "slot" where the total number of people on screen is below your limit.
- **Setting Density**:
    - **In Web App**: Use the "Simultaneous People (Density)" slider in the sidebar.
    - **In Config**: Edit `src/config.py` and change `MAX_SUMMARY_DENSITY = 5`.

Lowering the density makes the video longer but ensures every person is clearly visible without overlapping too much.

---

## 🛣️ Trajectory Refinement

Movement paths are rendered with modern aesthetics:
- **Dotted Style**: Cleaner look than solid lines.
- **Smoothing**: Applies a moving average filter to remove camera noise and "twists and turns".
- **Config**:
    - `TRAJECTORY_STYLE = 'dotted'`
    - `TRAJECTORY_SMOOTHING = 5` (Higher = Straighter lines)

---

## 📖 Usage Guides

### Command Line Arguments
| Argument | Description |
|----------|-------------|
| `--input` | Path to input video file |
| `--output` | Custom output directory |
| `--save-intermediate` | Save background, individual crops, and comparison frames |
| `--help` | Show all available options |

### Project Structure
- `app.py`: Streamlit web interface (Root)
- `src/main.py`: Main pipeline script
- `src/config.py`: **Global settings** (Density, Trajectories, Model)
- `src/briefcam_video.py`: Summary video generation logic
- `src/frame_compositor.py`: Static composite generation
- `src/utils.py`: Trajectory drawing and geometric utilities

---

## ⚙️ Key Configuration (`src/config.py`)

```python
# Density Settings
MAX_SUMMARY_DENSITY = 5  # Max people on screen at once
STAGGER_PERSONS = True   # Enable the packing algorithm

# Trajectory Settings
SHOW_TRAJECTORIES = True
TRAJECTORY_STYLE = 'dotted'
TRAJECTORY_SMOOTHING = 5  # Window size for jitter reduction

# Composition Settings
TRANSPARENCY_ALPHA = 0.7  # Person transparency
OVERLAP_HANDLING = 'transparency'
```

---

## 🎯 Use Cases
- **Security**: Review 24 hours of hallway activity in 5 minutes.
- **Retail**: See how customers navigate a store throughout the day.
- **Traffic**: Summarize pedestrian flow in a busy intersection.

---

## 🐛 Troubleshooting

### Out of Memory / Crash on Long Videos
We've optimized the system to use a **single-pass extraction** method. It now opens the video file only once, regardless of how many people are detected. If you still encounter issues:
1. Increase `FRAME_SKIP` in `config.py` (e.g., set to 2 to process every other frame).
2. Use `yolov8n.pt` for the lightweight model.

---

**Built with ❤️ for rapid video analysis.**
