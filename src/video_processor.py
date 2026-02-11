"""
Video processing module for frame extraction and background generation
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
from tqdm import tqdm
import config


class VideoProcessor:
    """Handles video I/O and background extraction"""
    
    def __init__(self, video_path: str):
        """
        Initialize video processor
        
        Args:
            video_path: Path to input video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        
        print(f"Video loaded: {Path(video_path).name}")
        print(f"  Resolution: {self.width}x{self.height}")
        print(f"  FPS: {self.fps:.2f}")
        print(f"  Total frames: {self.total_frames}")
        print(f"  Duration: {self.duration:.2f}s")
    
    def extract_frames(self, 
                      frame_skip: int = 1,
                      max_frames: Optional[int] = None) -> List[Tuple[int, np.ndarray]]:
        """
        Extract frames from video
        
        Args:
            frame_skip: Process every Nth frame (1 = all frames)
            max_frames: Maximum number of frames to extract (None = all)
        
        Returns:
            List of (frame_index, frame) tuples
        """
        frames = []
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to start
        
        frame_idx = 0
        pbar = tqdm(total=self.total_frames, desc="Extracting frames")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            if frame_idx % frame_skip == 0:
                frames.append((frame_idx, frame))
                
                if max_frames and len(frames) >= max_frames:
                    break
            
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        print(f"Extracted {len(frames)} frames")
        return frames
    
    def get_background_frame(self, 
                           frames: List[Tuple[int, np.ndarray]],
                           method: str = 'median',
                           sample_size: int = 50) -> np.ndarray:
        """
        Extract background frame from video
        
        Args:
            frames: List of (frame_index, frame) tuples
            method: 'median', 'mode', or 'first_frame'
            sample_size: Number of frames to sample for background extraction
        
        Returns:
            Background frame
        """
        print(f"Extracting background using method: {method}")
        
        if method == 'first_frame':
            return frames[0][1].copy()
        
        # Sample frames evenly across the video
        if len(frames) <= sample_size:
            sampled_frames = [f[1] for f in frames]
        else:
            step = len(frames) // sample_size
            sampled_frames = [frames[i][1] for i in range(0, len(frames), step)][:sample_size]
        
        # Stack frames
        frame_stack = np.stack(sampled_frames, axis=0)
        
        if method == 'median':
            # Median works well for removing moving objects
            background = np.median(frame_stack, axis=0).astype(np.uint8)
        elif method == 'mode':
            # Mode can work better for static scenes
            # Using median as approximation (true mode is computationally expensive)
            background = np.median(frame_stack, axis=0).astype(np.uint8)
        else:
            raise ValueError(f"Unknown background method: {method}")
        
        print("Background extracted successfully")
        return background
    
    def get_frame_timestamp(self, frame_idx: int, format_type: str = None) -> str:
        """
        Get timestamp for a frame
        
        Args:
            frame_idx: Frame index
            format_type: 'hms', 'ampm', or 'video_time' (uses config default if None)
        
        Returns:
            Formatted timestamp string
        """
        from utils import format_timestamp
        
        if format_type is None:
            format_type = config.TIMESTAMP_FORMAT
        
        seconds = frame_idx / self.fps if self.fps > 0 else 0
        return format_timestamp(seconds, format_type)
    
    def save_frame(self, frame: np.ndarray, output_path: str):
        """Save a single frame as an image"""
        cv2.imwrite(output_path, frame)
        print(f"Frame saved to: {output_path}")
    
    def save_video(self, 
                   frames: List[np.ndarray],
                   output_path: str,
                   fps: Optional[float] = None):
        """
        Save frames as a video
        
        Args:
            frames: List of frames
            output_path: Output video path
            fps: Frame rate (uses input video FPS if None)
        """
        if not frames:
            print("No frames to save")
            return
        
        fps = fps or self.fps
        height, width = frames[0].shape[:2]
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Saving video to: {output_path}")
        for frame in tqdm(frames, desc="Writing video"):
            out.write(frame)
        
        out.release()
        print(f"Video saved successfully")
    
    def release(self):
        """Release video capture"""
        if self.cap:
            self.cap.release()
    
    def __del__(self):
        """Cleanup"""
        self.release()
