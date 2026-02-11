"""
Video generation module for creating output videos and statistics
"""
import cv2
import numpy as np
import json
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
import config


class NpEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


class VideoGenerator:
    """Generates condensed videos and statistics"""
    
    def __init__(self):
        """Initialize video generator"""
        pass
    
    def save_composite_frame(self, 
                           frame: np.ndarray,
                           output_path: str):
        """
        Save a single composite frame as an image
        
        Args:
            frame: Composite frame
            output_path: Output image path
        """
        cv2.imwrite(output_path, frame)
        print(f"Composite frame saved to: {output_path}")
    
    def save_composite_video(self,
                           frames: List[np.ndarray],
                           output_path: str,
                           fps: float = None):
        """
        Save composite frames as a video
        
        Args:
            frames: List of composite frames
            output_path: Output video path
            fps: Frame rate (default from config)
        """
        if not frames:
            print("No frames to save")
            return
        
        fps = fps or config.OUTPUT_FPS
        height, width = frames[0].shape[:2]
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Saving composite video to: {output_path}")
        for frame in tqdm(frames, desc="Writing video"):
            out.write(frame)
        
        out.release()
        print(f"Composite video saved successfully ({len(frames)} frames at {fps} FPS)")
    
    def generate_statistics(self,
                           persons_data: List[Dict],
                           video_duration: float,
                           total_frames: int) -> Dict:
        """
        Generate summary statistics
        
        Args:
            persons_data: List of person data
            video_duration: Total video duration in seconds
            total_frames: Total number of frames in original video
        
        Returns:
            Statistics dictionary
        """
        stats = {
            'total_persons': len(persons_data),
            'video_duration_seconds': video_duration,
            'total_frames': total_frames,
            'persons': []
        }
        
        for person in persons_data:
            person_stats = {
                'track_id': person['track_id'],
                'timestamp': person['timestamp'],
                'frame_idx': person['frame_idx'],
                'confidence': person['confidence'],
                'bbox': person['bbox']
            }
            stats['persons'].append(person_stats)
        
        return stats
    
    def save_statistics(self, stats: Dict, output_path: str):
        """
        Save statistics to JSON file
        
        Args:
            stats: Statistics dictionary
            output_path: Output JSON path
        """
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2, cls=NpEncoder)
        
        print(f"Statistics saved to: {output_path}")
    
    def print_summary(self, stats: Dict):
        """
        Print summary statistics to console
        
        Args:
            stats: Statistics dictionary
        """
        print("\n" + "="*50)
        print("VIDEO SUMMARIZATION RESULTS")
        print("="*50)
        print(f"Total persons detected: {stats['total_persons']}")
        print(f"Video duration: {stats['video_duration_seconds']:.2f}s")
        print(f"Total frames: {stats['total_frames']}")
        print("\nPerson Details:")
        print("-"*50)
        
        for person in stats['persons']:
            print(f"  Person ID {person['track_id']}:")
            print(f"    Timestamp: {person['timestamp']}")
            print(f"    Frame: {person['frame_idx']}")
            print(f"    Confidence: {person['confidence']:.2f}")
        
        print("="*50 + "\n")
    
    def create_side_by_side_comparison(self,
                                      original_frame: np.ndarray,
                                      composite_frame: np.ndarray) -> np.ndarray:
        """
        Create side-by-side comparison of original and composite frames
        
        Args:
            original_frame: Original frame
            composite_frame: Composite frame
        
        Returns:
            Side-by-side comparison frame
        """
        # Resize frames to same height if needed
        h1, w1 = original_frame.shape[:2]
        h2, w2 = composite_frame.shape[:2]
        
        if h1 != h2:
            # Resize to match heights
            target_h = min(h1, h2)
            original_resized = cv2.resize(original_frame, (int(w1 * target_h / h1), target_h))
            composite_resized = cv2.resize(composite_frame, (int(w2 * target_h / h2), target_h))
        else:
            original_resized = original_frame
            composite_resized = composite_frame
        
        # Concatenate horizontally
        comparison = np.hstack([original_resized, composite_resized])
        
        # Add labels
        cv2.putText(
            comparison,
            "Original",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        cv2.putText(
            comparison,
            "Composite",
            (original_resized.shape[1] + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        return comparison
