"""
Enhanced video generation with animated timeline
"""
import cv2
import numpy as np
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
import config
from utils import draw_text_with_background


def create_animated_summary_video(
    background: np.ndarray,
    persons_data: List[Dict],
    output_path: str,
    fps: float = 30,
    total_frames: int = None
) -> None:
    """
    Create an animated summary video where people appear at their actual timestamps
    
    Args:
        background: Background frame
        persons_data: List of person data with timestamps
        output_path: Output video path
        fps: Frame rate
        total_frames: Total frames in original video (for duration)
    """
    from frame_compositor import FrameCompositor
    
    compositor = FrameCompositor()
    
    # Sort persons by frame index (chronological order)
    persons_sorted = sorted(persons_data, key=lambda x: x['frame_idx'])
    
    # Determine video duration
    if total_frames:
        num_output_frames = total_frames
    else:
        # Use last person's frame + some buffer
        num_output_frames = max(p['frame_idx'] for p in persons_data) + int(fps * 2)
    
    # Create video writer
    height, width = background.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating animated summary video: {output_path}")
    print(f"Duration: {num_output_frames / fps:.1f}s ({num_output_frames} frames)")
    
    # Track which persons should be visible at each frame
    active_persons = []
    
    for frame_idx in tqdm(range(num_output_frames), desc="Rendering frames"):
        # Add persons that appear at this frame
        for person in persons_sorted:
            if person['frame_idx'] == frame_idx:
                active_persons.append(person)
        
        # Create composite with all active persons
        if active_persons:
            frame = compositor.create_composite_frame(background.copy(), active_persons)
        else:
            frame = background.copy()
        
        # Add current timestamp overlay
        current_time = frame_idx / fps
        minutes = int(current_time // 60)
        seconds = int(current_time % 60)
        time_text = f"Video Time: {minutes}:{seconds:02d}"
        
        # Draw time in top-left corner
        frame = draw_text_with_background(
            frame,
            time_text,
            (20, 40),
            font_scale=0.8,
            font_thickness=2,
            text_color=(255, 255, 255),
            bg_color=(0, 0, 0),
            bg_alpha=0.7
        )
        
        out.write(frame)
    
    out.release()
    print(f"Animated summary video saved: {output_path}")


if __name__ == '__main__':
    print("This module provides animated video generation functionality")
    print("Import and use create_animated_summary_video() in your pipeline")
