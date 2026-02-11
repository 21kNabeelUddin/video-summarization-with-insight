"""
True BriefCam-style video summarization with moving people
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import config
from utils import draw_text_with_background


def extract_trajectories_single_pass(
    video_path: str,
    tracker_history: Dict,
    fps: float
) -> Dict[int, List[Dict]]:
    """
    Extract all person trajectories in a single pass through the video.
    Much more memory/file-handle efficient than multiple passes.
    """
    import cv2
    from collections import defaultdict
    
    # 1. Map frame_idx -> list of (track_id, bbox, confidence)
    frame_to_detections = defaultdict(list)
    for track_id, history in tracker_history.items():
        if len(history) < 3: continue
        for frame_idx, bbox, conf in history:
            frame_to_detections[frame_idx].append((track_id, bbox, conf))
            
    if not frame_to_detections:
        return {}
        
    person_trajectories = defaultdict(list)
    sorted_frames = sorted(frame_to_detections.keys())
    
    # 2. Open video once
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open {video_path}")
        return {}
        
    print(f"  Extracting crops for {len(tracker_history)} tracks across {len(sorted_frames)} frames...")
    
    for frame_idx in tqdm(sorted_frames, desc="Extracting trajectories"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        h, w = frame.shape[:2]
        
        # Extract crops for all people in this frame
        for track_id, bbox, confidence in frame_to_detections[frame_idx]:
            x1, y1, x2, y2 = bbox
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            
            if x2 > x1 and y2 > y1:
                try:
                    crop = frame[y1:y2, x1:x2].copy()
                    person_trajectories[track_id].append({
                        'frame_idx': frame_idx,
                        'bbox': (x1, y1, x2, y2),
                        'crop': crop,
                        'confidence': confidence
                    })
                except Exception: continue
                
    cap.release()
    return dict(person_trajectories)


def create_briefcam_style_video(
    background: np.ndarray,
    video_path: str,
    tracker_history: Dict,  # {track_id: [(frame_idx, bbox, confidence), ...]}
    output_path: str,
    fps: float = 30,
    total_frames: int = 0
) -> None:
    """
    Create BriefCam-style video where people from different times move simultaneously
    """
    # Safety checks for config attributes (prevents AttributeError)
    max_density = getattr(config, 'MAX_SUMMARY_DENSITY', 5)
    stagger_enabled = getattr(config, 'STAGGER_PERSONS', True)
    
    print("\n" + "="*60)
    print("Creating BriefCam-Style Summary Video")
    print("="*60)
    
    # Optimized single-pass extraction
    person_trajectories = extract_trajectories_single_pass(video_path, tracker_history, fps)
    
    if not person_trajectories:
        print("No valid person trajectories found!")
        return
    
    # Print status for user
    for track_id, trajectory in list(person_trajectories.items())[:10]: # Limit print
        first_frame = trajectory[0]['frame_idx']
        last_frame = trajectory[-1]['frame_idx']
        duration = (last_frame - first_frame) / fps
        print(f"  Person {track_id}: {len(trajectory)} frames, appears at {first_frame/fps:.1f}s")
    if len(person_trajectories) > 10:
        print(f"  ... and {len(person_trajectories)-10} more persons")
    
    if not person_trajectories:
        print("No valid person trajectories found!")
        return
    
    # Determine summary start frame for each person to maintain density
    summary_start_frames = {}
    
    if stagger_enabled:
        print(f"Applying packing algorithm (Max Density: {max_density})...")
        # Global density map: frame_idx -> current_count
        density_map = defaultdict(int)
        
        # Sort trajectories by their original start time to pack chronologically
        sorted_track_ids = sorted(person_trajectories.keys(), 
                                 key=lambda x: person_trajectories[x][0]['frame_idx'])
        
        for track_id in sorted_track_ids:
            duration = len(person_trajectories[track_id])
            
            # Find the first summary_start_frame where density limit is respected
            start_frame = 0
            while True:
                can_fit = True
                for f in range(start_frame, start_frame + duration):
                    if density_map[f] >= max_density:
                        can_fit = False
                        break
                
                if can_fit:
                    # Found a slot!
                    summary_start_frames[track_id] = start_frame
                    # Update density map
                    for f in range(start_frame, start_frame + duration):
                        density_map[f] += 1
                    break
                else:
                    # Try next frame
                    start_frame += 1
    else:
        # Default: everyone starts at frame 0
        summary_start_frames = {tid: 0 for tid in person_trajectories.keys()}
        
    # Final video length is the max (start + duration)
    total_summary_frames = 0
    if summary_start_frames:
        total_summary_frames = max(summary_start_frames[tid] + len(person_trajectories[tid]) 
                                  for tid in person_trajectories.keys())
    
    print(f"\nOutput video will be {total_summary_frames} frames ({total_summary_frames/fps:.1f}s)")
    if total_frames > 0:
        print(f"Original video was {total_frames/fps:.1f}s")
        print(f"Compression ratio: {total_frames/total_summary_frames:.1f}x\n")
    
    # Create video writer
    height, width = background.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Generate output frames
    for output_frame_idx in tqdm(range(total_summary_frames), desc="Rendering summary"):
        # Start with background
        composite = background.copy()
        
        # Add each person at their shifted position
        for track_id, trajectory in person_trajectories.items():
            start_frame = summary_start_frames[track_id]
            
            # Only show person if current frame is within their summary window
            if output_frame_idx < start_frame or output_frame_idx >= start_frame + len(trajectory):
                continue
                
            # Current index within the person's trajectory
            traj_idx = output_frame_idx - start_frame
            person_data = trajectory[traj_idx]
            
            # Get person's crop and bbox
            crop = person_data['crop']
            x1, y1, x2, y2 = person_data['bbox']
            original_frame_idx = person_data['frame_idx']
            
            # Calculate current timestamp for this person
            minutes = int((original_frame_idx/fps) // 60)
            seconds = int((original_frame_idx/fps) % 60)
            timestamp = f"{minutes}:{seconds:02d}"
            
            # Paste person crop onto composite using masking
            try:
                from utils import get_foreground_mask
                
                bbox_h = y2 - y1
                bbox_w = x2 - x1
                
                if bbox_h > 0 and bbox_w > 0:
                    crop_resized = cv2.resize(crop, (bbox_w, bbox_h), interpolation=cv2.INTER_LANCZOS4)
                    bg_roi = background[y1:y2, x1:x2]
                    bg_crop_resized = cv2.resize(bg_roi, (bbox_w, bbox_h))
                    
                    mask = get_foreground_mask(crop_resized, bg_crop_resized)
                    mask_norm = mask.astype(float) / 255.0
                    mask_norm = mask_norm[:, :, np.newaxis]
                    
                    roi = composite[y1:y2, x1:x2].astype(float)
                    fg = crop_resized.astype(float)
                    
                    alpha = config.TRANSPARENCY_ALPHA
                    blended = roi * (1 - mask_norm * alpha) + fg * (mask_norm * alpha)
                    composite[y1:y2, x1:x2] = blended.astype(np.uint8)
                    
                    if config.SHOW_TRAJECTORIES:
                        from utils import draw_trajectory, get_bbox_center
                        
                        # Get points up to current point in trajectory
                        points = [get_bbox_center(traj['bbox']) for traj in trajectory[:traj_idx+1]]
                        
                        if len(points) >= 2:
                            color = ((track_id * 50) % 255, (track_id * 80) % 255, (track_id * 120) % 255)
                            composite = draw_trajectory(
                                composite,
                                points,
                                color=color,
                                thickness=config.TRAJECTORY_THICKNESS,
                                alpha=config.TRAJECTORY_ALPHA,
                                show_arrow=config.SHOW_DIRECTION_ARROWS,
                                style=config.TRAJECTORY_STYLE,
                                smoothing=config.TRAJECTORY_SMOOTHING
                            )
                    
                    composite = draw_text_with_background(
                        composite, timestamp, (x1, max(30, y1-10)),
                        font_scale=config.TIMESTAMP_FONT_SIZE,
                        font_thickness=config.TIMESTAMP_FONT_THICKNESS,
                        text_color=config.TIMESTAMP_COLOR,
                        bg_color=config.TIMESTAMP_BG_COLOR,
                        bg_alpha=config.TIMESTAMP_BG_ALPHA
                    )
            except Exception: pass
        
        # Add current output video time in corner
        output_time = output_frame_idx / fps
        minutes = int(output_time // 60)
        seconds = int(output_time % 60)
        time_text = f"Summary Time: {minutes}:{seconds:02d}"
        
        composite = draw_text_with_background(
            composite,
            time_text,
            (20, 40),
            font_scale=0.7,
            font_thickness=2,
            text_color=(255, 255, 255),
            bg_color=(0, 0, 0),
            bg_alpha=0.7
        )
        
        out.write(composite)
    
    out.release()
    
    print(f"\n✓ BriefCam-style summary video saved: {output_path}")
    if total_frames > 0:
        print(f"  Original duration: {total_frames/fps:.1f}s")
        print(f"  Summary duration: {max_trajectory_length/fps:.1f}s")
        print(f"  Time saved: {(total_frames - max_trajectory_length)/fps:.1f}s")


if __name__ == '__main__':
    print("BriefCam-style video generation module")
    print("Shows people moving simultaneously even if they appeared at different times")
