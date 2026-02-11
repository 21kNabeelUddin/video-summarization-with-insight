"""
Utility functions for video summarization system
"""
import cv2
import numpy as np
from datetime import timedelta
from typing import Tuple, List


def format_timestamp(seconds: float, format_type: str = 'hms') -> str:
    """
    Convert seconds to formatted timestamp string
    
    Args:
        seconds: Time in seconds
        format_type: 'hms' for HH:MM:SS, 'ampm' for HH:MM AM/PM, 'video_time' for M:SS
    
    Returns:
        Formatted timestamp string
    """
    if format_type == 'video_time':
        # Format as video time: "0:05" for 5 seconds, "1:23" for 83 seconds
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
    
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    if format_type == 'hms':
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    elif format_type == 'ampm':
        period = 'AM' if hours < 12 else 'PM'
        display_hour = hours % 12
        if display_hour == 0:
            display_hour = 12
        return f"{display_hour}:{minutes:02d} {period}"
    else:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    font_thickness: int = 2,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    bg_alpha: float = 0.7,
    padding: int = 5
) -> np.ndarray:
    """
    Draw text with a semi-transparent background
    
    Args:
        frame: Input frame
        text: Text to draw
        position: (x, y) position for text
        font_scale: Font scale
        font_thickness: Font thickness
        text_color: Text color (B, G, R)
        bg_color: Background color (B, G, R)
        bg_alpha: Background transparency (0.0-1.0)
        padding: Padding around text
    
    Returns:
        Frame with text drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )
    
    x, y = position
    
    # Calculate background rectangle coordinates
    bg_x1 = x - padding
    bg_y1 = y - text_height - padding
    bg_x2 = x + text_width + padding
    bg_y2 = y + baseline + padding
    
    # Create overlay for transparency
    overlay = frame.copy()
    
    # Draw background rectangle
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), bg_color, -1)
    
    # Blend overlay with original frame
    cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)
    
    # Draw text
    cv2.putText(
        frame, text, (x, y),
        font, font_scale, text_color, font_thickness, cv2.LINE_AA
    )
    
    return frame


def calculate_iou(bbox1: Tuple[int, int, int, int], 
                  bbox2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes
    
    Args:
        bbox1: (x1, y1, x2, y2) or (x, y, w, h) format
        bbox2: (x1, y1, x2, y2) or (x, y, w, h) format
    
    Returns:
        IoU value (0.0-1.0)
    """
    # Convert to (x1, y1, x2, y2) format if needed
    if len(bbox1) == 4:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
    else:
        x1_1, y1_1, w1, h1 = bbox1
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
        
        x1_2, y1_2, w2, h2 = bbox2
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
    
    # Calculate intersection area
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union area
    bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = bbox1_area + bbox2_area - intersection_area
    
    # Calculate IoU
    iou = intersection_area / union_area if union_area > 0 else 0.0
    
    return iou


def xyxy_to_xywh(bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Convert bbox from (x1, y1, x2, y2) to (x, y, w, h) format"""
    x1, y1, x2, y2 = bbox
    return (x1, y1, x2 - x1, y2 - y1)


def xywh_to_xyxy(bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Convert bbox from (x, y, w, h) to (x1, y1, x2, y2) format"""
    x, y, w, h = bbox
    return (x, y, x + w, y + h)


def clip_bbox_to_frame(bbox: Tuple[int, int, int, int], 
                       frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """
    Clip bounding box coordinates to frame boundaries
    
    Args:
        bbox: (x1, y1, x2, y2) bounding box
        frame_shape: (height, width) of frame
    
    Returns:
        Clipped bounding box
    """
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    
    return (x1, y1, x2, y2)


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """Get center point of bounding box"""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def expand_bbox(bbox: Tuple[int, int, int, int], 
                expand_ratio: float = 0.1) -> Tuple[int, int, int, int]:
    """
    Expand bounding box by a ratio
    
    Args:
        bbox: (x1, y1, x2, y2) bounding box
        expand_ratio: Ratio to expand (0.1 = 10% expansion)
    
    Returns:
        Expanded bounding box
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    
    expand_w = int(w * expand_ratio / 2)
    expand_h = int(h * expand_ratio / 2)
    
    return (x1 - expand_w, y1 - expand_h, x2 + expand_w, y2 + expand_h)


def get_foreground_mask(crop: np.ndarray, 
                        background_crop: np.ndarray, 
                        threshold: int = 30) -> np.ndarray:
    """
    Generate a soft foreground mask using background subtraction
    
    Args:
        crop: Person crop (BGR)
        background_crop: Corresponding background crop (BGR)
        threshold: Difference threshold for mask
    
    Returns:
        One-channel mask (0-255)
    """
    # Calculate absolute difference
    diff = cv2.absdiff(crop, background_crop)
    
    # Convert to grayscale
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    
    # Simple thresholding
    _, mask = cv2.threshold(gray_diff, threshold, 255, cv2.THRESH_BINARY)
    
    # Morphology to clean up noise and fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Soften edges
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    
    return mask


def smooth_points(points: List[Tuple[int, int]], window_size: int = 5) -> List[Tuple[int, int]]:
    """Apply moving average smoothing to a list of points"""
    if window_size <= 1 or len(points) < window_size:
        return points
    
    smoothed = []
    for i in range(len(points)):
        # Calculate window bounds
        start = max(0, i - window_size // 2)
        end = min(len(points), i + window_size // 2 + 1)
        
        # Get average
        window = points[start:end]
        avg_x = sum(p[0] for p in window) / len(window)
        avg_y = sum(p[1] for p in window) / len(window)
        smoothed.append((int(avg_x), int(avg_y)))
    
    return smoothed


def draw_trajectory(img: np.ndarray, 
                    points: List[Tuple[int, int]], 
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 1,
                    alpha: float = 0.5,
                    show_arrow: bool = False,
                    style: str = 'dotted',
                    smoothing: int = 5):
    """
    Draw a refined trajectory path on an image
    """
    if len(points) < 2:
        return img
    
    # Apply smoothing to reduce jitter
    if smoothing > 1:
        points = smooth_points(points, window_size=smoothing)
    
    overlay = img.copy()
    
    if style == 'dotted':
        # Draw dotted line (simulated with line segments or points)
        # We'll draw small circles or short lines for a "dotted" look
        dot_spacing = 10
        for i in range(1, len(points)):
            pt1 = points[i-1]
            pt2 = points[i]
            
            # Distance between points
            dist = np.sqrt((pt2[0]-pt1[0])**2 + (pt2[1]-pt1[1])**2)
            if dist == 0: continue
            
            # Direction vector
            vx = (pt2[0]-pt1[0]) / dist
            vy = (pt2[1]-pt1[1]) / dist
            
            # Draw dots along the segment
            for d in range(0, int(dist), dot_spacing):
                p = (int(pt1[0] + vx * d), int(pt1[1] + vy * d))
                cv2.circle(overlay, p, thickness, color, -1, cv2.LINE_AA)
    else:
        # Solid line
        pts = np.array(points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], False, color, thickness, cv2.LINE_AA)
    
    # Draw arrow at the end point for direction (only if explicitly enabled)
    if show_arrow and len(points) >= 2:
        tip = points[-1]
        start_pt = points[-2]
        angle = np.arctan2(tip[1] - start_pt[1], tip[0] - start_pt[0])
        alen = 10
        p1 = (int(tip[0] - alen * np.cos(angle - np.pi/6)), int(tip[1] - alen * np.sin(angle - np.pi/6)))
        p2 = (int(tip[0] - alen * np.cos(angle + np.pi/6)), int(tip[1] - alen * np.sin(angle + np.pi/6)))
        cv2.line(overlay, tip, p1, color, thickness + 1, cv2.LINE_AA)
        cv2.line(overlay, tip, p2, color, thickness + 1, cv2.LINE_AA)
        
    # Blend with original image
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return img
