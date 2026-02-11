"""
Frame composition module for creating composite frames with multiple people
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple
import config
from utils import draw_text_with_background, calculate_iou, get_bbox_center


class FrameCompositor:
    """Composites multiple people from different timestamps into single frames"""
    
    def __init__(self, overlap_handling: str = None):
        """
        Initialize frame compositor
        
        Args:
            overlap_handling: 'transparency', 'shift', or 'batch'
        """
        self.overlap_handling = overlap_handling or config.OVERLAP_HANDLING
        print(f"Frame compositor initialized with overlap handling: {self.overlap_handling}")
    
    def create_composite_frame(self,
                              background: np.ndarray,
                              persons_data: List[Dict],
                              tracker_history: Dict = None) -> np.ndarray:
        """
        Create composite frame with multiple people
        
        Args:
            background: Background frame
            persons_data: List of person data dictionaries
            tracker_history: Full track history {id: [(frame, bbox, conf), ...]}
        
        Returns:
            Composite frame
        """
        if not persons_data:
            return background.copy()
        
        # Sort persons by timestamp or confidence
        persons_sorted = sorted(persons_data, key=lambda x: x['confidence'], reverse=True)
        
        # Detect overlaps
        overlapping_groups = self._detect_overlaps(persons_sorted)
        
        # Create composite
        composite = background.copy()
        
        # 1. Draw trajectories first (behind people)
        if config.SHOW_TRAJECTORIES and tracker_history:
            from utils import draw_trajectory, get_bbox_center
            for person in persons_sorted:
                track_id = person.get('track_id')
                if track_id in tracker_history:
                    history = tracker_history[track_id]
                    points = [get_bbox_center(h[1]) for h in history]
                    
                    if len(points) >= 2:
                        color = (
                            (track_id * 50) % 255,
                            (track_id * 80) % 255,
                            (track_id * 120) % 255
                        )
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
        
        # 2. Draw people
        for i, person in enumerate(persons_sorted):
            # Check if this person overlaps with others
            is_overlapping = any(i in group for group in overlapping_groups if len(group) > 1)
            
            if is_overlapping and self.overlap_handling == 'transparency':
                composite = self._paste_person_with_alpha(
                    composite,
                    person,
                    alpha=config.TRANSPARENCY_ALPHA,
                    background=background
                )
            else:
                composite = self._paste_person(composite, person, background=background)
            
            # Overlay timestamp
            composite = self._overlay_timestamp(composite, person)
            
            # Draw bounding box if enabled
            if config.SHOW_BBOXES:
                composite = self._draw_bbox(composite, person)
        
        return composite
    
    def _paste_person(self, frame: np.ndarray, person: Dict, background: np.ndarray = None) -> np.ndarray:
        """
        Paste person crop onto frame using foreground masking for clean edges
        
        Args:
            frame: Base frame
            person: Person data dictionary
            background: Original background (optional, recommended for better masking)
        
        Returns:
            Frame with person pasted
        """
        from utils import get_foreground_mask
        
        crop = person['crop']
        x1, y1, x2, y2 = person['bbox']
        
        # Ensure bbox is within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        # Resize crop to match bbox size
        bbox_h = y2 - y1
        bbox_w = x2 - x1
        
        if bbox_h <= 0 or bbox_w <= 0:
            return frame
        
        crop_resized = cv2.resize(crop, (bbox_w, bbox_h))
        
        # Paste crop onto frame using mask
        try:
            if background is not None:
                # Extract background crop for masking
                bg_roi = background[y1:y2, x1:x2]
                bg_crop_resized = cv2.resize(bg_roi, (bbox_w, bbox_h))
                
                # Generate mask
                mask = get_foreground_mask(crop_resized, bg_crop_resized)
                mask_inv = cv2.bitwise_not(mask)
                
                # Extract original ROI from composite
                roi = frame[y1:y2, x1:x2]
                
                # Mask out person area in ROI
                roi_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
                
                # Mask out background in crop
                person_fg = cv2.bitwise_and(crop_resized, crop_resized, mask=mask)
                
                # Combine
                dst = cv2.add(roi_bg, person_fg)
                frame[y1:y2, x1:x2] = dst
            else:
                # Fallback to direct paste if background not provided
                frame[y1:y2, x1:x2] = crop_resized
        except Exception as e:
            print(f"Warning: Could not paste person {person.get('track_id', '?')}: {e}")
        
        return frame
    
    def _paste_person_with_alpha(self,
                                 frame: np.ndarray,
                                 person: Dict,
                                 alpha: float = 0.7,
                                 background: np.ndarray = None) -> np.ndarray:
        """
        Paste person crop with transparency using masking
        
        Args:
            frame: Base frame
            person: Person data dictionary
            alpha: Transparency value (0.0-1.0)
            background: Original background
        
        Returns:
            Frame with person pasted
        """
        from utils import get_foreground_mask
        
        crop = person['crop']
        x1, y1, x2, y2 = person['bbox']
        
        # Ensure bbox is within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        # Resize crop to match bbox size
        bbox_h = y2 - y1
        bbox_w = x2 - x1
        
        if bbox_h <= 0 or bbox_w <= 0:
            return frame
        
        crop_resized = cv2.resize(crop, (bbox_w, bbox_h))
        
        # Blend crop with frame using alpha and mask
        try:
            if background is not None:
                bg_roi = background[y1:y2, x1:x2]
                bg_crop_resized = cv2.resize(bg_roi, (bbox_w, bbox_h))
                
                # Generate mask
                mask = get_foreground_mask(crop_resized, bg_crop_resized) / 255.0
                mask = mask[:, :, np.newaxis]  # Reshape for broadcasting
                
                # Blend only in marked foreground area
                roi = frame[y1:y2, x1:x2].astype(float)
                fg = crop_resized.astype(float)
                
                # Formula: roi * (1 - mask*alpha) + fg * (mask*alpha)
                # This makes the person semi-transparent ONLY where they are
                blended = roi * (1 - mask * alpha) + fg * (mask * alpha)
                frame[y1:y2, x1:x2] = blended.astype(np.uint8)
            else:
                # Fallback to basic weighted blend
                roi = frame[y1:y2, x1:x2]
                blended = cv2.addWeighted(crop_resized, alpha, roi, 1 - alpha, 0)
                frame[y1:y2, x1:x2] = blended
        except Exception as e:
            print(f"Warning: Could not paste person {person.get('track_id', '?')} with alpha: {e}")
        
        return frame
    
    def _overlay_timestamp(self, frame: np.ndarray, person: Dict) -> np.ndarray:
        """
        Overlay timestamp above person
        
        Args:
            frame: Frame
            person: Person data dictionary
        
        Returns:
            Frame with timestamp overlaid
        """
        x1, y1, x2, y2 = person['bbox']
        timestamp = person['timestamp']
        
        # Position timestamp above bbox
        text_x = x1
        text_y = max(30, y1 - 10)  # Ensure it's not too close to top
        
        # Draw timestamp with background
        frame = draw_text_with_background(
            frame,
            timestamp,
            (text_x, text_y),
            font_scale=config.TIMESTAMP_FONT_SIZE,
            font_thickness=config.TIMESTAMP_FONT_THICKNESS,
            text_color=config.TIMESTAMP_COLOR,
            bg_color=config.TIMESTAMP_BG_COLOR,
            bg_alpha=config.TIMESTAMP_BG_ALPHA
        )
        
        return frame
    
    def _draw_bbox(self, frame: np.ndarray, person: Dict) -> np.ndarray:
        """
        Draw bounding box around person
        
        Args:
            frame: Frame
            person: Person data dictionary
        
        Returns:
            Frame with bbox drawn
        """
        x1, y1, x2, y2 = person['bbox']
        track_id = person.get('track_id', '?')
        
        # Draw bbox
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            config.BBOX_COLOR,
            config.BBOX_THICKNESS
        )
        
        # Draw person ID if enabled
        if config.SHOW_PERSON_IDS:
            label = f"ID:{track_id}"
            label_y = min(y2 + 20, frame.shape[0] - 10)
            
            cv2.putText(
                frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                config.BBOX_COLOR,
                1,
                cv2.LINE_AA
            )
        
        return frame
    
    def _detect_overlaps(self, persons_data: List[Dict]) -> List[List[int]]:
        """
        Detect overlapping persons based on bbox IoU
        
        Args:
            persons_data: List of person data
        
        Returns:
            List of overlapping groups (indices)
        """
        n = len(persons_data)
        overlapping_groups = []
        processed = set()
        
        for i in range(n):
            if i in processed:
                continue
            
            group = [i]
            
            for j in range(i + 1, n):
                if j in processed:
                    continue
                
                bbox_i = persons_data[i]['bbox']
                bbox_j = persons_data[j]['bbox']
                
                iou = calculate_iou(bbox_i, bbox_j)
                
                if iou > 0.1:  # Overlap threshold
                    group.append(j)
                    processed.add(j)
            
            overlapping_groups.append(group)
            processed.add(i)
        
        return overlapping_groups
    
    def create_multiple_composite_frames(self,
                                        background: np.ndarray,
                                        persons_data: List[Dict],
                                        max_per_frame: int = None) -> List[np.ndarray]:
        """
        Create multiple composite frames if there are too many people
        
        Args:
            background: Background frame
            persons_data: List of person data
            max_per_frame: Maximum persons per frame
        
        Returns:
            List of composite frames
        """
        max_per_frame = max_per_frame or config.MAX_PERSONS_PER_FRAME
        
        # Split persons into batches
        composite_frames = []
        
        for i in range(0, len(persons_data), max_per_frame):
            batch = persons_data[i:i + max_per_frame]
            composite = self.create_composite_frame(background, batch)
            composite_frames.append(composite)
        
        return composite_frames
