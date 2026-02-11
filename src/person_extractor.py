"""
Person extraction module for cropping and storing person data
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import config
from utils import clip_bbox_to_frame, expand_bbox


class PersonExtractor:
    """Extracts and stores person crops from video frames"""
    
    def __init__(self):
        """Initialize person extractor"""
        self.persons_data = {}  # {track_id: person_data}
        self.person_crops = defaultdict(list)  # {track_id: [crop_data, ...]}
    
    def extract_person_crop(self,
                          frame: np.ndarray,
                          bbox: Tuple[int, int, int, int],
                          expand_ratio: float = 0.02) -> np.ndarray:  # Reduced from 0.05 for better quality
        """
        Extract person crop from frame
        
        Args:
            frame: Input frame
            bbox: Bounding box (x1, y1, x2, y2)
            expand_ratio: Ratio to expand bbox (to include some context)
        
        Returns:
            Cropped person image
        """
        # Expand bbox slightly to include context
        expanded_bbox = expand_bbox(bbox, expand_ratio)
        
        # Clip to frame boundaries
        x1, y1, x2, y2 = clip_bbox_to_frame(expanded_bbox, frame.shape)
        
        # Extract crop
        crop = frame[y1:y2, x1:x2].copy()
        
        return crop
    
    def store_person_detection(self,
                              track_id: int,
                              frame: np.ndarray,
                              bbox: Tuple[int, int, int, int],
                              confidence: float,
                              frame_idx: int,
                              timestamp: str):
        """
        Store a person detection
        
        Args:
            track_id: Unique track ID
            frame: Frame containing the person
            bbox: Bounding box (x1, y1, x2, y2)
            confidence: Detection confidence
            frame_idx: Frame index
            timestamp: Formatted timestamp
        """
        # Extract crop
        crop = self.extract_person_crop(frame, bbox)
        
        # Store crop data
        crop_data = {
            'crop': crop,
            'bbox': bbox,
            'confidence': confidence,
            'frame_idx': frame_idx,
            'timestamp': timestamp
        }
        
        self.person_crops[track_id].append(crop_data)
    
    def get_best_crop(self, track_id: int) -> Optional[Dict]:
        """
        Get the best representative crop for a person
        
        Selection criteria:
        1. Highest confidence
        2. Largest bbox area (person is closer to camera)
        3. Most centered in frame
        
        Args:
            track_id: Track ID
        
        Returns:
            Best crop data or None
        """
        crops = self.person_crops.get(track_id, [])
        
        if not crops:
            return None
        
        # Score each crop
        scored_crops = []
        
        for crop_data in crops:
            confidence = crop_data['confidence']
            x1, y1, x2, y2 = crop_data['bbox']
            area = (x2 - x1) * (y2 - y1)
            
            # Combined score (weighted)
            score = confidence * 0.7 + (area / 100000) * 0.3  # Normalize area
            
            scored_crops.append((score, crop_data))
        
        # Get crop with highest score
        best_crop = max(scored_crops, key=lambda x: x[0])[1]
        
        return best_crop
    
    def get_all_best_crops(self) -> List[Dict]:
        """
        Get best crops for all tracked persons
        
        Returns:
            List of person data dictionaries:
            {
                'track_id': int,
                'crop': np.ndarray,
                'bbox': tuple,
                'confidence': float,
                'frame_idx': int,
                'timestamp': str
            }
        """
        all_persons = []
        
        for track_id in self.person_crops.keys():
            best_crop = self.get_best_crop(track_id)
            
            if best_crop:
                person_data = {
                    'track_id': track_id,
                    **best_crop
                }
                all_persons.append(person_data)
        
        return all_persons
    
    def get_person_count(self) -> int:
        """Get total number of tracked persons"""
        return len(self.person_crops)
    
    def merge_tracks(self, id_to_keep: int, id_to_remove: int):
        """Consolidate data from two tracks after merging"""
        if id_to_remove in self.person_crops:
            self.person_crops[id_to_keep].extend(self.person_crops[id_to_remove])
            del self.person_crops[id_to_remove]
    
    def get_track_duration(self, track_id: int) -> Tuple[int, int]:
        """
        Get first and last frame indices for a track
        
        Returns:
            (first_frame_idx, last_frame_idx)
        """
        crops = self.person_crops.get(track_id, [])
        
        if not crops:
            return (0, 0)
        
        frame_indices = [c['frame_idx'] for c in crops]
        return (min(frame_indices), max(frame_indices))
    
    def save_person_crops(self, output_dir: str):
        """
        Save all person crops as images
        
        Args:
            output_dir: Directory to save crops
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for track_id, crops in self.person_crops.items():
            track_dir = os.path.join(output_dir, f"person_{track_id}")
            os.makedirs(track_dir, exist_ok=True)
            
            for i, crop_data in enumerate(crops):
                crop_path = os.path.join(
                    track_dir,
                    f"frame_{crop_data['frame_idx']:06d}.jpg"
                )
                cv2.imwrite(crop_path, crop_data['crop'])
        
        print(f"Saved crops for {len(self.person_crops)} persons to {output_dir}")
