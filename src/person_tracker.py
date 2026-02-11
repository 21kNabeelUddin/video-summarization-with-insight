"""
Person tracking module using ByteTrack/BoTSORT
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
import config


class PersonTracker:
    """Tracks people across video frames"""
    
    def __init__(self, tracker_type: str = 'bytetrack', max_age: int = 150):
        """
        Initialize tracker
        
        Args:
            tracker_type: 'bytetrack' or 'botsort'
            max_age: Maximum frames to keep a track alive without detection
        """
        self.tracker_type = tracker_type or config.TRACKER_TYPE
        self.tracks = {}
        self.track_history = defaultdict(list)
        self.next_track_id = 1
        self.max_age = max_age  # Higher for better persistence
        self.min_hits = 3
        print(f"Initialized {self.tracker_type} tracker with persistence={self.max_age}")
    
    def update(self, 
                detections: List[Dict],
                frame_idx: int) -> List[Dict]:
        """
        Update tracker history with new detections/tracks
        """
        for obj in detections:
            track_id = obj['track_id']
            bbox = obj['bbox']
            confidence = obj['confidence']
            
            # Store in history
            self.track_history[track_id].append((
                frame_idx,
                bbox,
                confidence
            ))
            
            # Update internal state
            if track_id not in self.tracks:
                self.tracks[track_id] = {
                    'first_frame': frame_idx,
                    'hits': 0
                }
            
            self.tracks[track_id]['last_frame'] = frame_idx
            self.tracks[track_id]['hits'] += 1
            self.tracks[track_id]['bbox'] = bbox
            self.tracks[track_id]['confidence'] = confidence
            self.tracks[track_id]['age'] = 0
            
        # Age out old tracks
        self._age_tracks_except(detections)
        
        return detections

    def _age_tracks_except(self, current_tracks: List[Dict]):
        """Age out tracks not present in the current frame"""
        current_ids = {obj['track_id'] for obj in current_tracks}
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            if track_id not in current_ids:
                track['age'] += 1
                if track['age'] > self.max_age:
                    tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]

    def merge_fragmented_tracks(self, gap_threshold: int = 200, iou_threshold: float = 0.2) -> List[Tuple[int, int]]:
        """
        Merge tracks that are likely the same person based on temporal and spatial proximity
        """
        from utils import calculate_iou
        
        all_merges = []
        merged_anything = True
        
        while merged_anything:
            merged_anything = False
            track_ids = sorted(self.track_history.keys())
            
            for i in range(len(track_ids)):
                id1 = track_ids[i]
                if id1 not in self.track_history: continue
                
                hist1 = sorted(self.track_history[id1], key=lambda x: x[0])
                end_frame1 = hist1[-1][0]
                end_bbox1 = hist1[-1][1]
                
                for j in range(len(track_ids)):
                    if i == j: continue
                    id2 = track_ids[j]
                    if id2 not in self.track_history: continue
                    
                    hist2 = sorted(self.track_history[id2], key=lambda x: x[0])
                    start_frame2 = hist2[0][0]
                    start_bbox2 = hist2[0][1]
                    
                    # Merge if track 2 proceeds track 1 within gap and spatial proximity
                    if start_frame2 > end_frame1 and (start_frame2 - end_frame1) < gap_threshold:
                        iou = calculate_iou(end_bbox1, start_bbox2)
                        
                        if iou > iou_threshold:
                            print(f"Merging Person {id2} into Person {id1} (Gap: {start_frame2-end_frame1} frames, IoU: {iou:.2f})")
                            self.track_history[id1].extend(hist2)
                            del self.track_history[id2]
                            all_merges.append((id1, id2))
                            merged_anything = True
                            break
                if merged_anything: break
        
        return all_merges
    
    def _match_detections_to_tracks(self, 
                                   detections: List[Dict]) -> Tuple[List, List]:
        """
        Match detections to existing tracks using IoU
        
        Returns:
            (matched_tracks, unmatched_detections)
            matched_tracks: [(track_id, detection), ...]
            unmatched_detections: [detection, ...]
        """
        from utils import calculate_iou
        
        if not self.tracks:
            return [], detections
        
        # Calculate IoU matrix
        track_ids = list(self.tracks.keys())
        iou_matrix = np.zeros((len(track_ids), len(detections)))
        
        for i, track_id in enumerate(track_ids):
            track_bbox = self.tracks[track_id]['bbox']
            for j, detection in enumerate(detections):
                det_bbox = detection['bbox']
                iou_matrix[i, j] = calculate_iou(track_bbox, det_bbox)
        
        # Simple greedy matching (for production, use Hungarian algorithm)
        matched_tracks = []
        matched_detection_indices = set()
        
        iou_threshold = 0.3
        
        # Match tracks to detections
        for i, track_id in enumerate(track_ids):
            if len(matched_detection_indices) >= len(detections):
                break
            
            # Find best matching detection
            best_iou = 0
            best_j = -1
            
            for j in range(len(detections)):
                if j in matched_detection_indices:
                    continue
                
                if iou_matrix[i, j] > best_iou and iou_matrix[i, j] > iou_threshold:
                    best_iou = iou_matrix[i, j]
                    best_j = j
            
            if best_j >= 0:
                matched_tracks.append((track_id, detections[best_j]))
                matched_detection_indices.add(best_j)
        
        # Unmatched detections
        unmatched_detections = [
            det for j, det in enumerate(detections)
            if j not in matched_detection_indices
        ]
        
        return matched_tracks, unmatched_detections
    
    def _age_tracks(self):
        """Age out old tracks that haven't been matched"""
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            track['age'] += 1
            
            if track['age'] > self.max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
    
    def get_track_history(self, track_id: int) -> List[Tuple]:
        """
        Get full history for a track
        
        Returns:
            List of (frame_idx, bbox, confidence) tuples
        """
        return self.track_history.get(track_id, [])
    
    def get_all_tracks(self) -> Dict:
        """Get all track histories"""
        return dict(self.track_history)
    
    def get_track_summary(self, track_id: int) -> Dict:
        """
        Get summary information for a track
        
        Returns:
            {
                'track_id': int,
                'first_frame': int,
                'last_frame': int,
                'total_detections': int,
                'avg_confidence': float
            }
        """
        history = self.track_history.get(track_id, [])
        
        if not history:
            return None
        
        confidences = [h[2] for h in history]
        
        return {
            'track_id': track_id,
            'first_frame': history[0][0],
            'last_frame': history[-1][0],
            'total_detections': len(history),
            'avg_confidence': np.mean(confidences)
        }
