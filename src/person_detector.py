"""
Person detection module using YOLOv8
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict
from ultralytics import YOLO
import torch
import config


class PersonDetector:
    """Detects people in video frames using YOLOv8"""
    
    def __init__(self, model_name: str = None, confidence_threshold: float = None):
        """
        Initialize person detector
        
        Args:
            model_name: YOLOv8 model name (e.g., 'yolov8n.pt')
            confidence_threshold: Minimum confidence for detections
        """
        self.model_name = model_name or config.YOLO_MODEL
        self.confidence_threshold = confidence_threshold or config.CONFIDENCE_THRESHOLD
        
        # Check CUDA availability
        self.device = 'cuda' if config.USE_CUDA and torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Load YOLO model
        print(f"Loading YOLOv8 model: {self.model_name}")
        self.model = YOLO(self.model_name)
        self.model.to(self.device)
        
        # COCO dataset class names
        self.class_names = self.model.names
        self.person_class_id = 0  # 'person' is class 0 in COCO
        
        print(f"Model loaded successfully on {self.device}")
        print(f"Confidence threshold: {self.confidence_threshold}")
    
    def detect_persons(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect people in a single frame
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            List of detections, each containing:
            {
                'bbox': (x1, y1, x2, y2),
                'confidence': float,
                'class_id': int,
                'class_name': str
            }
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=config.IOU_THRESHOLD,
            classes=[self.person_class_id],  # Only detect persons
            verbose=False
        )
        
        detections = []
        
        # Parse results
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                detection = {
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': self.class_names[class_id]
                }
                
                detections.append(detection)
        
        return detections
    
    def track_persons(self, frame: np.ndarray) -> List[Dict]:
        """
        Track people in a single frame using YOLOv8's track() method
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            List of tracked objects:
            {
                'track_id': int,
                'bbox': (x1, y1, x2, y2),
                'confidence': float
            }
        """
        results = self.model.track(
            frame,
            conf=self.confidence_threshold,
            iou=config.IOU_THRESHOLD,
            classes=[self.person_class_id],
            persist=True,
            tracker=f"{config.TRACKER_TYPE}.yaml",  # e.g., 'bytetrack.yaml'
            verbose=False
        )
        
        tracks = []
        for result in results:
            if result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)
                ids = result.boxes.id.cpu().numpy().astype(int)
                confs = result.boxes.conf.cpu().numpy()
                
                for bbox, track_id, conf in zip(boxes, ids, confs):
                    tracks.append({
                        'track_id': int(track_id),
                        'bbox': tuple(bbox),
                        'confidence': float(conf)
                    })
        return tracks
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detect people in a batch of frames
        
        Args:
            frames: List of frames
        
        Returns:
            List of detection lists (one per frame)
        """
        # Run batch inference
        results = self.model(
            frames,
            conf=self.confidence_threshold,
            iou=config.IOU_THRESHOLD,
            classes=[self.person_class_id],
            verbose=False
        )
        
        all_detections = []
        
        for result in results:
            frame_detections = []
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                detection = {
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': self.class_names[class_id]
                }
                
                frame_detections.append(detection)
            
            all_detections.append(frame_detections)
        
        return all_detections
    
    def visualize_detections(self, 
                           frame: np.ndarray,
                           detections: List[Dict],
                           show_confidence: bool = True) -> np.ndarray:
        """
        Draw detections on frame
        
        Args:
            frame: Input frame
            detections: List of detections
            show_confidence: Whether to show confidence scores
        
        Returns:
            Frame with detections drawn
        """
        frame_vis = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            confidence = det['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), config.BBOX_COLOR, config.BBOX_THICKNESS)
            
            # Draw label
            if show_confidence:
                label = f"Person {confidence:.2f}"
            else:
                label = "Person"
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame_vis,
                (x1, y1 - label_h - 10),
                (x1 + label_w, y1),
                config.BBOX_COLOR,
                -1
            )
            
            # Draw label text
            cv2.putText(
                frame_vis,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )
        
        return frame_vis
