"""
YOLO Gesture Detector (Fine-tuned)
Menggunakan YOLOv8m untuk mendeteksi gesture langsung (56 classes)
Model: newdataset-v5-yolov8m-100 (trained 100 epochs)
Classes: 56 BISINDO gestures (A-Z letters + words)
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import Optional, Tuple, List, Dict
import torch
from loguru import logger

from config import settings


class YOLOGestureDetector:
    """
    YOLO-based Gesture Detector - detects gestures directly
    
    Features:
    - YOLOv8m model (newdataset-v5, 100 epochs)
    - 56 classes: A-Z + words (Ayah, Bantu, Halo, Ibu, etc.)
    - Direct gesture detection (no separate classifier needed)
    - GPU/CPU support
    """
    
    def __init__(
        self,
        model_path: str = None,
        confidence_threshold: float = None,
        device: str = None
    ):
        """
        Initialize YOLO Gesture Detector
        
        Args:
            model_path: Path ke YOLO model weights
            confidence_threshold: Minimum confidence untuk detection
            device: 'cuda' atau 'cpu'
        """
        self.model_path = model_path or settings.YOLO_MODEL_PATH
        self.confidence_threshold = confidence_threshold or settings.YOLO_CONFIDENCE_THRESHOLD
        self.device = self._resolve_device(device or settings.DEVICE)
        self.class_names = settings.CLASS_NAMES
        
        logger.info(f"🔧 Initializing YOLO Gesture Detector...")
        logger.info(f"   Model: {self.model_path}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Confidence Threshold: {self.confidence_threshold}")
        logger.info(f"   Classes: {len(self.class_names)} gestures")
        
        # Load YOLO model
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            
            # Set model to eval mode
            self.model.model.eval()
            
            # Enable FP16 jika tersedia
            if settings.FP16_INFERENCE and self.device.startswith("cuda"):
                self.model.model.half()
                logger.info("   ✅ FP16 inference enabled")
            
            logger.info(f"   ✅ YOLO Fine-tuned model loaded ({len(self.class_names)} classes)")
            
        except Exception as e:
            logger.error(f"   ❌ Failed to load YOLO model: {e}")
            raise

    @staticmethod
    def _resolve_device(requested_device: str) -> str:
        """Resolve requested device safely for current Torch build."""
        normalized = (requested_device or "cpu").strip().lower()

        if normalized.startswith("cuda"):
            # If torch is CPU-only or CUDA runtime is unavailable, force CPU.
            if not torch.cuda.is_available():
                logger.warning("⚠️  CUDA requested but not available in current PyTorch build/runtime. Falling back to CPU.")
                return "cpu"

        return normalized
    
    def detect(
        self,
        frame: np.ndarray,
        visualize: bool = False
    ) -> Tuple[Optional[np.ndarray], List[Dict]]:
        """
        Detect gestures dalam frame
        
        Args:
            frame: Input frame (BGR format dari OpenCV)
            visualize: Apakah draw bounding box di frame
        
        Returns:
            Tuple of:
            - annotated_frame: Frame dengan bounding box (jika visualize=True)
            - detections: List of detected gestures with bbox, class, confidence
        """
        try:
            # Run YOLO inference
            results = self.model.predict(
                frame,
                conf=self.confidence_threshold,
                iou=settings.YOLO_IOU_THRESHOLD,
                imgsz=settings.YOLO_INPUT_SIZE,
                verbose=False,
                device=self.device
            )
            
            # Get first result
            result = results[0]
            
            # Parse detections
            detections = []
            if len(result.boxes) > 0:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    bbox = boxes.xyxy[i].cpu().numpy()
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_id = int(boxes.cls[i].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    x1, y1, x2, y2 = map(int, bbox)
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'class': class_name,
                        'class_id': class_id,
                        'confidence': confidence
                    })
                
                logger.info(f"✅ Detected {len(detections)} gesture(s): {[d['class'] for d in detections]}")
            
            # Visualize jika diminta
            annotated_frame = None
            if visualize:
                annotated_frame = frame.copy()
                
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    class_name = det['class']
                    confidence = det['confidence']
                    
                    # Draw bounding box
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )
                    
                    # Draw label
                    label = f"{class_name}: {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Background untuk label
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - label_size[1] - 10),
                        (x1 + label_size[0], y1),
                        (0, 255, 0),
                        -1
                    )
                    
                    # Text label
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        2
                    )
            
            return annotated_frame if visualize else frame, detections
            
        except Exception as e:
            logger.error(f"❌ Error during detection: {e}")
            return frame if visualize else None, []
    
    def get_best_detection(
        self,
        frame: np.ndarray
    ) -> Tuple[Optional[str], float]:
        """
        Get single best detection (highest confidence)
        
        Args:
            frame: Input frame
        
        Returns:
            Tuple of (gesture_class, confidence)
        """
        _, detections = self.detect(frame, visualize=False)
        
        if not detections:
            return None, 0.0
        
        # Get detection dengan confidence tertinggi
        best = max(detections, key=lambda x: x['confidence'])
        return best['class'], best['confidence']


# Backward compatibility - alias for old code
YOLOHandDetector = YOLOGestureDetector
