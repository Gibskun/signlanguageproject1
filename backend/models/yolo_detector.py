"""
YOLO Hand Detector
Menggunakan YOLOv8 untuk mendeteksi posisi tangan dalam frame
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import Optional, Tuple, List
import torch
from loguru import logger

from config import settings


class YOLOHandDetector:
    """
    YOLO-based Hand Detector untuk real-time inference
    
    Features:
    - YOLOv8 untuk object detection
    - GPU/CPU support
    - Confidence filtering
    - Bounding box extraction
    """
    
    def __init__(
        self,
        model_path: str = None,
        confidence_threshold: float = None,
        device: str = None
    ):
        """
        Initialize YOLO Hand Detector
        
        Args:
            model_path: Path ke YOLO model weights
            confidence_threshold: Minimum confidence untuk detection
            device: 'cuda' atau 'cpu'
        """
        self.model_path = model_path or settings.YOLO_MODEL_PATH
        self.confidence_threshold = confidence_threshold or settings.YOLO_CONFIDENCE_THRESHOLD
        self.device = self._resolve_device(device or settings.DEVICE)
        
        logger.info(f"🔧 Initializing YOLO Hand Detector...")
        logger.info(f"   Model: {self.model_path}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Confidence Threshold: {self.confidence_threshold}")
        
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
            
            logger.info("   ✅ YOLO model loaded successfully")
            
        except Exception as e:
            logger.error(f"   ❌ Failed to load YOLO model: {e}")
            raise

    @staticmethod
    def _resolve_device(requested_device: str) -> str:
        """Resolve requested device safely for current Torch build."""
        normalized = (requested_device or "cpu").strip().lower()

        if normalized.startswith("cuda"):
            if not torch.cuda.is_available():
                logger.warning("⚠️  CUDA requested but not available in current PyTorch build/runtime. Falling back to CPU.")
                return "cpu"

        return normalized
    
    def detect(
        self,
        frame: np.ndarray,
        visualize: bool = False
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], float]:
        """
        Detect hand dalam frame dan return bounding box
        
        Args:
            frame: Input frame (BGR format dari OpenCV)
            visualize: Apakah draw bounding box di frame
        
        Returns:
            Tuple of:
            - annotated_frame: Frame dengan bounding box (jika visualize=True)
            - bbox: (x1, y1, x2, y2) koordinat bounding box
            - confidence: Confidence score
        """
        try:
            # Run YOLO inference with VERY LOW threshold to see all detections
            results = self.model.predict(
                frame,
                conf=0.001,  # Very low threshold to see everything
                iou=settings.YOLO_IOU_THRESHOLD,
                imgsz=settings.YOLO_INPUT_SIZE,
                verbose=False,
                device=self.device
            )
            
            # Get first result
            result = results[0]
            
            # DEBUG: Log ALL detections
            if len(result.boxes) > 0:
                all_confs = result.boxes.conf.cpu().numpy()
                logger.debug(f"📊 YOLO raw detections: {len(result.boxes)} boxes")
                logger.debug(f"   Confidences: {all_confs}")
                logger.debug(f"   Max confidence: {all_confs.max():.4f}")
            else:
                logger.debug("📊 YOLO raw detections: 0 boxes found")
            
            # Filter by our threshold
            valid_boxes = result.boxes.conf >= self.confidence_threshold
            
            if valid_boxes.sum() == 0:
                logger.debug(f"   ❌ No boxes above threshold {self.confidence_threshold}")
                return frame if visualize else None, None, 0.0
            
            # Get detection dengan confidence tertinggi dari yang valid
            boxes = result.boxes[valid_boxes]
            confidences = boxes.conf.cpu().numpy()
            max_idx = np.argmax(confidences)
            
            # Extract bounding box
            bbox_xyxy = boxes.xyxy[max_idx].cpu().numpy()
            confidence = float(confidences[max_idx])
            
            x1, y1, x2, y2 = map(int, bbox_xyxy)
            
            # Visualize jika diminta
            annotated_frame = None
            if visualize:
                annotated_frame = frame.copy()
                # Draw bounding box
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )
                # Draw confidence
                label = f"Hand: {confidence:.2f}"
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
            
            return annotated_frame, (x1, y1, x2, y2), confidence
            
        except Exception as e:
            logger.error(f"Error during YOLO detection: {e}")
            return frame if visualize else None, None, 0.0
    
    def detect_multiple(
        self,
        frame: np.ndarray,
        max_detections: int = 1
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        Detect multiple hands (untuk future expansion)
        
        Args:
            frame: Input frame
            max_detections: Maximum number of hands to detect
        
        Returns:
            List of (bbox, confidence) tuples
        """
        try:
            results = self.model.predict(
                frame,
                conf=self.confidence_threshold,
                iou=settings.YOLO_IOU_THRESHOLD,
                imgsz=settings.YOLO_INPUT_SIZE,
                verbose=False,
                device=self.device
            )
            
            result = results[0]
            
            if len(result.boxes) == 0:
                return []
            
            boxes = result.boxes
            confidences = boxes.conf.cpu().numpy()
            bboxes = boxes.xyxy.cpu().numpy()
            
            # Sort by confidence
            sorted_indices = np.argsort(confidences)[::-1][:max_detections]
            
            detections = []
            for idx in sorted_indices:
                bbox = tuple(map(int, bboxes[idx]))
                conf = float(confidences[idx])
                detections.append((bbox, conf))
            
            return detections
            
        except Exception as e:
            logger.error(f"Error during multiple detection: {e}")
            return []
    
    def get_hand_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: float = 0.1
    ) -> Optional[np.ndarray]:
        """
        Extract ROI (Region of Interest) dari frame berdasarkan bounding box
        
        Args:
            frame: Original frame
            bbox: (x1, y1, x2, y2) bounding box coordinates
            padding: Padding percentage untuk expand bbox (0.1 = 10%)
        
        Returns:
            Cropped ROI image atau None jika invalid
        """
        if bbox is None:
            return None
        
        try:
            x1, y1, x2, y2 = bbox
            
            # Add padding
            width = x2 - x1
            height = y2 - y1
            pad_w = int(width * padding)
            pad_h = int(height * padding)
            
            # Apply padding dengan bounds checking
            h, w = frame.shape[:2]
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)
            
            # Crop ROI
            roi = frame[y1:y2, x1:x2]
            
            return roi if roi.size > 0 else None
            
        except Exception as e:
            logger.error(f"Error extracting ROI: {e}")
            return None
    
    def __del__(self):
        """Cleanup"""
        logger.info("🧹 Cleaning up YOLO detector...")


# Singleton instance (optional)
_detector_instance = None

def get_detector() -> YOLOHandDetector:
    """Get singleton detector instance"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = YOLOHandDetector()
    return _detector_instance
