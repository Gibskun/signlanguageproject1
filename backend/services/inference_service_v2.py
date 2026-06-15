"""
Inference Service for BISINDO Sign Language
Simplified service - YOLO directly detects gestures (no separate classifier needed)
"""

import cv2
import numpy as np
from typing import Optional, Dict, List
from loguru import logger
import time

from models.yolo_gesture_detector import YOLOGestureDetector
from services.prediction_stabilizer import PredictionStabilizer
from config import settings


class InferenceService:
    """
    Simplified Inference Service for BISINDO
    
    Pipeline:
    1. YOLO detects gestures directly
    2. Stabilize predictions
    3. Return results
    
    No separate classifier needed!
    """
    
    def __init__(self):
        """Initialize components"""
        logger.info("🚀 Initializing Inference Service...")
        
        # Initialize YOLO gesture detector
        self.detector = YOLOGestureDetector()
        
        # Initialize stabilizer
        self.stabilizer = PredictionStabilizer() if settings.STABILIZATION_ENABLED else None
        
        # Performance tracking
        self.total_inferences = 0
        self.total_time = 0.0
        
        logger.info("✅ Inference Service ready!")
    
    def process_frame(
        self,
        frame: np.ndarray,
        return_visualization: bool = False
    ) -> Dict[str, any]:
        """
        Process single frame
        
        Args:
            frame: Input frame (BGR format)
            return_visualization: Return frame dengan visualization
        
        Returns:
            Dictionary dengan:
            - gesture: Predicted gesture label
            - confidence: Confidence score
            - is_new: Apakah ini gesture baru
            - bbox: Bounding box coordinates
            - processing_time: Time taken (ms)
            - visualization: Annotated frame (optional)
            - all_detections: List of all detected gestures
        """
        start_time = time.time()
        
        result = {
            "gesture": None,
            "confidence": 0.0,
            "is_new": False,
            "bbox": None,
            "processing_time": 0.0,
            "status": "processing",
            "all_detections": []
        }
        
        try:
            # Detect gestures
            annotated_frame, detections = self.detector.detect(
                frame,
                visualize=return_visualization
            )
            
            result["all_detections"] = detections
            
            if not detections:
                result["status"] = "no_detection"
                if return_visualization:
                    result["visualization"] = frame
                return result
            
            # Get best detection (highest confidence)
            best = max(detections, key=lambda x: x['confidence'])
            
            gesture = best['class']
            confidence = best['confidence']
            bbox = best['bbox']
            
            # Update result
            result["gesture"] = gesture
            result["confidence"] = confidence
            result["bbox"] = bbox
            result["status"] = "detected"
            
            # Stabilize prediction if enabled
            if self.stabilizer:
                stabilized_gesture, avg_confidence, is_new = self.stabilizer.add_prediction(
                    gesture,
                    confidence
                )
                
                result["gesture"] = stabilized_gesture
                result["confidence"] = avg_confidence  # Use averaged confidence
                result["is_new"] = is_new
            else:
                result["is_new"] = True
            
            # Add visualization if requested
            if return_visualization:
                result["visualization"] = annotated_frame
            
            # Update stats
            self.total_inferences += 1
            processing_time = (time.time() - start_time) * 1000
            self.total_time += processing_time
            result["processing_time"] = processing_time
            
            # Log detection
            if result["is_new"]:
                logger.info(
                    f"✅ NEW Gesture: {gesture} ({confidence:.2%}) | "
                    f"Time: {processing_time:.1f}ms"
                )
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Error during inference: {e}")
            result["status"] = "error"
            result["error"] = str(e)
            return result
    
    def get_statistics(self) -> Dict:
        """Get inference statistics"""
        avg_time = self.total_time / self.total_inferences if self.total_inferences > 0 else 0
        
        return {
            "total_inferences": self.total_inferences,
            "total_time_ms": self.total_time,
            "avg_time_ms": avg_time,
            "fps": 1000 / avg_time if avg_time > 0 else 0
        }
    
    def reset(self):
        """Reset stabilizer state (for new session)"""
        if self.stabilizer:
            self.stabilizer.reset()
            logger.info("🔄 Stabilizer reset")
    
    def reset_statistics(self):
        """Reset performance statistics"""
        self.total_inferences = 0
        self.total_time = 0.0
        logger.info("📊 Statistics reset")


# Create global instance
_inference_service = None


def get_inference_service() -> InferenceService:
    """Get or create global inference service instance"""
    global _inference_service
    
    if _inference_service is None:
        _inference_service = InferenceService()
    
    return _inference_service
