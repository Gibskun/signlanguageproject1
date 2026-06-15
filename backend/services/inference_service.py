"""
Inference Service
Main service untuk orchestrate full inference pipeline:
YOLO Detection → ROI Crop → Gesture Classification → Stabilization
"""

import cv2
import numpy as np
from typing import Optional, Dict, Tuple
from loguru import logger
import time

from models.yolo_detector import YOLOHandDetector
from models.gesture_classifier import GestureClassifier
from services.prediction_stabilizer import PredictionStabilizer
from config import settings


class InferenceService:
    """
    Main Inference Service
    
    Pipeline:
    1. YOLO detects hand position
    2. Crop ROI dari bounding box
    3. Classify gesture menggunakan CNN
    4. Stabilize prediction
    5. Return result
    """
    
    def __init__(self):
        """Initialize all components"""
        logger.info("🚀 Initializing Inference Service...")
        
        # Initialize models
        self.yolo_detector = YOLOHandDetector()
        self.gesture_classifier = GestureClassifier()
        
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
        Process single frame melalui full pipeline
        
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
        """
        start_time = time.time()
        
        result = {
            "gesture": None,
            "confidence": 0.0,
            "is_new": False,
            "bbox": None,
            "processing_time": 0.0,
            "status": "processing"
        }
        
        try:
            # STEP 1: YOLO Hand Detection
            logger.debug(f"🔍 Processing frame shape: {frame.shape}")
            annotated_frame, bbox, yolo_confidence = self.yolo_detector.detect(
                frame,
                visualize=return_visualization
            )
            
            logger.debug(f"🎯 YOLO result - bbox: {bbox}, confidence: {yolo_confidence}")
            
            if bbox is None:
                result["status"] = "no_hand_detected"
                result["processing_time"] = (time.time() - start_time) * 1000
                logger.debug("⚠️ No hand detected by YOLO")
                
                if return_visualization:
                    result["visualization"] = frame
                
                return result
            
            result["bbox"] = bbox
            
            # STEP 2: Crop ROI
            roi = self.yolo_detector.get_hand_roi(frame, bbox, padding=0.1)
            
            if roi is None or roi.size == 0:
                result["status"] = "invalid_roi"
                result["processing_time"] = (time.time() - start_time) * 1000
                
                if return_visualization:
                    result["visualization"] = annotated_frame or frame
                
                return result
            
            # STEP 3: Gesture Classification
            predicted_gesture, confidence, all_probs = self.gesture_classifier.predict(roi)
            
            # STEP 4: Stabilization
            if self.stabilizer and predicted_gesture is not None:
                stabilized_gesture, avg_confidence, is_new = self.stabilizer.add_prediction(
                    predicted_gesture,
                    confidence
                )
                
                result["gesture"] = stabilized_gesture
                result["confidence"] = avg_confidence
                result["is_new"] = is_new
                result["raw_gesture"] = predicted_gesture
                result["raw_confidence"] = confidence
            else:
                # No stabilization
                result["gesture"] = predicted_gesture
                result["confidence"] = confidence
                result["is_new"] = predicted_gesture is not None
            
            # Update status
            if result["gesture"] is not None:
                result["status"] = "success"
            else:
                result["status"] = "low_confidence"
            
            # Add visualization
            if return_visualization:
                vis_frame = annotated_frame if annotated_frame is not None else frame.copy()
                
                # Draw gesture text
                if result["gesture"]:
                    cv2.putText(
                        vis_frame,
                        f"Gesture: {result['gesture']} ({result['confidence']:.2f})",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2
                    )
                
                result["visualization"] = vis_frame
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            result["processing_time"] = processing_time
            
            # Update stats
            self.total_inferences += 1
            self.total_time += processing_time
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in inference pipeline: {e}")
            result["status"] = "error"
            result["error"] = str(e)
            result["processing_time"] = (time.time() - start_time) * 1000
            
            return result
    
    def get_stats(self) -> Dict[str, any]:
        """Get inference statistics"""
        avg_time = (
            self.total_time / self.total_inferences
            if self.total_inferences > 0
            else 0.0
        )
        
        stats = {
            "total_inferences": self.total_inferences,
            "total_time_ms": self.total_time,
            "average_time_ms": avg_time,
            "fps": 1000 / avg_time if avg_time > 0 else 0.0
        }
        
        if self.stabilizer:
            stats["stabilizer"] = self.stabilizer.get_stats()
        
        return stats
    
    def reset(self):
        """Reset service state"""
        if self.stabilizer:
            self.stabilizer.reset()
        
        self.total_inferences = 0
        self.total_time = 0.0
        
        logger.info("🔄 Inference service reset")


# Singleton instance
_inference_service = None

def get_inference_service() -> InferenceService:
    """Get singleton inference service"""
    global _inference_service
    if _inference_service is None:
        _inference_service = InferenceService()
    return _inference_service
