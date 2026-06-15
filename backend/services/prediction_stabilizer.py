"""
Prediction Stabilizer
Stabilisasi prediksi untuk mengurangi flickering dan false positives
"""

from collections import deque
from typing import Optional, Dict, Tuple
import time
from loguru import logger

from config import settings


class PredictionStabilizer:
    """
    Stabilizer untuk smooth predictions
    
    Features:
    - Temporal voting (majority voting dari last N predictions)
    - Confidence averaging
    - Cooldown period antar gesture baru
    - False positive filtering
    """
    
    def __init__(
        self,
        window_size: int = None,
        cooldown_ms: int = None,
        min_confidence: float = None
    ):
        """
        Initialize Prediction Stabilizer
        
        Args:
            window_size: Number of recent predictions untuk voting
            cooldown_ms: Cooldown period dalam milliseconds
            min_confidence: Minimum confidence threshold
        """
        self.window_size = window_size or settings.STABILIZATION_WINDOW
        self.cooldown_ms = cooldown_ms or settings.COOLDOWN_MS
        self.min_confidence = min_confidence or settings.GESTURE_CONFIDENCE_THRESHOLD
        
        # History of predictions
        self.prediction_history = deque(maxlen=self.window_size)
        
        # Last stable prediction
        self.last_stable_gesture: Optional[str] = None
        self.last_stable_time: float = 0.0
        
        # Statistics
        self.total_predictions = 0
        self.accepted_predictions = 0
        
        logger.info(f"🔧 Prediction Stabilizer initialized")
        logger.info(f"   Window Size: {self.window_size}")
        logger.info(f"   Cooldown: {self.cooldown_ms}ms")
        logger.info(f"   Min Confidence: {self.min_confidence}")
    
    def add_prediction(
        self,
        gesture: Optional[str],
        confidence: float
    ) -> Tuple[Optional[str], float, bool]:
        """
        Add new prediction dan return stabilized result
        
        Args:
            gesture: Predicted gesture label
            confidence: Confidence score
        
        Returns:
            Tuple of:
            - stabilized_gesture: Final gesture atau None
            - avg_confidence: Average confidence
            - is_new: Apakah ini gesture baru (True) atau sama dengan sebelumnya
        """
        self.total_predictions += 1
        
        # Check confidence threshold
        if gesture is None or confidence < self.min_confidence:
            self.prediction_history.append((None, 0.0))
            return None, 0.0, False
        
        # Add to history
        self.prediction_history.append((gesture, confidence))
        
        # Check if enough history
        if len(self.prediction_history) < self.window_size:
            return None, confidence, False
        
        # Perform voting
        stabilized_gesture = self._vote()
        
        if stabilized_gesture is None:
            return None, 0.0, False
        
        # Calculate average confidence
        avg_confidence = self._average_confidence(stabilized_gesture)
        
        # Check cooldown
        current_time = time.time() * 1000  # Convert to ms
        time_since_last = current_time - self.last_stable_time
        
        is_new = False
        
        # Check if this is a new gesture
        if stabilized_gesture != self.last_stable_gesture:
            # New gesture detected
            if time_since_last >= self.cooldown_ms:
                # Cooldown passed, accept new gesture
                self.last_stable_gesture = stabilized_gesture
                self.last_stable_time = current_time
                self.accepted_predictions += 1
                is_new = True
                
                logger.debug(
                    f"✅ New gesture: {stabilized_gesture} "
                    f"(confidence: {avg_confidence:.2f})"
                )
            else:
                # Still in cooldown, reject
                return None, avg_confidence, False
        else:
            # Same gesture as before
            # Update confidence but don't trigger new event
            pass
        
        return stabilized_gesture, avg_confidence, is_new
    
    def _vote(self) -> Optional[str]:
        """
        Perform majority voting dari prediction history
        
        Returns:
            Most common gesture atau None
        """
        # Count occurrences
        gesture_counts: Dict[str, int] = {}
        
        for gesture, _ in self.prediction_history:
            if gesture is not None:
                gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
        
        if not gesture_counts:
            return None
        
        # Get most common gesture
        max_count = max(gesture_counts.values())
        most_common = [g for g, c in gesture_counts.items() if c == max_count]
        
        # Require at least 50% of votes untuk accept
        threshold = self.window_size * 0.5
        
        if max_count >= threshold:
            return most_common[0]  # Return first if tie
        
        return None
    
    def _average_confidence(self, gesture: str) -> float:
        """
        Calculate average confidence untuk specific gesture
        
        Args:
            gesture: Gesture label
        
        Returns:
            Average confidence
        """
        confidences = [
            conf for g, conf in self.prediction_history
            if g == gesture
        ]
        
        if not confidences:
            return 0.0
        
        return sum(confidences) / len(confidences)
    
    def reset(self):
        """Reset stabilizer state"""
        self.prediction_history.clear()
        self.last_stable_gesture = None
        self.last_stable_time = 0.0
        logger.debug("🔄 Stabilizer reset")
    
    def get_stats(self) -> Dict[str, any]:
        """Get stabilizer statistics"""
        acceptance_rate = (
            self.accepted_predictions / self.total_predictions
            if self.total_predictions > 0
            else 0.0
        )
        
        return {
            "total_predictions": self.total_predictions,
            "accepted_predictions": self.accepted_predictions,
            "acceptance_rate": acceptance_rate,
            "current_history_size": len(self.prediction_history),
            "last_stable_gesture": self.last_stable_gesture
        }


class SimpleStabilizer:
    """
    Simplified stabilizer tanpa voting (alternative)
    Hanya menggunakan confidence threshold dan cooldown
    """
    
    def __init__(self, cooldown_ms: int = 500):
        self.cooldown_ms = cooldown_ms
        self.last_gesture = None
        self.last_time = 0.0
    
    def add_prediction(
        self,
        gesture: Optional[str],
        confidence: float
    ) -> Tuple[Optional[str], bool]:
        """Simple prediction dengan cooldown only"""
        if gesture is None:
            return None, False
        
        current_time = time.time() * 1000
        
        if gesture != self.last_gesture:
            if current_time - self.last_time >= self.cooldown_ms:
                self.last_gesture = gesture
                self.last_time = current_time
                return gesture, True
        
        return None, False
