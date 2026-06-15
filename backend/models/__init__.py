"""
Model __init__.py
Initialize model modules
"""

# YOLO Gesture Detector (56 classes)
from .yolo_gesture_detector import YOLOGestureDetector, YOLOHandDetector
from .gesture_classifier import GestureClassifier, GestureCNN, get_classifier

__all__ = [
    'YOLOGestureDetector',
    'YOLOHandDetector',  # Alias for backward compatibility
    'GestureClassifier',
    'GestureCNN',
    'get_classifier'
]
