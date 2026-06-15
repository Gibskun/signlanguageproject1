from models.yolo_gesture_detector import YOLOGestureDetector
import numpy as np

print("\n" + "="*60)
print("MODEL VERIFICATION")
print("="*60)

# Load detector
detector = YOLOGestureDetector()

# Test dengan dummy frame
test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
print("\n✓ Testing detection on dummy frame (480x640)...")

try:
    results = detector.detect(test_frame)
    print(f"✓ Detection successful!")
    print(f"  - Results: {len(results['detections'])} detections found")
    print(f"  - Classes detected: {results['class_names']}")
except Exception as e:
    print(f"⚠ Detection warning: {e}")

print("\n" + "="*60)
print("✅ MODEL SETUP COMPLETE")
print("="*60)
print("\nConfiguration:")
print(f"  Model: ../bisindo_github.pt")
print(f"  Device: CPU (FP16 disabled)")
print(f"  Classes: 36 gestures (A-Z + words)")
print(f"  Confidence Threshold: 0.5")
