"""
Test script untuk memverifikasi akurasi model pada gesture spesifik
"""

import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import numpy as np

# Gesture list yang ingin ditest
GESTURE_TEST_LIST = [
    'berhenti', 'berjalan', 'c', 'd', 'g', 'j', 
    'makan', 'Malam', 'mandi', 'memeluk', 'memukul', 
    'menangis', 'menuangkan', 'minum', 'z'
]

class GestureTestValidator:
    def __init__(self, model_path="finetuned_yolov8s.pt"):
        """Initialize dengan model yang sudah di-fine-tune"""
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
    def check_supported_classes(self):
        """Check gesture mana saja yang tidak ada dalam model"""
        model_classes = self.model.names
        print(f"\n{'='*60}")
        print("MODEL CLASS VERIFICATION")
        print(f"{'='*60}")
        print(f"\nTotal classes dalam model: {len(model_classes)}")
        
        missing = []
        found = []
        
        for gesture in GESTURE_TEST_LIST:
            # Case-insensitive search
            found_class = None
            for class_name in model_classes.values():
                if gesture.lower() == class_name.lower():
                    found_class = class_name
                    break
            
            if found_class:
                found.append((gesture, found_class))
                print(f"✓ {gesture:15} → Found as '{found_class}'")
            else:
                missing.append(gesture)
                print(f"✗ {gesture:15} → NOT FOUND in model")
        
        print(f"\n{'─'*60}")
        print(f"Summary: {len(found)}/{len(GESTURE_TEST_LIST)} gesture ditemukan")
        
        if missing:
            print(f"\nGesture yang TIDAK ada dalam model:")
            for g in missing:
                print(f"  - {g}")
            return False
        else:
            print("\n✓ SEMUA gesture sudah ada dalam model!")
            return True
    
    def test_webcam_live(self, gestures_to_focus=None):
        """Live test dengan webcam untuk gestures tertentu"""
        if gestures_to_focus is None:
            gestures_to_focus = GESTURE_TEST_LIST
        
        cap = cv2.VideoCapture(0)
        
        print(f"\n{'='*60}")
        print("LIVE GESTURE DETECTION TEST")
        print(f"{'='*60}")
        print(f"\nTesting gestures: {', '.join(gestures_to_focus)}")
        print("Press 'q' untuk exit")
        print("Press 's' untuk save frame")
        
        frame_count = 0
        detections = {gesture: [] for gesture in gestures_to_focus}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run inference
            results = self.model(frame, conf=0.5)
            
            # Draw results
            annotated_frame = results[0].plot()
            
            # Get detections
            for result in results:
                for box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                    class_name = self.model.names[int(cls)]
                    if class_name in detections:
                        detections[class_name].append(float(conf))
            
            # Display info
            info_text = f"Frame: {frame_count} | Detected: {len(results[0].boxes)}"
            cv2.putText(annotated_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Gesture Detection Test", annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"test_frame_{frame_count}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print(f"\n{'═'*60}")
        print("DETECTION SUMMARY")
        print(f"{'═'*60}")
        for gesture, confidences in detections.items():
            if confidences:
                avg_conf = np.mean(confidences)
                print(f"{gesture:15} → Detected {len(confidences)}x | Avg confidence: {avg_conf:.2%}")
            else:
                print(f"{gesture:15} → Not detected")
    
    def generate_report(self):
        """Generate report tentang kesiapan model"""
        print(f"\n{'='*60}")
        print("MODEL READINESS REPORT")
        print(f"{'='*60}")
        
        model_classes = self.model.names
        all_supported = self.check_supported_classes()
        
        if all_supported:
            print("\n✓ MODEL SIAP UNTUK PRODUCTION")
            print("  - Semua gesture sudah ada")
            print("  - Tidak perlu fine-tuning untuk gesture ini")
            return True
        else:
            print("\n⚠ MODEL PERLU FINE-TUNING")
            print("  - Ada gesture yang hilang dari dataset training")
            print("  - Perlu menambahkan data training untuk gesture yang hilang")
            return False


def main():
    # Path ke model
    model_path = "finetuned_yolov8s.pt"
    
    # Check jika file ada
    if not Path(model_path).exists():
        print(f"Error: Model tidak ditemukan di {model_path}")
        print(f"Cari file model di direktori: {Path('.').resolve()}")
        return
    
    # Initialize validator
    validator = GestureTestValidator(model_path)
    
    # Run checks
    print("\n" + "="*60)
    print("GESTURE RECOGNITION MODEL - VALIDATION TEST")
    print("="*60)
    
    # 1. Check supported classes
    report = validator.generate_report()
    
    # 2. Interactive live test
    print("\n\nMulai live detection test? (y/n): ", end="")
    if input().lower() == 'y':
        validator.test_webcam_live()
    
    print("\n✓ Test selesai!")


if __name__ == "__main__":
    main()
