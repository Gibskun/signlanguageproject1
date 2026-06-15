"""
Test BISINDOv2 Model dengan Webcam Real-time
Quick test untuk model yang baru selesai training (99.32% mAP50)
"""

import cv2
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from models.yolo_gesture_detector import YOLOGestureDetector
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stdout, level="INFO")


def main():
    """Test webcam dengan BISINDOv2 model"""
    
    print("="*70)
    print("BISINDO SIGN LANGUAGE DETECTION - WEBCAM TEST")
    print("="*70)
    print(f"\n📹 Opening webcam...")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam!")
        return
    
    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print(f"✅ Webcam opened successfully")
    
    # Initialize detector
    print(f"\n🤖 Loading BISINDOv2 model (99.32% mAP50)...")
    detector = YOLOGestureDetector()
    print(f"✅ Model loaded successfully\n")
    
    print("="*70)
    print("CONTROLS:")
    print("  Q - Quit")
    print("  SPACE - Pause/Resume")
    print("="*70)
    print("\n👋 Start showing BISINDO gestures to the camera!\n")
    
    paused = False
    frame_count = 0
    
    while True:
        if not paused:
            ret, frame = cap.read()
            
            if not ret:
                print("❌ Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect gestures (process every frame for real-time)
            annotated_frame, detections = detector.detect(frame, visualize=True)
            
            # Add instructions overlay
            cv2.putText(
                annotated_frame,
                "Press Q to quit | SPACE to pause",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            # Add detection count
            cv2.putText(
                annotated_frame,
                f"Detections: {len(detections)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            # Show detected gestures
            if detections:
                y_offset = 90
                for i, det in enumerate(detections[:3]):  # Show top 3
                    text = f"{i+1}. {det['class']}: {det['confidence']:.2%}"
                    cv2.putText(
                        annotated_frame,
                        text,
                        (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
                    y_offset += 30
            
            # Display frame
            cv2.imshow('BISINDO Sign Language Detection', annotated_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            print("\n👋 Exiting...")
            break
        elif key == ord(' '):
            paused = not paused
            status = "PAUSED" if paused else "RESUMED"
            print(f"\n⏸️  {status}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n📊 Session stats:")
    print(f"   Total frames processed: {frame_count}")
    print(f"\n✅ Test completed successfully!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
