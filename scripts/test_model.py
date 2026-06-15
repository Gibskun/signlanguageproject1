"""
Test BISINDOv2 Model dengan image files
Untuk test model tanpa webcam GUI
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


def test_with_dataset():
    """Test dengan images dari validation dataset"""
    
    print("="*70)
    print("BISINDO SIGN LANGUAGE DETECTION - IMAGE TEST")
    print("="*70)
    
    # Initialize detector
    print(f"\n🤖 Loading BISINDOv2 model (99.32% mAP50)...")
    detector = YOLOGestureDetector()
    print(f"✅ Model loaded successfully\n")
    
    # Test images directory
    test_dir = "BISINDOv2-1/valid/images"
    
    if not os.path.exists(test_dir):
        print(f"❌ Test directory not found: {test_dir}")
        return
    
    # Get sample images
    import random
    images = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png'))]
    sample_images = random.sample(images, min(10, len(images)))
    
    print(f"📁 Testing with {len(sample_images)} random images from validation set\n")
    print("="*70)
    
    correct = 0
    total = 0
    
    for img_name in sample_images:
        img_path = os.path.join(test_dir, img_name)
        
        # Read image
        frame = cv2.imread(img_path)
        
        if frame is None:
            print(f"❌ Cannot read {img_name}")
            continue
        
        # Get ground truth from filename (assumes format: classname_xxx.jpg)
        gt_class = img_name.split('_')[0] if '_' in img_name else None
        
        # Detect
        _, detections = detector.detect(frame, visualize=False)
        
        total += 1
        
        if detections:
            best = max(detections, key=lambda x: x['confidence'])
            pred_class = best['class']
            confidence = best['confidence']
            
            # Check if correct (if we have ground truth)
            is_correct = "✅" if (gt_class and pred_class == gt_class) else "❓"
            if gt_class and pred_class == gt_class:
                correct += 1
            
            print(f"{is_correct} {img_name}")
            print(f"   Predicted: {pred_class} ({confidence:.2%})")
            if gt_class:
                print(f"   Ground Truth: {gt_class}")
            
        else:
            print(f"❌ {img_name}")
            print(f"   No detection")
            if gt_class:
                print(f"   Ground Truth: {gt_class}")
        
        print()
    
    print("="*70)
    print(f"📊 RESULTS:")
    print(f"   Total tested: {total}")
    if correct > 0:
        print(f"   Correct: {correct}/{total} ({correct/total*100:.1f}%)")
    print("="*70)


def test_single_image(image_path: str):
    """Test dengan single image"""
    
    print("="*70)
    print("BISINDO SIGN LANGUAGE DETECTION - SINGLE IMAGE TEST")
    print("="*70)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Initialize detector
    print(f"\n🤖 Loading BISINDOv2 model (99.32% mAP50)...")
    detector = YOLOGestureDetector()
    print(f"✅ Model loaded successfully\n")
    
    # Read image
    print(f"📷 Reading image: {image_path}")
    frame = cv2.imread(image_path)
    
    if frame is None:
        print(f"❌ Cannot read image")
        return
    
    print(f"   Image size: {frame.shape[1]}x{frame.shape[0]}")
    
    # Detect
    print(f"\n🔍 Running detection...")
    annotated_frame, detections = detector.detect(frame, visualize=True)
    
    print(f"\n📊 RESULTS:")
    print(f"   Detections: {len(detections)}")
    
    if detections:
        print(f"\n   Detected gestures:")
        for i, det in enumerate(detections, 1):
            print(f"   {i}. {det['class']}: {det['confidence']:.2%}")
            print(f"      BBox: {det['bbox']}")
        
        # Save annotated image
        output_path = image_path.replace('.jpg', '_detected.jpg').replace('.png', '_detected.png')
        cv2.imwrite(output_path, annotated_frame)
        print(f"\n💾 Annotated image saved to: {output_path}")
    else:
        print(f"\n   ❌ No gestures detected")
    
    print("="*70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test BISINDOv2 model')
    parser.add_argument('--image', type=str, help='Path to single image to test')
    parser.add_argument('--dataset', action='store_true', help='Test with validation dataset samples')
    
    args = parser.parse_args()
    
    try:
        if args.image:
            test_single_image(args.image)
        elif args.dataset:
            test_with_dataset()
        else:
            print("Usage:")
            print("  python test_model.py --dataset              # Test with validation samples")
            print("  python test_model.py --image path/to/img    # Test single image")
            test_with_dataset()  # Default
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
