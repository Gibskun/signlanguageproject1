"""
Script untuk Load dan Menggunakan Fine-tuned Model
Untuk inference dan testing
"""

import cv2
import torch
from ultralytics import YOLO
from pathlib import Path


def load_finetuned_model(model_path: str = "runs/finetune_merged/merged_dataset_100ep/weights/best.pt"):
    """Load fine-tuned model"""
    print(f"📦 Loading fine-tuned model: {model_path}")
    
    try:
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None


def test_on_image(model, image_path: str, confidence=0.5):
    """Test model pada satu image"""
    print(f"\n🖼️  Testing on image: {image_path}")
    
    try:
        # Run inference
        results = model.predict(
            source=image_path,
            conf=confidence,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False
        )
        
        if results and len(results) > 0:
            result = results[0]
            print(f"   Found {len(result.boxes)} detections")
            
            for i, box in enumerate(result.boxes):
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                print(f"   [{i+1}] Class: {cls}, Confidence: {conf:.3f}")
            
            # Save result
            output_path = f"output_{Path(image_path).stem}_result.jpg"
            result.save(output_path)
            print(f"   ✅ Result saved to: {output_path}")
        else:
            print("   ℹ️  No detections found")
            
    except Exception as e:
        print(f"   ❌ Error: {e}")


def test_on_video(model, video_path: str, confidence=0.5, output_path=None):
    """Test model pada video"""
    print(f"\n🎥 Testing on video: {video_path}")
    
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"   ❌ Cannot open video")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"   Video info: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup output video writer if requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"   Writing output to: {output_path}")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model.predict(
                source=frame,
                conf=confidence,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False
            )
            
            if results and len(results) > 0:
                result = results[0]
                # Plot results on frame
                annotated_frame = result.plot()
                
                if out:
                    out.write(annotated_frame)
                
                # Display
                cv2.imshow('Fine-tuned Model Test', annotated_frame)
            else:
                if out:
                    out.write(frame)
                cv2.imshow('Fine-tuned Model Test', frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"   Processed {frame_count}/{total_frames} frames")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if out:
            out.release()
        
        cv2.destroyAllWindows()
        
        print(f"   ✅ Tested {frame_count} frames")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")


def test_on_webcam(model, confidence=0.5, duration=30):
    """Test model on webcam live"""
    print(f"\n📹 Testing on webcam (duration: {duration}s)")
    print("   Press 'q' to quit")
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("   ❌ Cannot open webcam")
            return
        
        import time
        start_time = time.time()
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model.predict(
                source=frame,
                conf=confidence,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False
            )
            
            if results and len(results) > 0:
                result = results[0]
                annotated_frame = result.plot()
                cv2.imshow('Fine-tuned Model - Webcam Test', annotated_frame)
            else:
                cv2.imshow('Fine-tuned Model - Webcam Test', frame)
            
            frame_count += 1
            
            # Check duration
            elapsed = time.time() - start_time
            if elapsed > duration:
                break
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"   ✅ Tested {frame_count} frames in {elapsed:.1f}s")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")


def main():
    """Main function untuk testing fine-tuned model"""
    print("\n" + "=" * 70)
    print("🧪 FINE-TUNED MODEL TESTING")
    print("=" * 70)
    
    # Load model
    model = load_finetuned_model()
    if model is None:
        return False
    
    print("\n📋 Testing Options:")
    print("   1. Test on image")
    print("   2. Test on video")
    print("   3. Test on webcam")
    print("   4. Test on dataset test set")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == "1":
        image_path = input("Enter image path: ").strip()
        if Path(image_path).exists():
            test_on_image(model, image_path)
        else:
            print("❌ Image not found")
    
    elif choice == "2":
        video_path = input("Enter video path: ").strip()
        output_path = input("Output path (leave empty to skip): ").strip()
        if Path(video_path).exists():
            test_on_video(model, video_path, output_path=output_path if output_path else None)
        else:
            print("❌ Video not found")
    
    elif choice == "3":
        duration = input("Duration in seconds (default 30): ").strip()
        duration = int(duration) if duration.isdigit() else 30
        test_on_webcam(model, duration=duration)
    
    elif choice == "4":
        print("Testing on dataset...")
        results = model.val(data="dataset/data.yaml")
        print("\n✅ Validation completed!")
    
    else:
        print("❌ Invalid option")
        return False
    
    print("\n✅ Testing completed!")
    return True


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
