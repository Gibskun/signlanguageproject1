"""
Test script menggunakan test images dari dataset
untuk memvalidasi akurasi model pada gesture spesifik
"""

import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import numpy as np
from collections import defaultdict
import os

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
        
    def find_test_images(self):
        """Cari test images dalam dataset"""
        test_path = Path("dataset/test/images")
        
        if not test_path.exists():
            print(f"⚠ Test images path tidak ditemukan: {test_path}")
            return {}
        
        train_path = Path("dataset/train/images")
        valid_path = Path("dataset/valid/images")
        
        all_images = defaultdict(list)
        
        # Cari di semua folder
        for folder in [test_path, train_path, valid_path]:
            if folder.exists():
                for img_file in folder.glob("*.jpg"):
                    # Extract gesture name dari filename
                    filename = img_file.stem.lower()
                    all_images[filename].append(img_file)
        
        return all_images
    
    def test_on_dataset_images(self):
        """Test model pada images dari dataset"""
        print(f"\n{'='*70}")
        print("DATASET IMAGE DETECTION TEST")
        print(f"{'='*70}")
        
        all_images = self.find_test_images()
        
        if not all_images:
            print("⚠ Tidak ada test images ditemukan dalam dataset")
            return False
        
        results_summary = defaultdict(lambda: {
            'total': 0, 
            'correct': 0, 
            'confidences': [],
            'predicted': defaultdict(int)
        })
        
        total_tested = 0
        total_correct = 0
        total_predictions = 0
        
        # Find images related to our test gestures (case-insensitive)
        print(f"\n🔍 Searching for test images...\n")
        
        for gesture in GESTURE_TEST_LIST:
            gesture_lower = gesture.lower()
            matching_files = []
            
            # Find all image files that contain the gesture name
            for filename, files in all_images.items():
                if gesture_lower in filename:
                    matching_files.extend(files)
            
            if not matching_files:
                print(f"{gesture:15} → No images found")
                continue
            
            print(f"{gesture:15} → Found {len(matching_files)} images")
            
            # Test on these images
            for img_file in matching_files[:5]:  # Limit to 5 images per gesture for speed
                try:
                    img = cv2.imread(str(img_file))
                    if img is None:
                        continue
                    
                    # Run inference
                    results = self.model(img, conf=0.3, verbose=False)
                    
                    total_tested += 1
                    
                    # Analyze predictions
                    if len(results[0].boxes) > 0:
                        for box, conf, cls in zip(results[0].boxes.xyxy, 
                                                  results[0].boxes.conf, 
                                                  results[0].boxes.cls):
                            predicted_class = self.model.names[int(cls)]
                            confidence = float(conf)
                            
                            results_summary[gesture]['total'] += 1
                            results_summary[gesture]['confidences'].append(confidence)
                            results_summary[gesture]['predicted'][predicted_class] += 1
                            total_predictions += 1
                            
                            # Check if prediction is correct (case-insensitive)
                            if predicted_class.lower() == gesture.lower():
                                results_summary[gesture]['correct'] += 1
                                total_correct += 1
                    else:
                        results_summary[gesture]['total'] += 1
                
                except Exception as e:
                    print(f"  Error processing {img_file}: {e}")
                    continue
        
        # Print detailed summary
        print(f"\n{'='*70}")
        print("DETECTION RESULTS SUMMARY")
        print(f"{'='*70}\n")
        
        if total_tested == 0:
            print("⚠ Tidak ada images yang berhasil ditest")
            return False
        
        for gesture in GESTURE_TEST_LIST:
            if gesture in results_summary:
                stats = results_summary[gesture]
                
                if stats['total'] == 0:
                    print(f"❌ {gesture:15} → No predictions")
                    continue
                
                accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
                avg_conf = np.mean(stats['confidences']) if stats['confidences'] else 0
                
                print(f"📊 {gesture.upper():15}")
                print(f"   Detections: {stats['total']}")
                print(f"   Correct: {stats['correct']}/{stats['total']} ({accuracy:.1f}%)")
                print(f"   Avg Confidence: {avg_conf:.2%}")
                
                # Show top predictions
                top_pred = sorted(stats['predicted'].items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"   Top predictions: ", end="")
                for pred_class, count in top_pred:
                    print(f"{pred_class} ({count}x)", end=" | ")
                print("\n")
        
        # Overall summary
        print(f"{'─'*70}")
        print(f"OVERALL STATISTICS")
        print(f"{'─'*70}")
        print(f"Total images tested: {total_tested}")
        print(f"Total predictions: {total_predictions}")
        
        if total_predictions > 0:
            overall_accuracy = (total_correct / total_predictions) * 100
            print(f"Overall accuracy: {overall_accuracy:.1f}%")
            
            if overall_accuracy >= 85:
                print("\n✅ AKURASI BAIK - Model ready for production")
                print("   Tidak perlu fine-tuning untuk gesture ini")
                return True
            elif overall_accuracy >= 70:
                print("\n⚠️  AKURASI SEDANG - Fine-tuning recommended")
                print("   Pertimbangkan untuk menambah data training")
                return False
            else:
                print("\n❌ AKURASI RENDAH - Fine-tuning diperlukan")
                print("   Perlu menambah variasi data training")
                return False
        
        return False
    
    def test_single_image(self, image_path):
        """Test pada single image dengan detail lengkap"""
        print(f"\n{'='*70}")
        print(f"SINGLE IMAGE TEST")
        print(f"{'='*70}")
        print(f"Image: {image_path}\n")
        
        if not Path(image_path).exists():
            print(f"❌ File tidak ditemukan: {image_path}")
            return
        
        img = cv2.imread(image_path)
        
        # Run inference
        results = self.model(img, conf=0.3, verbose=False)
        result = results[0]
        
        print(f"Detections found: {len(result.boxes)}\n")
        
        if len(result.boxes) > 0:
            print(f"{'Class Name':<20} {'Confidence':<15} {'Box Coordinates'}")
            print(f"{'-'*60}")
            for box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                class_name = self.model.names[int(cls)]
                x1, y1, x2, y2 = [int(x) for x in box]
                print(f"{class_name:<20} {float(conf):<15.2%} ({x1}, {y1}, {x2}, {y2})")
        else:
            print("❌ No objects detected")
        
        # Save annotated image
        annotated = result.plot()
        output_path = "test_result_annotated.jpg"
        cv2.imwrite(output_path, annotated)
        print(f"\n✓ Saved annotated image: {output_path}")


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
    
    print("\n" + "="*70)
    print("GESTURE RECOGNITION MODEL - DATASET VALIDATION TEST")
    print("="*70)
    
    # Run test on dataset images
    success = validator.test_on_dataset_images()
    
    print("\n" + "="*70)
    
    # Optional: test single image
    print("\nTest single image? (y/n): ", end="")
    if input().lower() == 'y':
        img_path = input("Image path: ")
        if Path(img_path).exists():
            validator.test_single_image(img_path)
        else:
            print(f"File tidak ditemukan: {img_path}")
    
    print("\n✓ Validation selesai!")


if __name__ == "__main__":
    main()
