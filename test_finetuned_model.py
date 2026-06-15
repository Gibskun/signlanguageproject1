"""
Test fine-tuned model accuracy dan compare dengan model lama
"""

import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import numpy as np
from collections import defaultdict

class ModelComparison:
    def __init__(self):
        """Initialize models untuk comparison"""
        print("="*80)
        print("FINE-TUNED MODEL ACCURACY TEST")
        print("="*80)
        print()
        
        # Load old model
        self.old_model_path = "finetuned_yolov8s.pt"
        self.new_model_path = "runs/detect/finetune_cdgjm_v2_20260208_011617/weights/best.pt"
        
        print("Loading models...")
        
        if not Path(self.old_model_path).exists():
            print(f"❌ Old model not found: {self.old_model_path}")
            return
        
        if not Path(self.new_model_path).exists():
            print(f"❌ New model not found: {self.new_model_path}")
            return
        
        print(f"✓ Old model: {self.old_model_path}")
        self.old_model = YOLO(self.old_model_path)
        
        print(f"✓ New model: {self.new_model_path}")
        self.new_model = YOLO(self.new_model_path)
        
        print()
    
    def test_model_on_gestures(self, model, model_name):
        """Test model pada problematic gestures"""
        test_gestures = ['c', 'd', 'g', 'j', 'makan']
        
        print(f"\n{'='*80}")
        print(f"TESTING: {model_name}")
        print(f"{'='*80}\n")
        
        results_summary = defaultdict(lambda: {
            'total': 0, 
            'correct': 0, 
            'confidences': [],
            'predicted': defaultdict(int)
        })
        
        total_tested = 0
        total_correct = 0
        total_predictions = 0
        
        print(f"{'Gesture':<12} {'Accuracy':<12} {'Detections':<12} {'Confidence'}")
        print("─" * 80)
        
        for gesture in test_gestures:
            gesture_lower = gesture.lower()
            matching_files = []
            
            # Find images
            for folder in [Path("dataset/test/images"), Path("dataset/valid/images")]:
                if folder.exists():
                    for img_file in folder.glob("*"):
                        if gesture_lower in img_file.stem.lower():
                            matching_files.append(img_file)
            
            if not matching_files:
                print(f"{gesture.upper():<12} No images found")
                continue
            
            # Test on up to 10 images per gesture
            for img_file in matching_files[:10]:
                try:
                    img = cv2.imread(str(img_file))
                    if img is None:
                        continue
                    
                    results = model(img, conf=0.3, verbose=False)
                    
                    if len(results[0].boxes) > 0:
                        for box, conf, cls in zip(results[0].boxes.xyxy, 
                                                  results[0].boxes.conf, 
                                                  results[0].boxes.cls):
                            predicted_class = model.names[int(cls)]
                            confidence = float(conf)
                            
                            results_summary[gesture]['total'] += 1
                            results_summary[gesture]['confidences'].append(confidence)
                            results_summary[gesture]['predicted'][predicted_class] += 1
                            total_predictions += 1
                            
                            if predicted_class.lower() == gesture.lower():
                                results_summary[gesture]['correct'] += 1
                                total_correct += 1
                except:
                    continue
        
        # Print results
        for gesture in test_gestures:
            stats = results_summary[gesture]
            
            if stats['total'] == 0:
                print(f"{gesture.upper():<12} {'N/A':<12} {'0':<12}")
                continue
            
            accuracy = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
            avg_conf = np.mean(stats['confidences']) if stats['confidences'] else 0
            
            print(f"{gesture.upper():<12} {accuracy:>6.1f}%{'':<5} {stats['total']:<12} {avg_conf:>6.2%}")
            total_tested += 1
        
        # Overall summary
        print("\n" + "─"*80)
        if total_predictions > 0:
            overall_accuracy = (total_correct / total_predictions) * 100
            print(f"OVERALL ACCURACY: {overall_accuracy:.1f}%")
            return overall_accuracy
        
        return 0
    
    def compare_models(self):
        """Compare old vs new model"""
        print("\n\n" + "="*80)
        print("COMPARISON: OLD MODEL vs NEW MODEL")
        print("="*80)
        
        old_accuracy = self.test_model_on_gestures(self.old_model, "OLD MODEL (finetuned_yolov8s.pt)")
        new_accuracy = self.test_model_on_gestures(self.new_model, "NEW MODEL (Fine-tuned v2)")
        
        # Show comparison
        print("\n\n" + "="*80)
        print("FINAL RESULTS")
        print("="*80)
        print()
        print(f"Old Model Accuracy: {old_accuracy:.1f}%")
        print(f"New Model Accuracy: {new_accuracy:.1f}%")
        print()
        
        improvement = new_accuracy - old_accuracy
        if improvement > 0:
            print(f"✅ IMPROVEMENT: +{improvement:.1f}%")
            print()
            print("Recommendation:")
            print(f"  → Deploy new model ✓")
            print(f"  → Improvement worth it! ({old_accuracy:.1f}% → {new_accuracy:.1f}%)")
        elif improvement == 0:
            print(f"⚠️  NO CHANGE: {improvement:.1f}%")
            print()
            print("Recommendation:")
            print(f"  → No significant improvement")
            print(f"  → Keep current model for now")
        else:
            print(f"❌ WORSE: {improvement:.1f}%")
            print()
            print("Recommendation:")
            print(f"  → Keep old model")
            print(f"  → Need more fine-tuning epochs")
        
        print()
        print("="*80)
        
        return old_accuracy, new_accuracy


def main():
    comparison = ModelComparison()
    
    if comparison.old_model_path and comparison.new_model_path:
        old_acc, new_acc = comparison.compare_models()
        
        # Additional info
        print("\nNext Steps:")
        if new_acc > old_acc:
            print("1. Copy new model to backend/:")
            print(f"   cp runs/detect/finetune_cdgjm_v2_20260208_011617/weights/best.pt backend/finetuned_yolov8s_improved.pt")
            print()
            print("2. Update backend/config.py:")
            print("   YOLO_MODEL_PATH: '../finetuned_yolov8s_improved.pt'")
            print()
            print("3. Restart backend server:")
            print("   cd backend && python main.py")
        else:
            print("Review fine-tuning strategy or increase epochs for next attempt")


if __name__ == "__main__":
    main()
