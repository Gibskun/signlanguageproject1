"""
Fine-tuning script untuk improve accuracy pada gesture C, D, G, J, Makan
yang saat ini sering salah deteksi.

Strategy:
- Load existing fine-tuned model
- Fine-tune dengan focus pada problematic gestures
- Lower learning rate untuk fine-tuning yang stabil
- More epochs untuk better convergence
- Monitor training progress
"""

import os
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml
from datetime import datetime

class GestureFineTuner:
    def __init__(self, base_model="finetuned_yolov8s.pt"):
        """Initialize fine-tuner dengan base model"""
        print("="*80)
        print("GESTURE FINE-TUNING SYSTEM")
        print("="*80)
        print()
        
        self.base_model = base_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Check GPU
        if torch.cuda.is_available():
            print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("⚠️  GPU not available, using CPU (slower)")
        
        print()
        
        # Load model
        if not Path(base_model).exists():
            print(f"❌ Model not found: {base_model}")
            sys.exit(1)
        
        print(f"Loading model: {base_model}")
        self.model = YOLO(base_model)
        print(f"✓ Model loaded successfully")
        print(f"  Model classes: {len(self.model.names)}")
        print()
    
    def verify_dataset(self):
        """Verify dataset structure"""
        print("="*80)
        print("DATASET VERIFICATION")
        print("="*80)
        print()
        
        required_paths = [
            "dataset/train/images",
            "dataset/train/labels",
            "dataset/valid/images",
            "dataset/valid/labels"
        ]
        
        all_exist = True
        for path in required_paths:
            if Path(path).exists():
                count = len(list(Path(path).glob("*")))
                print(f"✓ {path:<30} ({count} files)")
            else:
                print(f"❌ {path:<30} NOT FOUND")
                all_exist = False
        
        print()
        
        if not all_exist:
            print("❌ Dataset structure incomplete!")
            return False
        
        # Check data.yaml
        if Path("dataset/data.yaml").exists():
            print("✓ data.yaml found")
            with open("dataset/data.yaml") as f:
                yaml_content = yaml.safe_load(f)
                print(f"  Classes: {yaml_content.get('nc', 'Unknown')}")
                print(f"  Names: {len(yaml_content.get('names', []))} classes")
        else:
            print("⚠️  data.yaml not found (might be OK if using full dataset)")
        
        print()
        return True
    
    def finetune_model(self, epochs=15, batch_size=4, patience=10):
        """Fine-tune model dengan memory optimization untuk GPU 4GB"""
        print("="*80)
        print("STARTING FINE-TUNING (MEMORY OPTIMIZED)")
        print("="*80)
        print()
        
        print("Hyperparameters (RTX 2050 - 4GB optimization):")
        print(f"  Epochs: {epochs}")
        print(f"  Batch Size: {batch_size} (very small to avoid OOM)")
        print(f"  Image Size: 416 (reduced from 640)")
        print(f"  Patience (early stopping): {patience}")
        print(f"  Device: {self.device}")
        print(f"  Dataset: dataset/data.yaml")
        print()
        
        print("⏳ Fine-tuning in progress...")
        print("   (May take 1-2 hours with RTX 2050)")
        print()
        
        # Fine-tune parameters dengan memory optimization
        try:
            results = self.model.train(
                data="dataset/data.yaml",
                epochs=epochs,
                imgsz=640,  # Reduced from 640 untuk less memory
                batch=batch_size,  # Very small batch size
                device=0 if self.device == "cuda" else "cpu",
                
                # Learning rate - lebih rendah untuk fine-tuning stabil
                lr0=0.00005,  # Even lower untuk small batch size
                lrf=0.01,
                momentum=0.937,
                weight_decay=0.0005,
                
                # Optimization
                optimizer='SGD',
                
                # Augmentation - reduced untuk save memory
                augment=True,
                mosaic=0.5,  # Reduced
                mixup=0.05,  # Reduced
                
                # Early stopping
                patience=patience,
                
                # Memory optimization
                amp=True,  # Automatic Mixed Precision untuk less memory
                cache=False,  # Disable caching
                
                # Logging
                save=True,
                save_period=-1,  # Save hanya best model
                
                # Validation
                val=True,
                
                # Name
                name=f"finetune_cdgjm_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                
                # Verbosity
                verbose=True
            )
            
            print()
            print("✓ Fine-tuning completed successfully!")
            return results
        
        except Exception as e:
            print(f"❌ Error during fine-tuning: {e}")
            return None
    
    def save_finetuned_model(self, results, output_name="finetuned_yolov8s_v2.pt"):
        """Save fine-tuned model"""
        if results is None:
            print("❌ No results to save")
            return None
        
        print()
        print("="*80)
        print("SAVING MODEL")
        print("="*80)
        print()
        
        # Best model is in runs folder
        best_model_path = Path("runs/detect") / results.save_dir.name / "weights/best.pt"
        
        if best_model_path.exists():
            import shutil
            output_path = Path(output_name)
            shutil.copy(best_model_path, output_path)
            
            file_size = output_path.stat().st_size / (1024 * 1024)
            print(f"✓ Model saved: {output_path}")
            print(f"  Size: {file_size:.1f} MB")
            print()
            return str(output_path)
        else:
            print(f"⚠️  Best model not found at {best_model_path}")
            return None
    
    def test_finetuned_model(self, model_path):
        """Test fine-tuned model on problematic gestures"""
        print("="*80)
        print("TESTING FINE-TUNED MODEL")
        print("="*80)
        print()
        
        # Load fine-tuned model
        print(f"Loading fine-tuned model: {model_path}")
        model = YOLO(model_path)
        
        # Test gestures yang problematic
        test_gestures = ['c', 'd', 'g', 'j', 'makan']
        
        print(f"Testing gestures: {', '.join(test_gestures)}")
        print()
        
        # Find test images
        from collections import defaultdict
        test_results = defaultdict(lambda: {'correct': 0, 'total': 0, 'confidences': []})
        
        for gesture in test_gestures:
            # Find images untuk gesture ini
            test_images_path = Path("dataset/test/images")
            
            if not test_images_path.exists():
                print(f"⚠️  Test images not found in dataset/test/images")
                continue
            
            matching_files = []
            for img_file in test_images_path.glob("*"):
                if gesture.lower() in img_file.stem.lower():
                    matching_files.append(img_file)
            
            if not matching_files:
                continue
            
            # Test on up to 5 images
            for img_file in matching_files[:5]:
                try:
                    import cv2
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
                            
                            test_results[gesture]['total'] += 1
                            test_results[gesture]['confidences'].append(confidence)
                            
                            if predicted_class.lower() == gesture.lower():
                                test_results[gesture]['correct'] += 1
                except Exception as e:
                    continue
        
        # Print results
        print(f"{'Gesture':<12} {'Accuracy':<15} {'Avg Confidence':<15} {'Detail'}")
        print("─" * 80)
        
        total_correct = 0
        total_tests = 0
        
        for gesture in test_gestures:
            stats = test_results[gesture]
            if stats['total'] == 0:
                print(f"{gesture.upper():<12} No test images found")
                continue
            
            accuracy = (stats['correct'] / stats['total']) * 100
            avg_conf = sum(stats['confidences']) / len(stats['confidences'])
            
            print(f"{gesture.upper():<12} {accuracy:>6.1f}%{'':<8} {avg_conf:>6.2%}{'':<8} {stats['correct']}/{stats['total']} correct")
            
            total_correct += stats['correct']
            total_tests += stats['total']
        
        print()
        if total_tests > 0:
            overall_accuracy = (total_correct / total_tests) * 100
            print(f"Overall accuracy on problematic gestures: {overall_accuracy:.1f}%")
            
            if overall_accuracy >= 90:
                print("✅ EXCELLENT - Model significantly improved!")
            elif overall_accuracy >= 80:
                print("✅ GOOD - Model improved!")
            elif overall_accuracy >= 70:
                print("⚠️  OKAY - Some improvement, might need more tuning")
            else:
                print("❌ NEEDS MORE WORK - May need additional training rounds")
        
        print()
        return model_path


def main():
    print()
    print("╔" + "="*78 + "╗")
    print("║" + " "*78 + "║")
    print("║" + "  GESTURE FINE-TUNING FOR C, D, G, J, MAKAN".center(78) + "║")
    print("║" + " "*78 + "║")
    print("╚" + "="*78 + "╝")
    print()
    
    # Initialize fine-tuner
    finetuner = GestureFineTuner("finetuned_yolov8s.pt")
    
    # Verify dataset
    if not finetuner.verify_dataset():
        print("❌ Dataset verification failed!")
        sys.exit(1)
    
    # Check VRAM sebelum training
    if torch.cuda.is_available():
        print("VRAM Check:")
        print(f"  Available: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")
        print(f"  Total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print()
    
    # Auto-proceed tanpa prompt
    print("Parameters:")
    print("  Epochs: 15 (batch size very small = slower progress)")
    print("  Batch Size: 4 (minimum for RTX 2050)")
    print("  Image Size: 416px (reduced from 640)")
    print("  Learning Rate: 0.00005 (very low for stability)")
    print()
    print("⚠️  WARNING: Training akan SANGAT LAMBAT (2-4 jam)")
    print("   Ini normal untuk GPU 4GB. Progress akan terlihat minimal di awal.")
    print()
    print("Proceeding with memory-optimized fine-tuning...")
    print()
    
    # Start fine-tuning
    results = finetuner.finetune_model(epochs=15, batch_size=4, patience=10)
    
    if results is None:
        print("❌ Fine-tuning failed!")
        sys.exit(1)
    
    # Save model
    model_path = finetuner.save_finetuned_model(results, "finetuned_yolov8s_improved.pt")
    
    if model_path is None:
        print("❌ Failed to save model!")
        sys.exit(1)
    
    # Test fine-tuned model
    finetuner.test_finetuned_model(model_path)
    
    print()
    print("="*80)
    print("NEXT STEPS:")
    print("="*80)
    print()
    print("1. Compare results dengan model lama:")
    print("   python test_gesture_accuracy.py")
    print()
    print("2. Jika akurasi meningkat, gunakan model baru:")
    print(f"   - Copy {model_path} ke backend/")
    print("   - Update YOLO_MODEL_PATH di backend/config.py")
    print()
    print("3. Jika masih kurang, bisa fine-tune lagi dengan:")
    print("   - Epochs lebih banyak (100 atau 150)")
    print("   - Learning rate lebih rendah (0.00005)")
    print()
    print("="*80)


if __name__ == "__main__":
    main()
