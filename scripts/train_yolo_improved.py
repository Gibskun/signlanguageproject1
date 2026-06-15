"""
Improved Training Script for YOLO Hand Detection
Training dengan parameter yang lebih baik untuk accuracy tinggi
"""

from ultralytics import YOLO
from pathlib import Path
import torch

# Fix for Python 3.13+ multiprocessing issue on Windows
import multiprocessing
if __name__ == '__main__':
    multiprocessing.freeze_support()


def train_yolo_improved():
    """Train YOLO dengan improved parameters"""
    
    print("=" * 70)
    print("🚀 YOLO HAND DETECTION - IMPROVED TRAINING")
    print("=" * 70)
    
    # Dataset path
    dataset_path = Path("backend/models/weights/dataset_yolo")
    data_yaml = dataset_path / "data.yaml"
    
    if not data_yaml.exists():
        print(f"❌ Dataset not found: {data_yaml}")
        print("   Run: python scripts/download_dataset.py first")
        return False
    
    print(f"✅ Dataset: {dataset_path}")
    
    # Check GPU
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🖥️  GPU: {gpu_name} ({gpu_mem:.1f}GB)")
    else:
        print("⚠️  Using CPU (will be VERY slow!)")
    
    # Use YOLOv8 SMALL for better accuracy
    print("\n📦 Loading YOLOv8s (Small - Better Accuracy)...")
    model = YOLO("yolov8s.pt")
    
    # Improved training configuration
    print("\n⚙️  Training Configuration:")
    print("   • Model: YOLOv8s (Small)")
    print("   • Epochs: 50 (Phase 1 - Testing)")
    print("   • Batch Size: 16")
    print("   • Image Size: 640")
    print("   • Optimizer: AdamW (better than SGD)")
    print("   • Augmentation: Enabled (mixup, mosaic, flip)")
    print("   • Multi-scale: Enabled")
    print("   • Cosine LR: Enabled")
    print("   • Patience: 50 epochs")
    
    print("\n🚀 Starting Training Phase 1 (50 epochs, ~25-30 hours)...")
    print("=" * 70)
    
    results = model.train(
        data=str(data_yaml),
        epochs=50,               # Phase 1: 50 epochs first
        imgsz=640,
        batch=16,
        workers=0,               # Disable multiprocessing workers for Windows Python 3.13+
        device=device,
        project="runs/detect_improved",
        name="phase1_50ep",
        patience=50,             # Full phase patience
        save=True,
        save_period=5,           # Save checkpoint every 5 epochs
        optimizer="AdamW",       # Better optimizer
        cos_lr=True,            # Cosine learning rate
        multi_scale=True,       # Multi-scale training
        # Augmentation parameters
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,            # Rotation augmentation
        translate=0.1,
        scale=0.5,
        fliplr=0.5,              # Horizontal flip
        mosaic=1.0,              # Mosaic augmentation
        mixup=0.1,               # Mixup augmentation
        copy_paste=0.1,
        # Other settings
        exist_ok=True,
        pretrained=True,
        amp=True,
        val=True,
        plots=True,
        verbose=True
    )
    
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    
    # Get best model path
    best_model = Path("runs/detect/improved/weights/best.pt")
    output_model = Path("backend/models/weights/yolo_hand_detector_improved.pt")
    
    if best_model.exists():
        import shutil
        # Backup old model
        old_model = Path("backend/models/weights/yolo_hand_detector.pt")
        if old_model.exists():
            backup = Path("backend/models/weights/yolo_hand_detector_old.pt")
            shutil.copy(old_model, backup)
            print(f"📦 Backed up old model to: {backup.name}")
        
        # Copy new model
        shutil.copy(best_model, old_model)
        shutil.copy(best_model, output_model)
        print(f"✅ New model saved to: {old_model.name}")
        print(f"✅ Improved model saved to: {output_model.name}")
        
        # Print metrics
        print("\n📊 Final Metrics:")
        print(f"   Results saved in: runs/detect/improved/")
        print(f"   Check: runs/detect/improved/results.png")
        
        return True
    else:
        print("❌ Training failed - best model not found")
        return False


if __name__ == "__main__":
    success = train_yolo_improved()
    if success:
        print("\n🎉 YOLO training berhasil!")
        print("   Sekarang jalankan: python scripts/train_classifier_improved.py")
    else:
        print("\n❌ Training gagal. Periksa error di atas.")
