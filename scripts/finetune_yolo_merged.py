"""
Fine-tuning Script untuk YOLO dengan Merged Dataset
Menggabungkan dataset lama dan dataset baru untuk menambah jenis sign language
"""

import os
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
import multiprocessing

# Fix for Python 3.13+ multiprocessing issue on Windows
if __name__ == '__main__':
    multiprocessing.freeze_support()


def setup_dataset_paths():
    """Setup dataset paths dan validasi"""
    dataset_root = Path("dataset")
    
    required_dirs = [
        dataset_root / "train" / "images",
        dataset_root / "train" / "labels",
        dataset_root / "valid" / "images",
        dataset_root / "valid" / "labels",
        dataset_root / "test" / "images",
        dataset_root / "test" / "labels",
    ]
    
    print("📊 Validasi Dataset Structure:")
    for dir_path in required_dirs:
        if dir_path.exists():
            num_files = len(list(dir_path.glob("*.*")))
            print(f"   ✅ {dir_path.relative_to(dataset_root)} - {num_files} files")
        else:
            print(f"   ❌ {dir_path.relative_to(dataset_root)} - NOT FOUND")
            return False
    
    return dataset_root


def load_pretrained_model(model_path: str = "model_fix.pt"):
    """Load pretrained YOLO model untuk transfer learning"""
    print(f"\n📦 Loading Base Model: {model_path}")
    
    try:
        model = YOLO(model_path)
        print(f"   ✅ Model loaded successfully")
        print(f"   Note: Fine-tuning from existing model_fix.pt")
        print(f"   This will retain knowledge from previous training!")
        return model
    except Exception as e:
        print(f"   ❌ Failed to load model: {e}")
        return None


def finetune_yolo(model, data_yaml_path, epochs=100, batch_size=16):
    """
    Fine-tune YOLO model dengan merged dataset
    
    Args:
        model: YOLO model object
        data_yaml_path: Path ke data.yaml
        epochs: Jumlah epoch training
        batch_size: Batch size untuk training
    """
    print("\n" + "=" * 70)
    print("🚀 YOLO FINE-TUNING - MERGED DATASET")
    print("=" * 70)
    
    # Check GPU availability
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"\n🖥️  GPU: {gpu_name} ({gpu_mem:.1f}GB)")
    else:
        print(f"\n⚠️  Using CPU (VERY SLOW! Recommended to use GPU)")
    
    # Training configuration
    print("\n⚙️  Fine-tuning Configuration:")
    print(f"   • Base Model: model_fix.pt (BISINDO 36 classes)")
    print(f"   • Fine-tune to: 55 classes (36 old + 19 new)")
    print(f"   • Epochs: {epochs}")
    print(f"   • Batch Size: {batch_size}")
    print(f"   • Image Size: 640")
    print(f"   • Device: {'GPU' if device == 0 else 'CPU'}")
    print(f"   • Dataset: Merged (old + new)")
    print(f"   • Learning Rate: Auto")
    print(f"   • Augmentation: Enabled")
    print(f"   • Optimizer: AdamW")
    print(f"   • Transfer Learning: Keep existing knowledge + learn new classes")
    
    print("\n🎯 Starting Fine-tuning...")
    print(f"   Data config: {data_yaml_path}")
    print("=" * 70)
    
    try:
        # Fine-tune dengan parameter yang optimal untuk transfer learning
        results = model.train(
            data=str(data_yaml_path),
            epochs=epochs,
            imgsz=640,
            batch=batch_size,
            device=device,
            workers=0,  # Disable multiprocessing workers untuk Windows Python 3.13+
            
            # Project settings
            project="runs/finetune_merged",
            name=f"merged_dataset_{epochs}ep",
            exist_ok=True,
            
            # Training parameters untuk transfer learning
            lr0=0.001,              # Lower learning rate untuk fine-tuning
            lrf=0.01,               # Final learning rate fraction
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=5.0,      # Warmup di awal training
            warmup_momentum=0.8,
            optimizer="AdamW",      # Better untuk fine-tuning
            cos_lr=True,            # Cosine learning rate schedule
            
            # Augmentation settings
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,           # Rotation
            translate=0.1,          # Translation
            scale=0.5,              # Scaling
            flipud=0.0,             # Vertical flip (disabled)
            fliplr=0.5,             # Horizontal flip (keep enabled untuk sign language)
            mosaic=1.0,             # Mosaic augmentation
            mixup=0.1,              # Mixup augmentation
            copy_paste=0.1,         # Copy-paste augmentation
            
            # Other settings
            patience=30,            # Early stopping patience
            save=True,              # Save model checkpoints
            save_period=5,          # Save checkpoint setiap 5 epoch
            amp=True,               # Automatic mixed precision
            val=True,               # Validate setiap epoch
            plots=True,             # Generate plots
            verbose=True,
            pretrained=True,        # Use pretrained weights
            cache=True,             # Cache dataset untuk speed
        )
        
        print("\n" + "=" * 70)
        print("✅ Fine-tuning Completed Successfully!")
        print("=" * 70)
        
        # Print hasil training
        if results is not None:
            print("\n📊 Training Results Summary:")
            print(f"   • Model saved to: runs/finetune_merged/merged_dataset_{epochs}ep/weights/")
            print(f"   • Best model: best.pt")
            print(f"   • Last model: last.pt")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Fine-tuning failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def validate_model(model, data_yaml_path):
    """Validasi model setelah fine-tuning"""
    print("\n" + "=" * 70)
    print("🔍 VALIDATING FINE-TUNED MODEL")
    print("=" * 70)
    
    try:
        val_results = model.val(data=str(data_yaml_path))
        print("\n✅ Validation completed!")
        return val_results
    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        return None


def test_model(model, data_yaml_path):
    """Test model dengan test set"""
    print("\n" + "=" * 70)
    print("🧪 TESTING FINE-TUNED MODEL")
    print("=" * 70)
    
    try:
        # YOLO test menggunakan val dataset secara default
        # Untuk test dataset terpisah, kita perlu modify data.yaml sementara
        results = model.val(data=str(data_yaml_path))
        print("\n✅ Test completed!")
        return results
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        return None


def main():
    """Main function"""
    print("\n" + "=" * 70)
    print("🔧 YOLO FINE-TUNING WITH MERGED DATASET")
    print("=" * 70)
    
    # Setup dataset
    print("\n1️⃣  Setting up dataset...")
    dataset_root = setup_dataset_paths()
    if not dataset_root:
        print("❌ Dataset setup failed!")
        return False
    
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        return False
    
    print(f"✅ Dataset ready at: {dataset_root}")
    
    # Load pretrained model
    print("\n2️⃣  Loading base model (model_fix.pt)...")
    model = load_pretrained_model("model_fix.pt")
    if model is None:
        return False
    
    # Fine-tune model
    print("\n3️⃣  Fine-tuning model with merged dataset...")
    
    # Untuk fine-tuning, gunakan:
    # - Epochs yang lebih sedikit dibanding training dari scratch
    # - Learning rate yang lebih rendah
    # - Batch size yang lebih kecil jika GPU memiliki memory terbatas
    
    results = finetune_yolo(
        model=model,
        data_yaml_path=data_yaml,
        epochs=100,         # Fine-tuning biasanya cukup 50-100 epoch
        batch_size=16       # Sesuaikan dengan GPU memory Anda
    )
    
    if results is None:
        print("❌ Fine-tuning failed!")
        return False
    
    # Validate dan Test
    print("\n4️⃣  Validating and testing model...")
    val_results = validate_model(model, data_yaml)
    
    # Print summary
    print("\n" + "=" * 70)
    print("✅ FINE-TUNING PROCESS COMPLETE!")
    print("=" * 70)
    print("\n📁 Output locations:")
    print("   • Trained model: runs/finetune_merged/merged_dataset_100ep/weights/best.pt")
    print("   • Logs & plots: runs/finetune_merged/merged_dataset_100ep/")
    print("\n💡 Next steps:")
    print("   1. Gunakan best.pt sebagai model baru untuk inference")
    print("   2. Update YOLO_MODEL_PATH di config.py")
    print("   3. Test dengan webcam menggunakan: python scripts/test_webcam.py")
    print("   4. Deploy ke production")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
