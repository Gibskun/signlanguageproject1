"""
Training Script for BISINDO Sign Language Dataset
Train YOLOv8s model using GPU with the dataset folder
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import multiprocessing

# Fix for Python 3.13+ multiprocessing issue on Windows
if __name__ == '__main__':
    multiprocessing.freeze_support()

    print("=" * 80)
    print("🚀 TRAINING YOLOV8s - BISINDO SIGN LANGUAGE DATASET")
    print("=" * 80)
    
    # Dataset configuration
    dataset_path = Path("dataset")
    data_yaml = dataset_path / "data.yaml"
    
    # Verify dataset exists
    if not data_yaml.exists():
        print(f"❌ Dataset not found: {data_yaml}")
        print("   Please ensure the dataset folder contains data.yaml")
        exit(1)
    
    print(f"✅ Dataset found: {data_yaml}")
    
    # Check GPU availability
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🖥️  GPU: {gpu_name} ({gpu_mem:.1f}GB)")
        print(f"    CUDA Version: {torch.version.cuda}")
    else:
        print("⚠️  No GPU detected! Training will use CPU (very slow)")
        response = input("Continue with CPU? (y/n): ")
        if response.lower() != 'y':
            print("Training cancelled.")
            exit(0)
    
    # Initialize YOLOv8s model
    print("\n📦 Loading YOLOv8s (Small) pretrained model...")
    model = YOLO("yolov8s.pt")
    
    # Training configuration
    print("\n⚙️  Training Configuration:")
    print("   • Model: YOLOv8s (Small)")
    print("   • Dataset: 58 BISINDO gesture classes")
    print("   • Epochs: 100")
    print("   • Batch Size: 16")
    print("   • Image Size: 640x640")
    print("   • Optimizer: auto (AdamW/SGD)")
    print("   • Device:", "GPU" if device == 0 else "CPU")
    print("   • Workers: 8")
    print("   • Patience: 50 (early stopping)")
    print("   • Data Augmentation: Enabled (mosaic, mixup, copy-paste)")
    print("   • Mixed Precision: Enabled (AMP)")
    print("   • Deterministic Mode: Enabled")
    
    print("\n🚀 Starting Training...")
    print("=" * 80)
    
    try:
        results = model.train(
            data=str(data_yaml),
            epochs=100,              # jumlah epoch
            imgsz=640,               # ukuran gambar
            batch=16,                # batch size (sesuaikan dengan VRAM GPU)
            device=device,           # gunakan GPU jika tersedia
            workers=4,               # jumlah workers untuk data loading
            patience=50,             # early stopping patience
            save=True,               # simpan checkpoint
            project="runs/detect",   # folder output
            name="bisindo_yolov8s",  # nama experiment
            exist_ok=True,           # overwrite jika sudah ada
            pretrained=True,         # gunakan pretrained weights
            optimizer='auto',        # optimizer otomatis (AdamW/SGD)
            verbose=True,            # tampilkan detail training
            seed=0,                  # random seed untuk reproducibility
            deterministic=True,      # deterministic mode
            single_cls=False,        # multi-class detection
            rect=False,              # rectangular training
            cos_lr=False,            # cosine learning rate scheduler
            close_mosaic=10,         # disable mosaic augmentation di 10 epoch terakhir
            amp=True,                # Automatic Mixed Precision (lebih cepat di GPU)
            fraction=1.0,            # gunakan 100% data
            profile=False,           # profiling
            freeze=None,             # freeze layers (None = tidak freeze)
            # Learning rate
            lr0=0.01,                # initial learning rate
            lrf=0.01,                # final learning rate (lr0 * lrf)
            momentum=0.937,          # SGD momentum/Adam beta1
            weight_decay=0.0005,     # optimizer weight decay
            warmup_epochs=3.0,       # warmup epochs
            warmup_momentum=0.8,     # warmup initial momentum
            warmup_bias_lr=0.1,      # warmup initial bias lr
            # Augmentation
            hsv_h=0.015,             # image HSV-Hue augmentation
            hsv_s=0.7,               # image HSV-Saturation augmentation
            hsv_v=0.4,               # image HSV-Value augmentation
            degrees=10,              # image rotation (+/- deg)
            translate=0.1,           # image translation (+/- fraction)
            scale=0.5,               # image scale (+/- gain)
            shear=2.0,               # image shear (+/- deg)
            perspective=0.0005,      # image perspective (+/- fraction)
            flipud=0.0,              # image flip up-down (probability)
            fliplr=0.5,              # image flip left-right (probability)
            mosaic=1.0,              # image mosaic (probability)
            mixup=0.1,               # image mixup (probability)
            copy_paste=0.1,          # segment copy-paste (probability)
        )
        
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
        # Print results location
        save_dir = Path(results.save_dir)
        print(f"\n📁 Results saved to: {save_dir}")
        print(f"   • Best model: {save_dir / 'weights' / 'best.pt'}")
        print(f"   • Last model: {save_dir / 'weights' / 'last.pt'}")
        print(f"   • Training plots: {save_dir}")
        
        # Print final metrics
        print("\n📊 Final Metrics:")
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            if 'metrics/mAP50(B)' in metrics:
                print(f"   • mAP50: {metrics['metrics/mAP50(B)']:.4f}")
            if 'metrics/mAP50-95(B)' in metrics:
                print(f"   • mAP50-95: {metrics['metrics/mAP50-95(B)']:.4f}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
        print("   Partial results may be saved in runs/detect/yolov8s_bisindo/")
        
    except Exception as e:
        print(f"\n\n❌ Training failed with error:")
        print(f"   {str(e)}")
        raise
        
    print("\n" + "=" * 80)
