"""
Train YOLOv8 Hand Detection Model
Script untuk training YOLO model untuk hand detection
"""

from ultralytics import YOLO
from pathlib import Path
import yaml


def train_yolo_hand_detector():
    """
    Train YOLOv8 model untuk hand detection
    
    Requirements:
    - Dataset sudah di-download (run download_dataset.py first)
    - Dataset format: YOLO format dengan data.yaml
    """
    
    print("=" * 60)
    print("🚀 Training YOLOv8 Hand Detection Model")
    print("=" * 60)
    
    # Paths
    dataset_path = Path("backend/models/weights/dataset_yolo")
    data_yaml = dataset_path / "data.yaml"
    output_dir = Path("backend/models/weights/yolo_training")
    
    # Verify dataset exists
    if not data_yaml.exists():
        print(f"❌ Dataset not found: {data_yaml}")
        print("   Please run: python scripts/download_dataset.py first")
        return
    
    print(f"✅ Dataset found: {dataset_path}")
    
    # Load dataset config
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
        num_classes = data_config.get('nc', 1)
        class_names = data_config.get('names', ['hand'])
    
    print(f"📊 Dataset Info:")
    print(f"   Classes: {num_classes}")
    print(f"   Names: {class_names}")
    
    # Initialize YOLO model
    # Options: yolov8n (nano), yolov8s (small), yolov8m (medium), yolov8l (large)
    # Nano is fastest, Large is most accurate
    model_size = 'n'  # 'n', 's', 'm', 'l', 'x'
    
    print(f"\n🔧 Initializing YOLOv8{model_size} model...")
    model = YOLO(f'yolov8{model_size}.pt')  # Load pretrained weights
    
    # Training parameters
    training_params = {
        'data': str(data_yaml),
        'epochs': 100,              # Number of training epochs
        'imgsz': 640,               # Input image size
        'batch': 16,                # Batch size (adjust based on GPU memory)
        'patience': 20,             # Early stopping patience
        'save': True,               # Save checkpoints
        'device': 0,                # GPU device (0 for first GPU, 'cpu' for CPU)
        'workers': 8,               # Number of worker threads
        'project': str(output_dir), # Output directory
        'name': 'hand_detection',   # Experiment name
        'exist_ok': True,           # Overwrite existing
        'pretrained': True,         # Use pretrained weights
        'optimizer': 'SGD',         # Optimizer (SGD, Adam, AdamW)
        'lr0': 0.01,               # Initial learning rate
        'momentum': 0.937,          # Momentum
        'weight_decay': 0.0005,     # Weight decay
        'warmup_epochs': 3,         # Warmup epochs
        'cos_lr': True,             # Use cosine LR scheduler
        'augment': True,            # Use data augmentation
        'mosaic': 1.0,              # Mosaic augmentation probability
        'mixup': 0.1,               # Mixup augmentation probability
        'hsv_h': 0.015,             # HSV-Hue augmentation
        'hsv_s': 0.7,               # HSV-Saturation augmentation
        'hsv_v': 0.4,               # HSV-Value augmentation
        'degrees': 10.0,            # Rotation augmentation
        'translate': 0.1,           # Translation augmentation
        'scale': 0.5,               # Scale augmentation
        'fliplr': 0.5,              # Horizontal flip probability
    }
    
    print("\n📋 Training Configuration:")
    for key, value in training_params.items():
        print(f"   {key}: {value}")
    
    print("\n🔥 Starting training...")
    print("=" * 60)
    
    # Train model
    results = model.train(**training_params)
    
    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print("=" * 60)
    
    # Evaluate on validation set
    print("\n📊 Evaluating on validation set...")
    metrics = model.val()
    
    print(f"\n🎯 Results:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")
    
    # Save final model
    final_model_path = Path("backend/models/weights/yolo_hand_best.pt")
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Copy best weights
    best_weights = output_dir / 'hand_detection' / 'weights' / 'best.pt'
    if best_weights.exists():
        import shutil
        shutil.copy(best_weights, final_model_path)
        print(f"\n✅ Best model saved to: {final_model_path}")
    
    print("\n" + "=" * 60)
    print("🎉 YOLOv8 Hand Detection training complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Test the model: python scripts/test_yolo.py")
    print("2. Train gesture classifier: python scripts/train_classifier.py")
    print("=" * 60)


def resume_training(checkpoint_path: str):
    """Resume training dari checkpoint"""
    
    print(f"🔄 Resuming training from: {checkpoint_path}")
    
    model = YOLO(checkpoint_path)
    
    # Resume dengan parameter yang sama
    results = model.train(resume=True)
    
    print("✅ Training resumed and completed!")


if __name__ == "__main__":
    import sys
    
    print("YOLOv8 Hand Detection Training")
    print("=" * 60)
    
    if len(sys.argv) > 1 and sys.argv[1] == '--resume':
        if len(sys.argv) < 3:
            print("Usage: python train_yolo.py --resume <checkpoint_path>")
        else:
            resume_training(sys.argv[2])
    else:
        train_yolo_hand_detector()
