"""
Train YOLO with BISINDOv2 dataset (same as GitHub project)
Using the same parameters that gave 99.18% mAP50

Dataset: 3.2k images, 36 classes
Model: YOLOv8s (11.1M parameters)
Parameters: 25 epochs, imgsz=800 (same as GitHub)
"""
from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print("="*70)
    print("TRAINING YOLO WITH BISINDOv2 DATASET")
    print("="*70)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"\n✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("\n❌ CUDA not available - training will be slow!")
    
    # Dataset info
    dataset_yaml = "BISINDOv2-1/data.yaml"
    print(f"\n📁 Dataset: {dataset_yaml}")
    print(f"   - Train: 2,661 images")
    print(f"   - Valid: 572 images")
    print(f"   - Classes: 36 (A-Z + words)")
    
    # Model info
    print(f"\n🤖 Model: YOLOv8s (11.1M parameters)")
    print(f"   Image size: 800x800 (same as GitHub)")
    print(f"   Epochs: 25 (same as GitHub)")
    print(f"   Target mAP50: >99% (GitHub achieved 99.18%)")
    
    # Initialize model
    print(f"\n⏳ Loading YOLOv8s...")
    model = YOLO("yolov8s.pt")
    
    # Training parameters (matching GitHub project)
    print(f"\n⏳ Starting training...")
    print(f"   Estimated time: ~8-12 hours (25 epochs)")
    print(f"   Save to: runs/detect/bisindov2_25ep")
    print()
    
    # Train with GitHub's parameters
    results = model.train(
        data=dataset_yaml,
        epochs=25,
        imgsz=800,              # GitHub used 800x800
        batch=16,               # Adjust based on VRAM
        device=0,               # Use GPU
        workers=0,              # Windows compatibility
        project="runs/detect",
        name="bisindov2_25ep",
        exist_ok=True,
        
        # Standard hyperparameters
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        
        # Other settings
        patience=100,
        save=True,
        save_period=5,
        cache=False,
        val=True,
        plots=True,
        verbose=True
    )
    
    # Print final results
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
    print(f"Best mAP50:        {results.results_dict['metrics/mAP50(B)']:.4f} ({results.results_dict['metrics/mAP50(B)']*100:.2f}%)")
    print(f"Best mAP50-95:     {results.results_dict['metrics/mAP50-95(B)']:.4f} ({results.results_dict['metrics/mAP50-95(B)']*100:.2f}%)")
    print(f"Best Precision:    {results.results_dict['metrics/precision(B)']:.4f} ({results.results_dict['metrics/precision(B)']*100:.2f}%)")
    print(f"Best Recall:       {results.results_dict['metrics/recall(B)']:.4f} ({results.results_dict['metrics/recall(B)']*100:.2f}%)")
    print("="*70)
    print(f"\n📁 Model saved to: runs/detect/bisindov2_25ep/weights/best.pt")
    print(f"\n🎯 Target comparison:")
    print(f"   GitHub model:  mAP50 = 99.18%")
    print(f"   Our model:     mAP50 = {results.results_dict['metrics/mAP50(B)']*100:.2f}%")
    
    if results.results_dict['metrics/mAP50(B)'] > 0.90:
        print(f"\n✅ SUCCESS: Achieved >90% mAP50!")
    elif results.results_dict['metrics/mAP50(B)'] > 0.70:
        print(f"\n⚠️  MODERATE: mAP50 is 70-90%, needs improvement")
    else:
        print(f"\n❌ POOR: mAP50 < 70%, investigation needed")
