"""
Validate Roboflow hand detection model on our BISINDO dataset
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from ultralytics import YOLO
import torch
import yaml

def validate_roboflow_model():
    """Validate the downloaded Roboflow model on our dataset"""
    
    print("=" * 60)
    print("VALIDATING ROBOFLOW HAND DETECTION MODEL")
    print("=" * 60)
    
    # Paths
    roboflow_dir = project_root / "backend" / "models" / "weights" / "roboflow_hand_detection"
    roboflow_yaml = roboflow_dir / "data.yaml"
    our_data_yaml = project_root / "backend" / "models" / "weights" / "dataset_yolo" / "data.yaml"
    
    # Check files exist
    if not roboflow_dir.exists():
        print(f"❌ Roboflow model not found: {roboflow_dir}")
        print("Please run: python scripts/download_roboflow_model.py")
        return False
    
    if not our_data_yaml.exists():
        print(f"❌ Our dataset not found: {our_data_yaml}")
        return False
    
    print(f"✅ Roboflow model: {roboflow_dir}")
    print(f"✅ Our dataset: {our_data_yaml}")
    print()
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()
    
    try:
        # Load Roboflow model info
        print("Loading Roboflow model configuration...")
        with open(roboflow_yaml, 'r') as f:
            roboflow_config = yaml.safe_load(f)
        
        print(f"Roboflow classes: {roboflow_config.get('names', [])}")
        print()
        
        # Find model weights (look for best.pt or weights in the directory)
        model_weights = None
        possible_locations = [
            roboflow_dir / "weights" / "best.pt",
            roboflow_dir / "best.pt",
            roboflow_dir / "weights" / "last.pt",
            roboflow_dir / "last.pt",
        ]
        
        for loc in possible_locations:
            if loc.exists():
                model_weights = loc
                break
        
        if not model_weights:
            # Try to find any .pt file
            pt_files = list(roboflow_dir.rglob("*.pt"))
            if pt_files:
                model_weights = pt_files[0]
        
        if not model_weights:
            print("❌ No model weights found (.pt file)")
            print("Roboflow might not have included pre-trained weights.")
            print("We need to train the model or use API inference.")
            print()
            print("Alternative: Using YOLOv8 pretrained on COCO dataset...")
            print("This model can detect hands as 'person' class.")
            return "no_weights"
        
        print(f"✅ Model weights: {model_weights}")
        print()
        
        # Load model
        print("Loading model...")
        model = YOLO(str(model_weights))
        print(f"✅ Model loaded successfully")
        print(f"Model type: {model.task}")
        print()
        
        # Validate
        print("Running validation on our BISINDO dataset...")
        print("This will take 5-10 minutes...")
        print("-" * 60)
        
        results = model.val(
            data=str(our_data_yaml),
            imgsz=640,
            batch=8,
            conf=0.25,
            iou=0.6,
            device=device,
            plots=True,
            save_json=False,
            project=str(project_root / "runs" / "validate_roboflow"),
            name="hand_detection",
            exist_ok=True
        )
        
        print()
        print("=" * 60)
        print("VALIDATION RESULTS")
        print("=" * 60)
        
        # Extract metrics
        metrics = results.results_dict
        
        # Print key metrics
        print(f"\n📊 Key Metrics:")
        print(f"  • Precision:    {metrics.get('metrics/precision(B)', 0):.4f} ({metrics.get('metrics/precision(B)', 0)*100:.2f}%)")
        print(f"  • Recall:       {metrics.get('metrics/recall(B)', 0):.4f} ({metrics.get('metrics/recall(B)', 0)*100:.2f}%)")
        print(f"  • mAP50:        {metrics.get('metrics/mAP50(B)', 0):.4f} ({metrics.get('metrics/mAP50(B)', 0)*100:.2f}%)")
        print(f"  • mAP50-95:     {metrics.get('metrics/mAP50-95(B)', 0):.4f} ({metrics.get('metrics/mAP50-95(B)', 0)*100:.2f}%)")
        
        # Evaluation
        mAP50 = metrics.get('metrics/mAP50(B)', 0)
        recall = metrics.get('metrics/recall(B)', 0)
        
        print()
        print("=" * 60)
        print("EVALUATION")
        print("=" * 60)
        
        if mAP50 >= 0.30:
            print("✅ EXCELLENT - Model works well on our dataset!")
            print(f"   mAP50 = {mAP50*100:.2f}% (Target: ≥30%)")
            recommendation = "use_roboflow"
        elif mAP50 >= 0.15:
            print("⚠️  MODERATE - Model might work")
            print(f"   mAP50 = {mAP50*100:.2f}% (Target: ≥30%)")
            recommendation = "test_more"
        else:
            print("❌ POOR - Model not suitable")
            print(f"   mAP50 = {mAP50*100:.2f}% (Target: ≥30%)")
            recommendation = "train_own"
        
        print()
        print("📁 Results saved to:")
        print(f"   {project_root / 'runs' / 'validate_roboflow' / 'hand_detection'}")
        print()
        
        # Recommendation
        print("=" * 60)
        print("RECOMMENDATION")
        print("=" * 60)
        
        if recommendation == "use_roboflow":
            print("✅ Use Roboflow model + Train BISINDO classifier")
            print("   Next steps:")
            print("   1. Copy model to backend/models/weights/")
            print("   2. Update config.py YOLO_MODEL_PATH")
            print("   3. Train gesture classifier (~3 hours)")
            print(f"   Total time: ~3-4 hours")
        elif recommendation == "test_more":
            print("⚠️  Test with real inference first")
            print("   If detection works → use Roboflow model")
            print("   If detection poor → train own model (27.5 hours)")
        else:
            print("❌ Train own YOLO model")
            print("   Reason: Roboflow model doesn't work on our dataset")
            print("   Command: python scripts/train_yolo_improved.py")
            print(f"   Total time: ~30 hours")
        
        print("=" * 60)
        
        return recommendation
        
    except Exception as e:
        print(f"\n❌ Error during validation: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    result = validate_roboflow_model()
    
    if result and result != "no_weights":
        print("\n✅ Validation completed successfully")
        sys.exit(0)
    else:
        print("\n❌ Validation failed or no weights available")
        sys.exit(1)
