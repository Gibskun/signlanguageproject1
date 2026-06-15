"""
Download pretrained hand detection model from Roboflow Universe
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from roboflow import Roboflow

def download_roboflow_model():
    """Download hand detection model from Roboflow Universe"""
    
    print("=" * 60)
    print("DOWNLOADING ROBOFLOW HAND DETECTION MODEL")
    print("=" * 60)
    print()
    
    # Model info
    workspace = "qadrdellosontipeduph"
    project = "hand-detection-dro1h"
    version = 1
    model_name = "hand_detection_roboflow"
    
    print(f"Model: {workspace}/{project}")
    print(f"Version: {version}")
    print(f"Metrics: mAP50 96.4%, Precision 96.3%, Recall 92.7%")
    print(f"Classes: Hand, Tangan (2 classes)")
    print()
    
    # Output path
    weights_dir = project_root / "backend" / "models" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Roboflow...")
        # Using our existing API key
        rf = Roboflow(api_key="CnMrAyFpuJoZ4lthHUYH")
        
        print(f"Accessing workspace: {workspace}")
        workspace_obj = rf.workspace(workspace)
        
        print(f"Accessing project: {project}")
        project_obj = workspace_obj.project(project)
        
        print(f"Getting model version: {version}")
        model = project_obj.version(version).model
        
        print()
        print("Downloading model weights...")
        print("This may take a few minutes depending on your internet speed...")
        print()
        
        # Download in YOLOv8 format
        dataset = project_obj.version(version).download("yolov8", location=str(weights_dir / "roboflow_hand_detection"))
        
        print()
        print("✅ Model downloaded successfully!")
        print(f"📁 Location: {weights_dir / 'roboflow_hand_detection'}")
        print()
        
        # Check for weights file
        download_dir = weights_dir / "roboflow_hand_detection"
        if download_dir.exists():
            yaml_file = download_dir / "data.yaml"
            if yaml_file.exists():
                print(f"✅ Found data.yaml: {yaml_file}")
                
                # Read and display yaml content
                with open(yaml_file, 'r') as f:
                    print("\nDataset configuration:")
                    print(f.read())
        
        print()
        print("=" * 60)
        print("NEXT STEPS")
        print("=" * 60)
        print("1. Run validation script to test model on our dataset")
        print("2. Command: python scripts/validate_roboflow_model.py")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading model: {str(e)}")
        print()
        print("Troubleshooting:")
        print("1. Check internet connection")
        print("2. Verify Roboflow API key is valid")
        print("3. Check if model is publicly accessible")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = download_roboflow_model()
    
    if success:
        print("\n✅ Download completed successfully")
        sys.exit(0)
    else:
        print("\n❌ Download failed")
        sys.exit(1)
