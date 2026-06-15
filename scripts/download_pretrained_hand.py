"""
Download pretrained hand detection model
Using ultralytics hand detection model
"""

import urllib.request
import os
from pathlib import Path

def download_hand_model():
    """Try using Roboflow hand detection model"""
    from roboflow import Roboflow
    
    # Output path
    output_dir = Path("backend/models/weights")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔍 Downloading pretrained hand detection model from Roboflow...")
    
    try:
        # Use public hand detection dataset from Roboflow Universe
        rf = Roboflow(api_key="CnMrAyFpuJoZ4lthHUYH")
        
        # Public hand detection project
        project = rf.workspace("roboflow-100").project("hand-detection-fuao9")
        version = project.version(1)
        dataset = version.download("yolov8", location=str(output_dir / "hand_detection_public"))
        
        print("✅ Dataset downloaded successfully!")
        print(f"   Location: {dataset.location}")
        
        # Now train a quick model on this dataset or use their model
        from ultralytics import YOLO
        
        print("📦 Training quick hand detection model...")
        model = YOLO("yolov8n.pt")
        
        # Quick training - just 50 epochs
        results = model.train(
            data=f"{dataset.location}/data.yaml",
            epochs=50,
            imgsz=640,
            batch=16,
            device=0,
            project="runs/hand_detect",
            name="pretrained"
        )
        
        # Copy best model
        import shutil
        best_model = Path("runs/hand_detect/pretrained/weights/best.pt")
        if best_model.exists():
            current_model = output_dir / "yolo_hand_detector.pt"
            
            # Backup old model
            if current_model.exists():
                backup = output_dir / "yolo_hand_detector_old.pt"
                if backup.exists():
                    backup.unlink()
                current_model.rename(backup)
                print(f"   Backed up old model")
            
            shutil.copy(best_model, current_model)
            print(f"✅ New hand detection model ready!")
            return True
        else:
            print("❌ Training failed")
            return False
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        return False

if __name__ == "__main__":
    download_hand_model()
