"""
Download & Prepare BISINDO Dataset dari Roboflow
Script untuk download dataset dan prepare untuk training
"""

import os
from roboflow import Roboflow
from pathlib import Path


def download_bisindo_dataset():
    """
    Download BISINDO dataset dari Roboflow
    
    Instructions:
    1. Buat account di roboflow.com
    2. Cari dataset "BISINDO" atau upload dataset sendiri
    3. Get API key dari account settings
    4. Replace API_KEY dan PROJECT_ID di bawah
    """
    
    # Configuration
    API_KEY = "CnMrAyFpuJoZ4lthHUYH"  # Ganti dengan API key Anda
    WORKSPACE = "dimas1-knn6t"        # Ganti dengan workspace name
    PROJECT_ID = "bisindo-yxcqo-yxyjj"         # Ganti dengan project ID
    VERSION = 1                          # Dataset version
    
    # Output directories
    YOLO_DIR = Path("backend/models/weights/dataset_yolo")
    CLASSIFIER_DIR = Path("backend/models/weights/dataset_classifier")
    
    print("=" * 60)
    print("🔽 Downloading BISINDO Dataset from Roboflow")
    print("=" * 60)
    
    # Initialize Roboflow
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT_ID)
    dataset = project.version(VERSION)
    
    # Download YOLO format (untuk hand detection)
    print("\n📦 Downloading YOLO format (Hand Detection)...")
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    dataset.download("yolov8", location=str(YOLO_DIR))
    print(f"✅ YOLO dataset saved to: {YOLO_DIR}")
    
    # Download image classification format (untuk gesture classification)
    print("\n📦 Downloading Classification format (Gesture Recognition)...")
    CLASSIFIER_DIR.mkdir(parents=True, exist_ok=True)
    
    # Note: Jika Roboflow project Anda sudah structured untuk classification,
    # gunakan format yang sesuai. Jika tidak, perlu manual preprocessing.
    try:
        dataset.download("folder", location=str(CLASSIFIER_DIR))
        print(f"✅ Classifier dataset saved to: {CLASSIFIER_DIR}")
    except Exception as e:
        print(f"⚠️  Classification format not available: {e}")
        print("   You may need to manually organize images by class folders")
    
    print("\n" + "=" * 60)
    print("✅ Dataset download complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Verify dataset structure")
    print("2. Run: python scripts/train_yolo.py")
    print("3. Run: python scripts/train_classifier.py")
    print("=" * 60)


def verify_dataset_structure():
    """Verify bahwa dataset structure correct"""
    
    print("\n🔍 Verifying dataset structure...")
    
    # Check YOLO dataset
    yolo_path = Path("backend/models/weights/dataset_yolo")
    if yolo_path.exists():
        print(f"✅ YOLO dataset found: {yolo_path}")
        
        # Expected structure:
        # dataset_yolo/
        #   ├── train/
        #   │   ├── images/
        #   │   └── labels/
        #   ├── valid/
        #   │   ├── images/
        #   │   └── labels/
        #   └── data.yaml
        
        required = ['train', 'valid', 'data.yaml']
        for item in required:
            if not (yolo_path / item).exists():
                print(f"⚠️  Missing: {item}")
    else:
        print(f"❌ YOLO dataset not found: {yolo_path}")
    
    # Check classifier dataset
    classifier_path = Path("backend/models/weights/dataset_classifier")
    if classifier_path.exists():
        print(f"✅ Classifier dataset found: {classifier_path}")
        
        # Expected structure:
        # dataset_classifier/
        #   ├── train/
        #   │   ├── A/
        #   │   ├── B/
        #   │   └── ...
        #   └── valid/
        #       ├── A/
        #       ├── B/
        #       └── ...
        
        train_path = classifier_path / 'train'
        if train_path.exists():
            classes = [d.name for d in train_path.iterdir() if d.is_dir()]
            print(f"   Found {len(classes)} classes: {classes[:5]}...")
        else:
            print(f"⚠️  Missing train folder")
    else:
        print(f"❌ Classifier dataset not found: {classifier_path}")


def prepare_classifier_dataset_from_yolo():
    """
    Alternative: Prepare classifier dataset dari YOLO dataset
    Jika classification dataset tidak tersedia, extract dari YOLO detection dataset
    """
    
    print("\n🔧 Preparing classifier dataset from YOLO dataset...")
    
    # This is a manual process yang memerlukan:
    # 1. Extract bounding box dari YOLO labels
    # 2. Crop images berdasarkan bbox
    # 3. Organize by class folders
    
    # Implementation depends on dataset structure
    print("⚠️  This requires manual implementation based on your dataset")
    print("   See: https://docs.roboflow.com/exporting-data")


if __name__ == "__main__":
    print("BISINDO Dataset Downloader")
    print("=" * 60)
    print("\n⚠️  IMPORTANT:")
    print("1. Update API_KEY, WORKSPACE, and PROJECT_ID in this script")
    print("2. Make sure you have Roboflow account and API access")
    print("3. Install roboflow: pip install roboflow")
    print("\n" + "=" * 60)
    
    # Uncomment to run
    download_bisindo_dataset()
    verify_dataset_structure()
    
    print("\n💡 Instructions:")
    print("1. Edit this file and update your Roboflow credentials")
    print("2. Uncomment the function calls at the bottom")
    print("3. Run: python scripts/download_dataset.py")
