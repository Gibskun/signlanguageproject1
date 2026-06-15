"""
Verify Dataset Structure
Check apakah dataset structure sudah benar
"""

from pathlib import Path


def verify_yolo_dataset():
    """Verify YOLO dataset structure"""
    
    print("=" * 60)
    print("🔍 Verifying YOLO Dataset")
    print("=" * 60)
    
    yolo_path = Path("backend/models/weights/dataset_yolo")
    
    if not yolo_path.exists():
        print("❌ YOLO dataset not found!")
        print(f"   Expected location: {yolo_path.absolute()}")
        return False
    
    # Check structure
    required = {
        'train/images': 'dir',
        'train/labels': 'dir',
        'valid/images': 'dir',
        'valid/labels': 'dir',
        'data.yaml': 'file'
    }
    
    all_ok = True
    
    for path_str, path_type in required.items():
        full_path = yolo_path / path_str
        
        if not full_path.exists():
            print(f"❌ Missing: {path_str}")
            all_ok = False
            continue
        
        if path_type == 'dir':
            # Count files in directory
            files = list(full_path.glob("*.*"))
            count = len(files)
            
            if count == 0:
                print(f"⚠️  {path_str}: EMPTY (0 files)")
                all_ok = False
            else:
                print(f"✅ {path_str}: {count} files")
        else:
            print(f"✅ {path_str}: exists")
    
    if all_ok:
        print("\n✅ YOLO dataset structure valid!")
    else:
        print("\n❌ YOLO dataset has issues. Please fix them.")
    
    return all_ok


def verify_classifier_dataset():
    """Verify classifier dataset structure"""
    
    print("\n" + "=" * 60)
    print("🔍 Verifying Classifier Dataset")
    print("=" * 60)
    
    classifier_path = Path("backend/models/weights/dataset_classifier")
    
    if not classifier_path.exists():
        print("❌ Classifier dataset not found!")
        print(f"   Expected location: {classifier_path.absolute()}")
        return False
    
    all_ok = True
    
    # Check train folder
    train_path = classifier_path / "train"
    if not train_path.exists():
        print("❌ Missing train folder!")
        return False
    
    train_classes = sorted([d for d in train_path.iterdir() if d.is_dir()])
    
    if len(train_classes) == 0:
        print("❌ No class folders found in train/")
        return False
    
    print(f"✅ Train folder: {len(train_classes)} classes found")
    
    total_train_images = 0
    for cls in train_classes:
        count = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
        total_train_images += count
        
        if count < 20:
            print(f"   ⚠️  {cls.name}: {count} images (recommended: 50+)")
            all_ok = False
        else:
            print(f"   ✅ {cls.name}: {count} images")
    
    print(f"\n   Total training images: {total_train_images}")
    
    # Check valid folder
    valid_path = classifier_path / "valid"
    if not valid_path.exists():
        print("\n⚠️  Missing valid folder! Creating one is recommended.")
        all_ok = False
    else:
        valid_classes = sorted([d for d in valid_path.iterdir() if d.is_dir()])
        
        if len(valid_classes) == 0:
            print("\n⚠️  No class folders found in valid/")
            all_ok = False
        else:
            print(f"\n✅ Valid folder: {len(valid_classes)} classes found")
            
            total_valid_images = 0
            for cls in valid_classes:
                count = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
                total_valid_images += count
                
                if count < 10:
                    print(f"   ⚠️  {cls.name}: {count} images (recommended: 20+)")
                else:
                    print(f"   ✅ {cls.name}: {count} images")
            
            print(f"\n   Total validation images: {total_valid_images}")
    
    if all_ok:
        print("\n✅ Classifier dataset structure valid!")
    else:
        print("\n⚠️  Classifier dataset has some issues (see warnings above)")
    
    return all_ok


def print_dataset_info():
    """Print useful information about datasets"""
    
    print("\n" + "=" * 60)
    print("📊 Dataset Information")
    print("=" * 60)
    
    yolo_path = Path("backend/models/weights/dataset_yolo")
    classifier_path = Path("backend/models/weights/dataset_classifier")
    
    print("\n📂 Expected Locations:")
    print(f"   YOLO: {yolo_path.absolute()}")
    print(f"   Classifier: {classifier_path.absolute()}")
    
    print("\n💡 Quick Tips:")
    print("   - YOLO needs minimum 1000+ train images")
    print("   - Classifier needs minimum 50+ images per class")
    print("   - Use 80/20 split for train/valid")
    print("   - Images should be clear and well-lit")
    
    print("\n📖 For detailed setup instructions:")
    print("   See: docs/DATASET_SETUP.md")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🔍 Dataset Structure Verification")
    print("=" * 60)
    
    yolo_ok = verify_yolo_dataset()
    classifier_ok = verify_classifier_dataset()
    
    print_dataset_info()
    
    print("\n" + "=" * 60)
    if yolo_ok and classifier_ok:
        print("✅ All datasets ready for training!")
        print("\n🚀 Next steps:")
        print("   1. Train YOLO model:")
        print("      python scripts/train_yolo.py")
        print("   2. Train Classifier model:")
        print("      python scripts/train_classifier.py")
    elif yolo_ok or classifier_ok:
        print("⚠️  Some datasets are ready, but others need attention.")
        print("\n💡 You can:")
        if yolo_ok:
            print("   - Train YOLO model first: python scripts/train_yolo.py")
        if classifier_ok:
            print("   - Train Classifier model first: python scripts/train_classifier.py")
        print("   - Fix remaining dataset issues (see above)")
    else:
        print("❌ Dataset setup incomplete.")
        print("\n📖 Please follow the setup guide:")
        print("   docs/DATASET_SETUP.md")
        print("\n💡 Quick start:")
        print("   1. Sign up at roboflow.com")
        print("   2. Find/upload BISINDO dataset")
        print("   3. Edit scripts/download_dataset.py with your API key")
        print("   4. Run: python scripts/download_dataset.py")
    
    print("=" * 60)
