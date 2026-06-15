"""
Dataset Validation Script
Memastikan dataset siap untuk fine-tuning
"""

import os
import sys
from pathlib import Path
from collections import defaultdict
import yaml


def check_directory_structure():
    """Check struktur direktori dataset"""
    print("\n" + "=" * 70)
    print("📁 CHECKING DATASET DIRECTORY STRUCTURE")
    print("=" * 70)
    
    dataset_root = Path("dataset")
    
    if not dataset_root.exists():
        print("❌ 'dataset' folder not found!")
        return False
    
    required_structure = {
        "train": ["images", "labels"],
        "valid": ["images", "labels"],
        "test": ["images", "labels"],
    }
    
    all_ok = True
    
    for split_name, subdirs in required_structure.items():
        split_path = dataset_root / split_name
        print(f"\n📂 {split_name.upper()}/")
        
        if not split_path.exists():
            print(f"   ❌ Missing: {split_path}")
            all_ok = False
            continue
        
        for subdir in subdirs:
            subdir_path = split_path / subdir
            if subdir_path.exists():
                file_count = len(list(subdir_path.glob("*.*")))
                print(f"   ✅ {subdir_path.relative_to(dataset_root)}: {file_count} files")
            else:
                print(f"   ❌ Missing: {subdir_path.relative_to(dataset_root)}")
                all_ok = False
    
    return all_ok


def check_image_label_pairing():
    """Validasi setiap image punya corresponding label"""
    print("\n" + "=" * 70)
    print("🔍 CHECKING IMAGE-LABEL PAIRING")
    print("=" * 70)
    
    dataset_root = Path("dataset")
    all_ok = True
    
    for split in ["train", "valid", "test"]:
        print(f"\n📊 {split.upper()}/")
        
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        
        if not (img_dir.exists() and lbl_dir.exists()):
            print(f"   ⚠️  Directories not found, skipping...")
            continue
        
        # Get all image files
        image_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
        image_files = set()
        for ext in image_extensions:
            image_files.update(f.stem for f in img_dir.glob(f"*{ext}"))
        
        # Get all label files
        label_files = set(f.stem for f in lbl_dir.glob("*.txt"))
        
        num_images = len(image_files)
        num_labels = len(label_files)
        
        print(f"   Images: {num_images}")
        print(f"   Labels: {num_labels}")
        
        # Check pairing
        missing_labels = image_files - label_files
        extra_labels = label_files - image_files
        
        if missing_labels:
            print(f"   ❌ Missing labels for {len(missing_labels)} images:")
            for f in list(missing_labels)[:5]:
                print(f"      - {f}")
            if len(missing_labels) > 5:
                print(f"      ... and {len(missing_labels) - 5} more")
            all_ok = False
        
        if extra_labels:
            print(f"   ⚠️  Extra labels without images: {len(extra_labels)}")
        
        if not missing_labels and not extra_labels:
            print(f"   ✅ Perfect pairing!")
    
    return all_ok


def check_data_yaml():
    """Validasi data.yaml configuration"""
    print("\n" + "=" * 70)
    print("⚙️  CHECKING data.yaml CONFIGURATION")
    print("=" * 70)
    
    yaml_path = Path("dataset") / "data.yaml"
    
    if not yaml_path.exists():
        print(f"❌ data.yaml not found at {yaml_path}")
        return False
    
    print(f"\n📄 File: {yaml_path}")
    
    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print(f"   ✅ YAML syntax valid")
        
        # Check required keys
        required_keys = ['path', 'train', 'val', 'nc', 'names']
        print(f"\n   Required fields:")
        
        for key in required_keys:
            if key in config:
                value = config[key]
                if key == 'names':
                    print(f"   ✅ {key}: {len(value)} classes defined")
                else:
                    print(f"   ✅ {key}: {value}")
            else:
                print(f"   ❌ Missing: {key}")
                return False
        
        # Validate path consistency
        dataset_root = Path("dataset")
        path_value = config.get('path', '')
        
        if not (Path(path_value).exists() or Path(path_value).is_absolute()):
            print(f"\n   ⚠️  Path check:")
            print(f"      - Configured: {path_value}")
            print(f"      - Actual: {dataset_root.absolute()}")
            print(f"      - Fix: Update path in data.yaml to: {dataset_root.absolute()}")
        
        # Check class count
        num_classes = config.get('nc', 0)
        num_names = len(config.get('names', {}))
        
        if num_classes != num_names:
            print(f"\n   ❌ Class count mismatch:")
            print(f"      - nc: {num_classes}")
            print(f"      - names count: {num_names}")
            return False
        else:
            print(f"\n   ✅ Class count consistent: {num_classes}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error reading YAML: {e}")
        return False


def check_label_format():
    """Check format dari label files (YOLO format)"""
    print("\n" + "=" * 70)
    print("🏷️  CHECKING ANNOTATION FORMAT")
    print("=" * 70)
    
    dataset_root = Path("dataset")
    all_ok = True
    
    for split in ["train", "valid", "test"]:
        lbl_dir = dataset_root / split / "labels"
        
        if not lbl_dir.exists():
            continue
        
        print(f"\n📋 {split.upper()}/labels/")
        
        label_files = list(lbl_dir.glob("*.txt"))
        
        if not label_files:
            print(f"   ⚠️  No label files found")
            continue
        
        # Sample check first 5 files
        sample_files = label_files[:min(5, len(label_files))]
        has_error = False
        
        for lbl_file in sample_files:
            try:
                with open(lbl_file, 'r') as f:
                    lines = f.readlines()
                
                if not lines:
                    print(f"   ❌ {lbl_file.name}: empty file")
                    has_error = True
                    continue
                
                # Check YOLO format: class_id x_center y_center width height (normalized 0-1)
                for line_num, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    
                    if len(parts) != 5:
                        print(f"   ❌ {lbl_file.name} line {line_num}: expected 5 values, got {len(parts)}")
                        has_error = True
                        continue
                    
                    try:
                        values = [float(x) for x in parts]
                        class_id = int(values[0])
                        coords = values[1:]
                        
                        # Check ranges
                        if not (0 <= class_id <= 54):  # Assuming max 55 classes
                            print(f"   ❌ {lbl_file.name} line {line_num}: class_id {class_id} out of range")
                            has_error = True
                        
                        if not all(0 <= c <= 1 for c in coords):
                            print(f"   ⚠️  {lbl_file.name} line {line_num}: coordinates not in [0,1] range")
                    
                    except ValueError:
                        print(f"   ❌ {lbl_file.name} line {line_num}: invalid number format")
                        has_error = True
            
            except Exception as e:
                print(f"   ❌ Error reading {lbl_file.name}: {e}")
                has_error = True
        
        if not has_error:
            print(f"   ✅ Sample check passed ({len(sample_files)} files)")
    
    return not has_error


def check_data_balance():
    """Check balance antara classes di train set"""
    print("\n" + "=" * 70)
    print("📊 CHECKING CLASS DISTRIBUTION")
    print("=" * 70)
    
    dataset_root = Path("dataset")
    lbl_dir = dataset_root / "train" / "labels"
    
    if not lbl_dir.exists():
        print("⚠️  train/labels not found, skipping...")
        return True
    
    class_counts = defaultdict(int)
    total_annotations = 0
    
    for lbl_file in lbl_dir.glob("*.txt"):
        try:
            with open(lbl_file, 'r') as f:
                for line in f:
                    if line.strip():
                        class_id = int(line.split()[0])
                        class_counts[class_id] += 1
                        total_annotations += 1
        except:
            pass
    
    if not class_counts:
        print("⚠️  No annotations found")
        return True
    
    print(f"\n📈 Total annotations: {total_annotations}")
    print(f"   Classes represented: {len(class_counts)}")
    
    # Find min and max
    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"   Min samples per class: {min_count}")
    print(f"   Max samples per class: {max_count}")
    print(f"   Imbalance ratio: {imbalance_ratio:.1f}x")
    
    if imbalance_ratio > 5:
        print(f"\n   ⚠️  Dataset is imbalanced!")
        print(f"   Top 5 classes:")
        for cls_id, count in sorted(class_counts.items(), key=lambda x: -x[1])[:5]:
            print(f"      Class {cls_id}: {count} samples")
    else:
        print(f"\n   ✅ Dataset is fairly balanced")
    
    return True


def print_summary(results):
    """Print validation summary"""
    print("\n" + "=" * 70)
    print("✅ VALIDATION SUMMARY")
    print("=" * 70)
    
    if all(results.values()):
        print("\n🎉 All checks passed! Dataset is ready for fine-tuning!")
        return True
    else:
        print("\n❌ Some issues found. Please fix them before fine-tuning:")
        for check_name, passed in results.items():
            status = "✅" if passed else "❌"
            print(f"   {status} {check_name}")
        return False


def main():
    """Main validation function"""
    print("\n" + "=" * 70)
    print("🔍 DATASET VALIDATION FOR FINE-TUNING")
    print("=" * 70)
    
    results = {
        "Directory Structure": check_directory_structure(),
        "Image-Label Pairing": check_image_label_pairing(),
        "data.yaml Configuration": check_data_yaml(),
        "Annotation Format": check_label_format(),
        "Class Distribution": check_data_balance(),
    }
    
    success = print_summary(results)
    
    print("\n" + "=" * 70)
    if success:
        print("🚀 Ready to run: python scripts/finetune_yolo_merged.py")
    else:
        print("🔧 Please fix the issues and try again")
    print("=" * 70 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
