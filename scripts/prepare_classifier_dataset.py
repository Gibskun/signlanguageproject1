"""
Prepare Classifier Dataset from YOLO Dataset
Extract cropped hands from YOLO detection dataset and organize by class
"""

import cv2
import yaml
from pathlib import Path
from tqdm import tqdm
import shutil


def extract_crops_from_yolo(yolo_dir, output_dir, padding=20):
    """
    Extract cropped hands from YOLO dataset
    
    Args:
        yolo_dir: Path to YOLO dataset (dataset_yolo/)
        output_dir: Output directory for classifier dataset
        padding: Padding around bounding box in pixels
    """
    
    yolo_path = Path(yolo_dir)
    output_path = Path(output_dir)
    
    # Load data.yaml to get class names
    data_yaml = yolo_path / "data.yaml"
    with open(data_yaml, 'r') as f:
        data = yaml.safe_load(f)
        class_names = data['names']
    
    print("=" * 60)
    print("🔧 Preparing Classifier Dataset from YOLO")
    print("=" * 60)
    print(f"Source: {yolo_path}")
    print(f"Output: {output_path}")
    print(f"Classes: {len(class_names)}")
    print(f"Class names: {class_names[:5]}...")
    print()
    
    # Process train and valid sets
    for split in ['train', 'valid']:
        print(f"\n📦 Processing {split} set...")
        
        images_dir = yolo_path / split / 'images'
        labels_dir = yolo_path / split / 'labels'
        
        if not images_dir.exists() or not labels_dir.exists():
            print(f"⚠️  {split} directory not found, skipping...")
            continue
        
        # Get all label files
        label_files = list(labels_dir.glob('*.txt'))
        print(f"Found {len(label_files)} label files")
        
        crop_counts = {name: 0 for name in class_names}
        
        # Process each image
        for label_file in tqdm(label_files, desc=f"Cropping {split}"):
            # Find corresponding image
            image_name = label_file.stem
            image_file = None
            for ext in ['.jpg', '.jpeg', '.png']:
                potential_file = images_dir / f"{image_name}{ext}"
                if potential_file.exists():
                    image_file = potential_file
                    break
            
            if not image_file:
                continue
            
            # Read image
            img = cv2.imread(str(image_file))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Read labels
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Convert YOLO format to pixel coordinates
                x_center_px = int(x_center * w)
                y_center_px = int(y_center * h)
                width_px = int(width * w)
                height_px = int(height * h)
                
                # Calculate crop coordinates with padding
                x1 = max(0, x_center_px - width_px // 2 - padding)
                y1 = max(0, y_center_px - height_px // 2 - padding)
                x2 = min(w, x_center_px + width_px // 2 + padding)
                y2 = min(h, y_center_px + height_px // 2 + padding)
                
                # Crop image
                crop = img[y1:y2, x1:x2]
                
                if crop.size == 0:
                    continue
                
                # Get class name
                if class_id >= len(class_names):
                    continue
                class_name = class_names[class_id]
                
                # Create output directory
                class_dir = output_path / split / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                
                # Save crop
                output_file = class_dir / f"{image_name}_{crop_counts[class_name]:04d}.jpg"
                cv2.imwrite(str(output_file), crop)
                
                crop_counts[class_name] += 1
        
        # Print statistics
        print(f"\n{split.upper()} set statistics:")
        total_crops = sum(crop_counts.values())
        print(f"Total crops: {total_crops}")
        print(f"Crops per class:")
        for class_name, count in sorted(crop_counts.items()):
            if count > 0:
                print(f"  {class_name}: {count}")
    
    print("\n" + "=" * 60)
    print("✅ Classifier dataset preparation complete!")
    print("=" * 60)
    print(f"\nDataset location: {output_path}")
    print("\nNext steps:")
    print("1. Verify dataset structure")
    print("2. Run: python scripts/train_classifier.py")
    print("=" * 60)


if __name__ == "__main__":
    # Paths
    yolo_dataset = "backend/models/weights/dataset_yolo"
    classifier_dataset = "backend/models/weights/dataset_classifier"
    
    # Check if YOLO dataset exists
    if not Path(yolo_dataset).exists():
        print("❌ YOLO dataset not found!")
        print(f"   Expected location: {yolo_dataset}")
        print("   Please run download_dataset.py first")
        exit(1)
    
    # Extract crops
    extract_crops_from_yolo(yolo_dataset, classifier_dataset, padding=20)
