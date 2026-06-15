"""
Analyze BISINDOv2 dataset quality and structure
"""
import os
import yaml
from pathlib import Path
from collections import Counter

dataset_path = Path("BISINDOv2-1")

# Read data.yaml
yaml_path = dataset_path / "data.yaml"
with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

print("="*70)
print("BISINDOv2 DATASET ANALYSIS")
print("="*70)

print(f"\n📊 Dataset Info:")
print(f"   Classes: {data['nc']}")
print(f"   Class names: {', '.join(data['names'][:10])}... (showing 10/{len(data['names'])})")

# Count images and labels per split
splits = ['train', 'valid', 'test']
total_images = 0
total_labels = 0

for split in splits:
    img_dir = dataset_path / split / "images"
    lbl_dir = dataset_path / split / "labels"
    
    if img_dir.exists():
        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        
        print(f"\n📁 {split.upper()}:")
        print(f"   Images: {len(images)}")
        print(f"   Labels: {len(labels)}")
        
        total_images += len(images)
        total_labels += len(labels)
        
        # Count class distribution in this split
        class_counts = Counter()
        for label_file in labels[:100]:  # Sample first 100
            with open(label_file, 'r') as f:
                for line in f:
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
        
        if class_counts:
            most_common = class_counts.most_common(5)
            print(f"   Top 5 classes (sample):")
            for class_id, count in most_common:
                print(f"      - {data['names'][class_id]}: {count} instances")

print(f"\n{'='*70}")
print(f"TOTAL: {total_images} images, {total_labels} labels")
print(f"{'='*70}")

# Compare with our current dataset
print(f"\n🔍 COMPARISON WITH CURRENT BISINDO DATASET:")
print(f"   BISINDOv2 (GitHub):  3.2k images, 36 classes (includes words)")
print(f"   BISINDO (Current):   8.7k images, 25 classes (A-Z only)")
print(f"\n   Key difference: BISINDOv2 has 11 extra word classes:")
print(f"   'Apa', 'Halo', 'ILoveYou', 'Kamu', 'Malam', 'Nama',")
print(f"   'Pagi', 'Saya', 'Selamat-Terimakasih', 'Siapa'")
