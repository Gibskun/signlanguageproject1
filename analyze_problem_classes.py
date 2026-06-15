"""
Analyze problem classes: bantu, bermain, boleh, mendorong, sekarang, tidak
"""
import os
from pathlib import Path
from collections import Counter

# Problem classes
problem_classes = ['Bantu', 'Bermain', 'Boleh', 'Mendorong', 'Sekarang', 'Tidak']

# Load class names from data.yaml
import sys
sys.path.append('backend')
from config import settings

class_names = settings.CLASS_NAMES
print(f"Total classes: {len(class_names)}")
print(f"Class names: {class_names}\n")

# Find indices of problem classes
problem_indices = {}
for cls in problem_classes:
    if cls in class_names:
        idx = class_names.index(cls)
        problem_indices[cls] = idx
        print(f"✓ {cls}: index {idx}")
    else:
        print(f"✗ {cls}: NOT FOUND in class names")

print("\n" + "="*60)
print("ANALYZING DATASET DISTRIBUTION")
print("="*60)

# Count samples per class in training set
dataset_path = Path("dataset")
train_labels = dataset_path / "train" / "labels"
val_labels = dataset_path / "valid" / "labels"
test_labels = dataset_path / "test" / "labels"

def count_class_samples(labels_path):
    """Count how many samples per class"""
    if not labels_path.exists():
        return {}
    
    class_counts = Counter()
    total_files = 0
    
    for label_file in labels_path.glob("*.txt"):
        total_files += 1
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
    
    return class_counts, total_files

print("\n📊 TRAINING SET:")
train_counts, train_files = count_class_samples(train_labels)
print(f"Total label files: {train_files}")
print(f"\nProblem classes distribution:")
for cls, idx in problem_indices.items():
    count = train_counts.get(idx, 0)
    print(f"  {cls} (idx {idx}): {count} samples")

# Calculate average
all_counts = [train_counts.get(i, 0) for i in range(len(class_names))]
avg_count = sum(all_counts) / len(all_counts) if all_counts else 0
print(f"\nAverage samples per class: {avg_count:.1f}")
print(f"Min samples: {min(all_counts)}")
print(f"Max samples: {max(all_counts)}")

print("\n📊 VALIDATION SET:")
val_counts, val_files = count_class_samples(val_labels)
print(f"Total label files: {val_files}")
print(f"\nProblem classes distribution:")
for cls, idx in problem_indices.items():
    count = val_counts.get(idx, 0)
    print(f"  {cls} (idx {idx}): {count} samples")

print("\n" + "="*60)
print("POTENTIAL ISSUES IDENTIFIED:")
print("="*60)

# Check if problem classes have fewer samples
for cls, idx in problem_indices.items():
    train_count = train_counts.get(idx, 0)
    if train_count < avg_count * 0.7:  # Less than 70% of average
        print(f"⚠️  {cls} has LOW training samples: {train_count} (avg: {avg_count:.1f})")
    elif train_count == 0:
        print(f"❌ {cls} has NO training samples!")
    else:
        print(f"✓  {cls} has adequate samples: {train_count}")

print("\n" + "="*60)
print("RECOMMENDATIONS:")
print("="*60)
print("1. Check training results confusion matrix:")
print("   → model/newdataset-v5-yolov8m-100/confusion_matrix (4).png")
print()
print("2. Lower confidence threshold for testing:")
print("   → backend/config.py: YOLO_CONFIDENCE_THRESHOLD = 0.35")
print()
print("3. If data imbalance exists:")
print("   → Collect more samples for underrepresented classes")
print("   → Use data augmentation")
print()
print("4. Check similar gestures:")
print("   → Review if problem classes visually similar to others")
print("   → User might be performing gesture incorrectly")
print()
print("5. Test with different conditions:")
print("   → Better lighting")
print("   → Clearer hand position")
print("   → Slower gesture execution")
