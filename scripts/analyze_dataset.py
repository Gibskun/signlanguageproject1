"""
Analyze dataset quality for BISINDO training
"""
import sys
from pathlib import Path
import yaml
import cv2
import numpy as np
from collections import defaultdict

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def analyze_dataset_quality():
    """Analyze quality and distribution of BISINDO dataset"""
    
    print("=" * 70)
    print("BISINDO DATASET QUALITY ANALYSIS")
    print("=" * 70)
    print()
    
    # Paths
    dataset_dir = project_root / "backend" / "models" / "weights" / "dataset_yolo"
    data_yaml = dataset_dir / "data.yaml"
    
    # Load config
    with open(data_yaml, 'r') as f:
        config = yaml.safe_load(f)
    
    print("📋 Dataset Configuration:")
    print(f"   Classes: {config['nc']}")
    print(f"   Names: {', '.join(config['names'])}")
    print()
    
    # Analyze splits
    splits = {
        "train": dataset_dir / "train",
        "valid": dataset_dir / "valid",
        "test": dataset_dir / "test"
    }
    
    total_stats = {
        "images": 0,
        "labels": 0,
        "class_distribution": defaultdict(int),
        "image_sizes": [],
        "bbox_sizes": [],
        "bbox_per_image": []
    }
    
    for split_name, split_dir in splits.items():
        if not split_dir.exists():
            continue
            
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        
        if not images_dir.exists():
            continue
        
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        print(f"📊 {split_name.upper()} Split:")
        print(f"   Images: {len(image_files)}")
        
        # Sample some images for quality check
        sample_sizes = []
        sample_bbox_counts = []
        class_counts = defaultdict(int)
        
        for i, img_path in enumerate(image_files):
            # Read image
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w = img.shape[:2]
                sample_sizes.append((w, h))
                total_stats["image_sizes"].append((w, h))
            
            # Read label
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    bbox_count = len(lines)
                    sample_bbox_counts.append(bbox_count)
                    total_stats["bbox_per_image"].append(bbox_count)
                    
                    # Count classes
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            class_counts[class_id] += 1
                            total_stats["class_distribution"][class_id] += 1
                            
                            # Bbox size (normalized)
                            if len(parts) >= 5:
                                bbox_w = float(parts[3])
                                bbox_h = float(parts[4])
                                total_stats["bbox_sizes"].append((bbox_w, bbox_h))
        
        if sample_sizes:
            avg_w = sum(s[0] for s in sample_sizes) / len(sample_sizes)
            avg_h = sum(s[1] for s in sample_sizes) / len(sample_sizes)
            print(f"   Avg size: {avg_w:.0f}x{avg_h:.0f}")
        
        if sample_bbox_counts:
            avg_bbox = sum(sample_bbox_counts) / len(sample_bbox_counts)
            print(f"   Avg bboxes/image: {avg_bbox:.2f}")
        
        print()
    
    # Overall statistics
    print("=" * 70)
    print("OVERALL STATISTICS")
    print("=" * 70)
    print()
    
    total_images = len(total_stats["image_sizes"])
    total_bboxes = sum(total_stats["bbox_per_image"])
    
    print(f"📸 Total Images: {total_images}")
    print(f"📦 Total Bounding Boxes: {total_bboxes}")
    print(f"📊 Avg Bboxes per Image: {total_bboxes/total_images if total_images > 0 else 0:.2f}")
    print()
    
    # Image size distribution
    if total_stats["image_sizes"]:
        widths = [s[0] for s in total_stats["image_sizes"]]
        heights = [s[1] for s in total_stats["image_sizes"]]
        print(f"🖼️  Image Sizes:")
        print(f"   Width:  min={min(widths)}, max={max(widths)}, avg={np.mean(widths):.0f}")
        print(f"   Height: min={min(heights)}, max={max(heights)}, avg={np.mean(heights):.0f}")
        print()
    
    # Class distribution
    print("🏷️  Class Distribution:")
    class_names = config['names']
    class_dist = total_stats["class_distribution"]
    
    # Sort by count descending
    sorted_classes = sorted(class_dist.items(), key=lambda x: x[1], reverse=True)
    
    max_count = max(class_dist.values()) if class_dist else 1
    min_count = min(class_dist.values()) if class_dist else 0
    
    for class_id, count in sorted_classes:
        class_name = class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}"
        bar_length = int(30 * count / max_count)
        bar = "█" * bar_length
        print(f"   {class_name:3s}: {count:4d} {bar}")
    
    print()
    print(f"   Most common: {max_count} samples")
    print(f"   Least common: {min_count} samples")
    print(f"   Imbalance ratio: {max_count/min_count if min_count > 0 else 'N/A':.2f}x")
    print()
    
    # Quality assessment
    print("=" * 70)
    print("QUALITY ASSESSMENT")
    print("=" * 70)
    print()
    
    # Calculate quality scores
    scores = {}
    issues = []
    
    # 1. Dataset size
    if total_images >= 5000:
        scores["size"] = "✅ GOOD"
    elif total_images >= 2000:
        scores["size"] = "⚠️  MODERATE"
    else:
        scores["size"] = "❌ POOR"
        issues.append("Dataset too small (<2000 images)")
    
    # 2. Class balance
    imbalance = max_count / min_count if min_count > 0 else float('inf')
    if imbalance <= 2.0:
        scores["balance"] = "✅ GOOD"
    elif imbalance <= 5.0:
        scores["balance"] = "⚠️  MODERATE"
    else:
        scores["balance"] = "❌ POOR"
        issues.append(f"Class imbalance too high ({imbalance:.1f}x)")
    
    # 3. Samples per class
    avg_per_class = total_bboxes / len(class_names) if class_names else 0
    if avg_per_class >= 200:
        scores["samples"] = "✅ GOOD"
    elif avg_per_class >= 100:
        scores["samples"] = "⚠️  MODERATE"
    else:
        scores["samples"] = "❌ POOR"
        issues.append(f"Too few samples per class (avg {avg_per_class:.0f})")
    
    # 4. Image diversity (bbox per image)
    avg_bbox_per_img = total_bboxes / total_images if total_images > 0 else 0
    if 0.8 <= avg_bbox_per_img <= 1.5:
        scores["diversity"] = "✅ GOOD"
    else:
        scores["diversity"] = "⚠️  MODERATE"
    
    print("📊 Quality Scores:")
    print(f"   Dataset Size:       {scores['size']} ({total_images} images)")
    print(f"   Class Balance:      {scores['balance']} ({imbalance:.1f}x imbalance)")
    print(f"   Samples per Class:  {scores['samples']} ({avg_per_class:.0f} avg)")
    print(f"   Image Diversity:    {scores['diversity']} ({avg_bbox_per_img:.2f} bbox/img)")
    print()
    
    # Overall verdict
    good_count = sum(1 for s in scores.values() if "✅" in s)
    moderate_count = sum(1 for s in scores.values() if "⚠️" in s)
    poor_count = sum(1 for s in scores.values() if "❌" in s)
    
    print("=" * 70)
    print("VERDICT")
    print("=" * 70)
    print()
    
    if good_count >= 3:
        print("✅ DATASET QUALITY: GOOD")
        print("   Your dataset should produce good training results.")
        print("   Expected mAP50 with proper training: 40-70%")
    elif moderate_count + good_count >= 3:
        print("⚠️  DATASET QUALITY: MODERATE")
        print("   Your dataset can produce acceptable results with proper augmentation.")
        print("   Expected mAP50 with proper training: 20-40%")
    else:
        print("❌ DATASET QUALITY: POOR")
        print("   Your dataset may not produce good results.")
        print("   Expected mAP50: <20%")
    
    print()
    
    if issues:
        print("⚠️  Issues Found:")
        for issue in issues:
            print(f"   • {issue}")
        print()
    
    print("📌 Recommendations:")
    if imbalance > 3.0:
        print("   • Consider data augmentation to balance classes")
    if avg_per_class < 150:
        print("   • Collect more data if possible")
    if total_images < 5000:
        print("   • Use strong augmentation (mixup, mosaic, etc.)")
        print("   • Use transfer learning (YOLOv8s pretrained)")
    
    print()
    print("=" * 70)
    
    return {
        "total_images": total_images,
        "total_bboxes": total_bboxes,
        "imbalance": imbalance,
        "scores": scores,
        "quality": good_count >= 3
    }

if __name__ == "__main__":
    try:
        result = analyze_dataset_quality()
        sys.exit(0 if result["quality"] else 1)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
