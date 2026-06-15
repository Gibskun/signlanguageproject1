"""
Script untuk menganalisis jumlah dataset per gesture
dan memberi rekomendasi apakah cukup atau perlu ditambah
"""

import os
from pathlib import Path
from collections import defaultdict

def count_images_by_gesture(root_path="dataset"):
    """Count images untuk setiap gesture di train, valid, test folders"""
    
    gestures_to_check = ['makan', 'c', 'd', 'g', 'j']
    results = defaultdict(lambda: {'train': 0, 'valid': 0, 'test': 0, 'total': 0})
    
    folders = {
        'train': Path(root_path) / 'train' / 'images',
        'valid': Path(root_path) / 'valid' / 'images',
        'test': Path(root_path) / 'test' / 'images'
    }
    
    print("="*80)
    print("DATASET ANALYSIS - IMAGE COUNT PER GESTURE")
    print("="*80)
    print()
    
    for gesture in gestures_to_check:
        gesture_lower = gesture.lower()
        
        for folder_type, folder_path in folders.items():
            if not folder_path.exists():
                print(f"⚠️  Folder not found: {folder_path}")
                continue
            
            # Count files matching gesture (case-insensitive)
            matching_files = []
            for f in folder_path.iterdir():
                if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    filename = f.stem.lower()
                    if gesture_lower in filename:
                        matching_files.append(f.name)
            
            count = len(matching_files)
            results[gesture][folder_type] = count
            results[gesture]['total'] += count
    
    # Display results
    print(f"{'Gesture':<12} {'Train':<8} {'Valid':<8} {'Test':<8} {'Total':<8} {'Status'}")
    print("─" * 80)
    
    for gesture in gestures_to_check:
        stats = results[gesture]
        train = stats['train']
        valid = stats['valid']
        test = stats['test']
        total = stats['total']
        
        # Status berdasarkan jumlah
        if total >= 500:
            status = "✅ Sangat cukup (>500 images)"
        elif total >= 300:
            status = "✅ Cukup (300-500 images)"
        elif total >= 100:
            status = "⚠️  Sedang (100-300 images)"
        elif total >= 50:
            status = "❌ Kurang (<100 images)"
        else:
            status = "❌❌ Sangat kurang (<50 images)"
        
        print(f"{gesture.upper():<12} {train:<8} {valid:<8} {test:<8} {total:<8} {status}")
    
    print()
    print("="*80)
    print("REKOMENDASI UNTUK FINE-TUNING")
    print("="*80)
    print()
    
    # Analyze dan beri rekomendasi
    for gesture in gestures_to_check:
        stats = results[gesture]
        total = stats['total']
        
        print(f"📊 Gesture: {gesture.upper()}")
        print(f"   Total images: {total}")
        
        if total >= 300:
            print(f"   ✅ CUKUP untuk fine-tuning")
            print(f"   Rekomendasi: Bisa langsung fine-tuning")
        elif total >= 100:
            print(f"   ⚠️  SEDANG - Bisa fine-tuning tapi hasil mungkin tidak optimal")
            print(f"   Rekomendasi: Fine-tuning + monitor hasil")
        else:
            print(f"   ❌ KURANG - Data terlalu sedikit untuk fine-tuning efektif")
            print(f"   Rekomendasi: Tambah data dulu atau download dataset tambahan")
        print()
    
    # Overall recommendation
    print("─" * 80)
    print("KESIMPULAN KESELURUHAN:")
    print()
    
    all_stats = [results[g]['total'] for g in gestures_to_check]
    avg_total = sum(all_stats) / len(all_stats)
    
    if all(results[g]['total'] >= 300 for g in gestures_to_check):
        print("✅ SEMUA gesture memiliki data CUKUP untuk fine-tuning")
    elif all(results[g]['total'] >= 100 for g in gestures_to_check):
        print("⚠️  SEBAGIAN gesture data SEDANG")
        print("   Rekomendasi: Bisa fine-tuning dengan monitoring ketat")
    else:
        insufficient = [g for g in gestures_to_check if results[g]['total'] < 100]
        print(f"❌ Ada gesture dengan data KURANG: {', '.join([g.upper() for g in insufficient])}")
        print(f"   Rekomendasi: Tambah data untuk gesture ini sebelum fine-tuning")
    
    print()
    return results


def check_label_files():
    """Check jika ada .txt label files untuk images"""
    print("="*80)
    print("LABEL FILES CHECK")
    print("="*80)
    print()
    
    folders = [
        Path("dataset/train/labels"),
        Path("dataset/valid/labels"),
        Path("dataset/test/labels")
    ]
    
    for folder in folders:
        if folder.exists():
            label_count = len(list(folder.glob("*.txt")))
            print(f"✓ {folder.name:15} - {label_count} label files found")
        else:
            print(f"✗ {folder.name:15} - NOT FOUND")
    
    print()


if __name__ == "__main__":
    # Check dataset size
    results = count_images_by_gesture()
    
    # Check label files
    check_label_files()
    
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("""
1. Jika data CUKUP (>100 untuk semua):
   → Run: python scripts/finetune_yolo_merged.py
   
2. Jika data KURANG (<100):
   → Option A: Download dataset tambahan dari Roboflow
   → Option B: Manual data collection dengan webcam
   → Option C: Data augmentation pada existing data
   
3. Setelah fine-tuning:
   → Test accuracy dengan: python test_gesture_accuracy.py
""")
