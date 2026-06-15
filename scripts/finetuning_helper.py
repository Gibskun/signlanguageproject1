#!/usr/bin/env python3
"""
FINE-TUNING HELPER SCRIPT
Quick utility untuk membantu fine-tuning process
Usage: python scripts/finetuning_helper.py
"""

import os
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print(f"\n{'═' * 70}")
    print(f"  {text}")
    print(f"{'═' * 70}\n")


def check_files():
    """Check semua file yang sudah dibuat"""
    print_header("📋 CHECKING CREATED FILES")
    
    files_to_check = [
        ("scripts/finetune_yolo_merged.py", "Fine-tuning script (MAIN)"),
        ("scripts/test_finetuned_model.py", "Testing script"),
        ("scripts/integrate_finetuned_model.py", "Integration script"),
        ("scripts/validate_dataset.py", "Dataset validation"),
        ("FINETUNING_GUIDE.md", "Complete documentation"),
        ("FINETUNING_QUICKSTART.md", "Quick start guide"),
        ("FINETUNING_SOLUTION_SUMMARY.md", "Solution summary"),
        ("COMMANDS_REFERENCE.md", "Commands reference"),
        ("IMPLEMENTATION_COMPLETE.md", "Implementation summary"),
    ]
    
    all_exist = True
    for file_path, description in files_to_check:
        path = Path(file_path)
        if path.exists():
            size = path.stat().st_size / 1024  # KB
            print(f"  ✅ {file_path}")
            print(f"     → {description}")
            print(f"     → Size: {size:.1f} KB\n")
        else:
            print(f"  ❌ Missing: {file_path}\n")
            all_exist = False
    
    return all_exist


def print_quick_start():
    """Print quick start guide"""
    print_header("🚀 QUICK START (5 MINUTES)")
    
    steps = [
        ("1. VALIDATE DATASET", 
         "python scripts/validate_dataset.py",
         "Check jika dataset structure valid"),
        
        ("2. RUN FINE-TUNING (MAIN STEP)",
         "python scripts/finetune_yolo_merged.py",
         "Wait ~30-45 min (GPU) atau 2-4 hours (CPU)"),
        
        ("3. TEST MODEL",
         "python scripts/test_finetuned_model.py",
         "Choose option 3 untuk live webcam test"),
        
        ("4. INTEGRATE TO BACKEND",
         "python scripts/integrate_finetuned_model.py",
         "Auto-copy model + print deploy instructions"),
        
        ("5. UPDATE CONFIG",
         "Edit backend/config.py",
         "Change YOLO_MODEL_PATH ke models/weights/finetuned_merged.pt"),
        
        ("6. START SERVER",
         "cd backend && uvicorn main:app --reload",
         "Server akan start on http://localhost:8000"),
    ]
    
    for title, command, note in steps:
        print(f"  {title}")
        print(f"  └─ Command: {command}")
        print(f"  └─ Note: {note}\n")


def print_dataset_info():
    """Print dataset information"""
    print_header("📊 DATASET INFORMATION")
    
    # Check data.yaml
    data_yaml = Path("dataset/data.yaml")
    
    if data_yaml.exists():
        print("  ✅ data.yaml found")
        print("  📋 Content:")
        
        try:
            import yaml
            with open(data_yaml, 'r') as f:
                config = yaml.safe_load(f)
            
            print(f"     • Classes (nc): {config.get('nc', '?')}")
            print(f"     • Train path: {config.get('train', '?')}")
            print(f"     • Val path: {config.get('val', '?')}")
            print(f"     • Test path: {config.get('test', '?')}")
            
            names = config.get('names', [])
            print(f"     • Total classes defined: {len(names)}")
            
            if names:
                print(f"     • Sample classes: {names[:5]}")
        
        except Exception as e:
            print(f"     ⚠️  Error reading YAML: {e}")
    else:
        print("  ❌ data.yaml not found")
    
    # Check dataset directories
    print("\n  📁 Dataset Structure:")
    for split in ['train', 'valid', 'test']:
        img_dir = Path(f"dataset/{split}/images")
        lbl_dir = Path(f"dataset/{split}/labels")
        
        if img_dir.exists() and lbl_dir.exists():
            num_img = len(list(img_dir.glob("*.*")))
            num_lbl = len(list(lbl_dir.glob("*.txt")))
            status = "✅" if num_img == num_lbl else "⚠️"
            print(f"     {status} {split.upper()}: {num_img} images, {num_lbl} labels")
        else:
            print(f"     ❌ {split.upper()}: Missing directories")


def print_requirements():
    """Print system requirements"""
    print_header("⚙️  SYSTEM REQUIREMENTS")
    
    print("  MINIMUM:")
    print("     • GPU: 2GB VRAM (NVIDIA with CUDA)")
    print("     • Storage: 3-4GB free space")
    print("     • RAM: 4GB")
    print("     • OS: Windows 10+, Ubuntu 18.04+")
    
    print("\n  RECOMMENDED:")
    print("     • GPU: RTX 3060 or better")
    print("     • Storage: 10GB+ free space")
    print("     • RAM: 8GB+")
    print("     • OS: Windows 11, Ubuntu 20.04+")
    
    print("\n  CHECK YOUR GPU:")
    print("     python -c \"import torch; print('GPU Available:', torch.cuda.is_available())\"")


def print_expected_output():
    """Print expected output dari fine-tuning"""
    print_header("📈 EXPECTED TRAINING OUTPUT")
    
    print("  TRAINING PROGRESS:")
    print("""
     🚀 YOLO FINE-TUNING - MERGED DATASET
     📊 Validasi Dataset Structure: ✅
     📦 Loading Pretrained Model: ✅
     ⚙️  Fine-tuning Configuration: ...
     
     Epoch 1/100:   Loss: 0.234, mAP50: 0.892
     Epoch 2/100:   Loss: 0.198, mAP50: 0.905
     Epoch 3/100:   Loss: 0.178, mAP50: 0.920
     ...
     Epoch 100/100: Loss: 0.045, mAP50: 0.975
     
     ✅ Fine-tuning Completed Successfully!
     📁 Model saved to: runs/finetune_merged/merged_dataset_100ep/weights/best.pt
    """)
    
    print("  EXPECTED METRICS:")
    print("     • mAP50: 0.85-0.95 ✅")
    print("     • mAP50-95: 0.70-0.85 ✅") 
    print("     • Precision: 0.90-0.98 ✅")
    print("     • Recall: 0.85-0.95 ✅")
    print("     • Final Loss: < 0.1 ✅")


def print_model_comparison():
    """Print old vs new model comparison"""
    print_header("🔄 MODEL COMPARISON: Old vs New")
    
    print("  ┌─────────────────────┬──────────────────┬──────────────────────┐")
    print("  │ Aspect              │ Old Model        │ New Model (Fine-tuned)│")
    print("  ├─────────────────────┼──────────────────┼──────────────────────┤")
    print("  │ Model Type          │ YOLOv8 Small     │ YOLOv8 Small (FT)    │")
    print("  │ Classes             │ 36 gestures      │ 55 gestures          │")
    print("  │ Training Type       │ Pre-trained      │ Fine-tuned           │")
    print("  │ File Size           │ ~100MB           │ ~100MB               │")
    print("  │ Inference Speed     │ ~10ms/image      │ ~10ms/image          │")
    print("  │ Accuracy            │ ~99% mAP50       │ ~90-95% mAP50        │")
    print("  │ New Gestures        │ NO               │ YES (19 baru)        │")
    print("  └─────────────────────┴──────────────────┴──────────────────────┘")


def print_troubleshooting():
    """Print quick troubleshooting"""
    print_header("🔧 QUICK TROUBLESHOOTING")
    
    issues = [
        ("GPU Out of Memory", 
         "Edit finetune_yolo_merged.py: batch_size=8 (from 16)"),
        
        ("Training Loss Not Decreasing",
         "Lower learning rate: lr0=0.0005 (from 0.001)"),
        
        ("Dataset Validation Error",
         "Run: python scripts/validate_dataset.py"),
        
        ("Model Not Loading",
         "Check path exists: python -c \"from ultralytics import YOLO; YOLO('yolov8s.pt')\""),
        
        ("CPU Only (No GPU)",
         "Still works but slow. Check: python -c \"import torch; print(torch.cuda.is_available())\""),
    ]
    
    for issue, solution in issues:
        print(f"  ❓ {issue}")
        print(f"     ➜ {solution}\n")


def print_file_locations():
    """Print important file locations"""
    print_header("📁 IMPORTANT FILE LOCATIONS")
    
    print("  INPUT FILES:")
    print("     • Dataset: dataset/")
    print("     • Config: dataset/data.yaml")
    print("     • Original model: yolov8s.pt (auto-download)")
    
    print("\n  MAIN SCRIPTS:")
    print("     1. Fine-tune: scripts/finetune_yolo_merged.py")
    print("     2. Test: scripts/test_finetuned_model.py")
    print("     3. Integrate: scripts/integrate_finetuned_model.py")
    print("     4. Validate: scripts/validate_dataset.py")
    
    print("\n  OUTPUT FILES (after training):")
    print("     • Best model: runs/finetune_merged/merged_dataset_100ep/weights/best.pt")
    print("     • Training curves: runs/finetune_merged/merged_dataset_100ep/results.png")
    print("     • Metrics: runs/finetune_merged/merged_dataset_100ep/results.csv")
    print("     • Confusion matrix: runs/finetune_merged/merged_dataset_100ep/confusion_matrix.png")
    
    print("\n  CONFIG TO UPDATE:")
    print("     • backend/config.py (YOLO_MODEL_PATH)")


def print_documentation():
    """Print documentation references"""
    print_header("📚 DOCUMENTATION")
    
    docs = [
        ("FINETUNING_QUICKSTART.md",
         "Quick reference (TL;DR) - START HERE if you want quick start"),
        
        ("FINETUNING_GUIDE.md",
         "Complete documentation (5000+ words) - READ if want deep understanding"),
        
        ("COMMANDS_REFERENCE.md",
         "All commands for copy-paste - USE if you need command reference"),
        
        ("IMPLEMENTATION_COMPLETE.md",
         "Project summary - READ for overview"),
        
        ("FINETUNING_SOLUTION_SUMMARY.md",
         "Feature summary - READ for what was created"),
    ]
    
    for doc, description in docs:
        size = Path(doc).stat().st_size / 1024 if Path(doc).exists() else 0
        print(f"  📄 {doc} ({size:.0f}KB)")
        print(f"     → {description}\n")


def main():
    """Main function"""
    print("\n")
    print("█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + f"  🎉 FINE-TUNING IMPLEMENTATION COMPLETE".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    
    # Check files
    all_files_exist = check_files()
    
    # Print information
    print_file_locations()
    print_quick_start()
    print_dataset_info()
    print_model_comparison()
    print_requirements()
    print_expected_output()
    print_troubleshooting()
    print_documentation()
    
    # Final message
    print_header("✨ READY TO START?")
    
    if all_files_exist:
        print("  All files created successfully! ✅\n")
        print("  NEXT STEPS:")
        print("  1. Run: python scripts/validate_dataset.py")
        print("  2. Run: python scripts/finetune_yolo_merged.py")
        print("  3. Test: python scripts/test_finetuned_model.py")
        print("  4. Deploy: python scripts/integrate_finetuned_model.py\n")
        print("  Good luck! 🚀\n")
    else:
        print("  ⚠️  Some files are missing. Check above.\n")
    
    print("█" * 70 + "\n")


if __name__ == "__main__":
    main()
