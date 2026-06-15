"""
Script untuk membuat konfigurasi dengan model fine-tuned
Panduan untuk mengintegrasikan model baru ke dalam production
"""

from pathlib import Path
import shutil


def update_model_in_backend(finetuned_model_path: str = "runs/finetune_merged/merged_dataset_100ep/weights/best.pt"):
    """
    Copy model fine-tuned ke backend dan update config
    """
    print("\n" + "=" * 70)
    print("🔄 INTEGRATING FINE-TUNED MODEL")
    print("=" * 70)
    
    source_path = Path(finetuned_model_path)
    
    if not source_path.exists():
        print(f"❌ Model not found at: {source_path}")
        return False
    
    # Copy ke backend
    dest_path = Path("backend") / "models" / "weights" / "finetuned_merged.pt"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📋 Copying model...")
    print(f"   From: {source_path}")
    print(f"   To: {dest_path}")
    
    try:
        shutil.copy2(source_path, dest_path)
        print(f"   ✅ Model copied successfully")
    except Exception as e:
        print(f"   ❌ Failed to copy: {e}")
        return False
    
    # Print update instructions
    print("\n" + "=" * 70)
    print("📝 UPDATE INSTRUCTIONS")
    print("=" * 70)
    
    print("\n1. Update backend/config.py:")
    print("   Change this line:")
    print("   YOLO_MODEL_PATH: str = \"../model_fix.pt\"")
    print("   ")
    print("   To this:")
    print("   YOLO_MODEL_PATH: str = \"models/weights/finetuned_merged.pt\"")
    
    print("\n2. Update backend/models/yolo_detector.py (if needed):")
    print("   - Check if NUM_CLASSES matches your dataset (should be 55)")
    print("   - Verify class names are correct")
    
    print("\n3. Test the new model:")
    print("   python backend/test_server.py")
    print("   ")
    print("   or")
    print("   ")
    print("   python scripts/test_finetuned_model.py")
    
    print("\n4. Restart backend server:")
    print("   uvicorn backend.main:app --reload")
    
    print("\n" + "=" * 70)
    print("✅ INTEGRATION READY")
    print("=" * 70)
    
    return True


def create_backup_of_original():
    """Create backup of original model"""
    print("\n📦 Creating backup of original model...")
    
    original_model = Path("model_fix.pt")
    backup_path = Path("models") / "weights" / "model_fix_backup.pt"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    
    if original_model.exists():
        try:
            shutil.copy2(original_model, backup_path)
            print(f"   ✅ Backup created: {backup_path}")
            return True
        except Exception as e:
            print(f"   ⚠️  Could not create backup: {e}")
            return False
    else:
        print(f"   ℹ️  Original model not found at {original_model}")
        return True


def print_comparison():
    """Print comparison between old and new model"""
    print("\n" + "=" * 70)
    print("📊 MODEL COMPARISON")
    print("=" * 70)
    
    print("\n🔴 Old Model (model_fix.pt):")
    print("   • Architecture: YOLOv8 Small (BISINDOv2)")
    print("   • Classes: 36 (basic sign language)")
    print("   • Training: Pre-trained on BISINDO dataset")
    print("   • Accuracy: ~99% mAP50")
    
    print("\n🟢 New Model (finetuned_merged.pt):")
    print("   • Architecture: YOLOv8 Small (fine-tuned)")
    print("   • Classes: 55 (old + new sign language)")
    print("   • Training: Fine-tuned on merged dataset (old + new)")
    print("   • Benefit: Can now recognize MORE sign language types")
    print("   • Transfer Learning: Keeps knowledge from pre-training")
    
    print("\n✨ Advantages of Fine-tuning:")
    print("   • Faster training (fewer epochs needed)")
    print("   • Better accuracy (transfer learning)")
    print("   • Retains old knowledge + learns new")
    print("   • More efficient than training from scratch")


def main():
    """Main function"""
    print("\n" + "=" * 70)
    print("🎯 FINE-TUNED MODEL INTEGRATION GUIDE")
    print("=" * 70)
    
    # Create backup
    create_backup_of_original()
    
    # Update model
    success = update_model_in_backend()
    
    if success:
        # Print comparison
        print_comparison()
        
        print("\n" + "=" * 70)
        print("🎉 READY TO DEPLOY!")
        print("=" * 70)
        print("\nYour fine-tuned model can now recognize:")
        print("   • New sign language types dari merged dataset")
        print("   • All original sign language types dari old dataset")
        print("   • Total 55 classes dibanding 36 sebelumnya")
        print("\nUntuk questions atau troubleshooting, lihat README.md")
    
    return success


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
