import torch
import os
import shutil

# Path
source_folder = r"runs\detect\bisindov2_25ep\weights\best.pt\best"
dest_file = r"runs\detect\bisindov2_25ep\weights\best_fixed.pt"

print("Converting PyTorch Eager format to single .pt file...")
print(f"Source: {source_folder}")

try:
    # Check if data.pkl exists
    pkl_file = os.path.join(source_folder, "data.pkl")
    if not os.path.exists(pkl_file):
        print(f"❌ data.pkl not found at {pkl_file}")
        print("\nAvailable files:")
        for item in os.listdir(source_folder):
            print(f"  - {item}")
    else:
        # Load and save as single file
        print(f"Loading model from {pkl_file}...")
        model = torch.load(pkl_file, map_location='cpu', weights_only=False)
        
        print(f"Saving to {dest_file}...")
        torch.save(model, dest_file)
        
        file_size = os.path.getsize(dest_file) / (1024**2)
        print(f"✓ Success! File size: {file_size:.1f} MB")
        
        # Try to load with YOLO to verify
        print("\nVerifying with YOLO...")
        from ultralytics import YOLO
        try:
            yolo_model = YOLO(dest_file)
            print("✓ Model loaded successfully by YOLO!")
        except Exception as e:
            print(f"⚠ YOLO load failed: {e}")
            print("  Model file created but may need adjustment")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
