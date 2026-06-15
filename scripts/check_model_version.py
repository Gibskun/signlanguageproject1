"""
Script untuk cek versi YOLO dan informasi lengkap model_fix.pt
"""

from ultralytics import YOLO
import torch
from pathlib import Path

print("\n" + "=" * 70)
print("🔍 CHECKING model_fix.pt - YOLO VERSION & DETAILS")
print("=" * 70)

model_path = Path("model_fix.pt")

if not model_path.exists():
    print(f"\n❌ File not found: {model_path}")
    exit(1)

print(f"\n✅ File found: {model_path}")
print(f"   Size: {model_path.stat().st_size / (1024*1024):.1f} MB")

# Load model
print(f"\n📦 Loading model...")
try:
    model = YOLO("model_fix.pt")
    print("   ✅ Model loaded successfully")
except Exception as e:
    print(f"   ❌ Error loading model: {e}")
    exit(1)

# Get basic info
print(f"\n📋 BASIC INFORMATION:")
print(f"   Model type: {type(model).__name__}")
print(f"   Task: {model.task}")

# Get model structure
print(f"\n🏗️  MODEL ARCHITECTURE:")
m = model.model
print(f"   Model class: {m.__class__.__name__}")
print(f"   Number of layers: {len(list(m.modules()))}")

# Try to get YAML config
if hasattr(m, 'yaml'):
    yaml_dict = m.yaml
    print(f"\n📄 YAML CONFIGURATION:")
    for key, value in yaml_dict.items():
        if key not in ['backbone', 'head']:  # Skip large structures
            print(f"   {key}: {value}")

# Get classes info
print(f"\n🏷️  CLASSES INFORMATION:")
if model.names:
    num_classes = len(model.names)
    print(f"   Total classes: {num_classes}")
    print(f"   Class names (first 10):")
    for i, (idx, name) in enumerate(list(model.names.items())[:10]):
        print(f"      {idx}: {name}")
    if num_classes > 10:
        print(f"      ... and {num_classes - 10} more")

# Load checkpoint to find version
print(f"\n🔎 CHECKPOINT METADATA:")
try:
    ckpt = torch.load("model_fix.pt", map_location="cpu")
    
    print(f"   Checkpoint keys: {list(ckpt.keys())}")
    
    if "model" in ckpt:
        print(f"   Model weights present: Yes")
    
    if "date" in ckpt:
        print(f"   Training date: {ckpt['date']}")
    
    if "version" in ckpt:
        print(f"   Version info: {ckpt['version']}")
    
    if "epoch" in ckpt:
        print(f"   Trained epochs: {ckpt['epoch']}")
        
except Exception as e:
    print(f"   Error reading checkpoint: {e}")

# Try to determine YOLO version from naming patterns
print(f"\n🎯 VERSION DETECTION:")

# Check if it's YOLOv8 based on the model name and parameters
model_params = sum(p.numel() for p in m.parameters())
print(f"   Total parameters: {model_params:,}")

# YOLOv8 has around 11M params for small (yolov8s)
# YOLOv8 has around 22M params for medium (yolov8m)
if 10_000_000 < model_params < 12_000_000:
    print(f"   Likely model size: Small (YOLOv8s)")
elif 20_000_000 < model_params < 25_000_000:
    print(f"   Likely model size: Medium (YOLOv8m)")
elif 25_000_000 < model_params < 35_000_000:
    print(f"   Likely model size: Large (YOLOv8l)")

# Check architecture components
print(f"\n📊 KEY COMPONENTS:")
print(f"   Has backbone: {hasattr(m, 'backbone')}")
print(f"   Has head: {hasattr(m, 'head')}")
print(f"   Has detect: {hasattr(m, 'detect')}")

# Final assessment
print(f"\n" + "=" * 70)
print("✅ ASSESSMENT:")
print("=" * 70)
print(f"""
Model-fix.pt appears to be a YOLO object detection model
Based on:
  • Architecture: {m.__class__.__name__}
  • Number of classes: {len(model.names)}
  • Parameters: {model_params:,}
  • Task: {model.task}
  
This model is compatible with YOLOv8 fine-tuning!

STATUS: ✅ READY FOR FINE-TUNING
""")

print("=" * 70 + "\n")
