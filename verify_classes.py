"""Verify class names match between model and config"""
from ultralytics import YOLO
import sys
import os
sys.path.append('backend')
from config import settings

# Load model using config path
model_path = os.path.join('model', settings.YOLO_MODEL_PATH.replace('../model/', ''))
model = YOLO(model_path)
model_names = list(model.names.values())
config_names = settings.CLASS_NAMES

print(f"Model classes: {len(model_names)}")
print(f"Config classes: {len(config_names)}")
print(f"Match: {model_names == config_names}")

if model_names != config_names:
    print("\n⚠️ Differences found:")
    for i in range(max(len(model_names), len(config_names))):
        model_name = model_names[i] if i < len(model_names) else "MISSING"
        config_name = config_names[i] if i < len(config_names) else "MISSING"
        if model_name != config_name:
            print(f"  Index {i}: Model='{model_name}', Config='{config_name}'")
else:
    print("\n✅ All class names match perfectly!")
