"""
Download BISINDOv2 dataset from Roboflow (same as GitHub project)
Dataset: 3.2k images, 36 classes
"""
import os
from roboflow import Roboflow

# API key from GitHub repository (public)
API_KEY = "moOAxzoPZOtIzhyyco0r"

# Initialize Roboflow
rf = Roboflow(api_key=API_KEY)

# Get the project
project = rf.workspace("bisindo-qndjb").project("bisindov2")

# Download YOLOv8 format
print("Downloading BISINDOv2 dataset (3.2k images, 36 classes)...")
dataset = project.version(1).download("yolov8")

print(f"\nDataset downloaded to: {dataset.location}")
print("\nDataset structure:")
print(f"- Train: {dataset.location}/train")
print(f"- Valid: {dataset.location}/valid")
print(f"- Test: {dataset.location}/test")
print(f"- data.yaml: {dataset.location}/data.yaml")

# Read and display data.yaml info
yaml_path = os.path.join(dataset.location, "data.yaml")
if os.path.exists(yaml_path):
    print("\n" + "="*60)
    print("data.yaml contents:")
    print("="*60)
    with open(yaml_path, 'r') as f:
        print(f.read())
