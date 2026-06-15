#!/usr/bin/env python3
"""
Evaluate Finetuned YOLOv8s Model
Checks model accuracy, precision, recall, mAP scores on validation dataset
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def load_model(model_path):
    """Load the finetuned model"""
    if not os.path.exists(model_path):
        print(f"❌ Model tidak ditemukan: {model_path}")
        return None
    
    try:
        model = YOLO(model_path)
        print(f"✅ Model berhasil dimuat: {model_path}")
        print(f"   File size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def get_dataset_info():
    """Get dataset configuration"""
    dataset_yaml = "dataset/data.yaml"
    if not os.path.exists(dataset_yaml):
        print(f"❌ Dataset YAML tidak ditemukan: {dataset_yaml}")
        return None
    
    try:
        import yaml
        with open(dataset_yaml, 'r') as f:
            config = yaml.safe_load(f)
        print(f"✅ Dataset config dimuat dari {dataset_yaml}")
        print(f"   Total classes: {config.get('nc', 'N/A')}")
        return config
    except Exception as e:
        print(f"⚠️  Error reading dataset YAML: {e}")
        return None


def evaluate_model(model, dataset_yaml_path="dataset/data.yaml"):
    """
    Evaluate model on validation dataset
    Returns metrics dictionary
    """
    print("\n" + "="*70)
    print("EVALUASI MODEL - VALIDATION DATASET")
    print("="*70)
    
    try:
        results = model.val(
            data=dataset_yaml_path,
            imgsz=640,
            batch=16,
            verbose=False,
            device=0,  # Use GPU if available, else CPU
            workers=4
        )
        
        return results
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        return None


def display_results(results, model):
    """Display evaluation results in human-readable format"""
    print("\n" + "="*70)
    print("HASIL EVALUASI MODEL")
    print("="*70)
    
    if results is None:
        print("❌ Tidak ada hasil evaluasi")
        return
    
    # Metrics yang tersedia
    try:
        metrics = {
            'box_loss': getattr(results, 'box.loss', None),
            'cls_loss': getattr(results, 'cls.loss', None),
            'dfl_loss': getattr(results, 'dfl.loss', None),
            'mAP50': getattr(results, 'box.map50', None),
            'mAP50_95': getattr(results, 'box.map', None),
            'Precision': getattr(results, 'box.mp', None),
            'Recall': getattr(results, 'box.mr', None),
        }
        
        print("\n📊 METRIK AKURASI:")
        print("-" * 70)
        if metrics['mAP50'] is not None:
            print(f"  mAP@50:        {metrics['mAP50']:.4f} ({metrics['mAP50']*100:.2f}%)")
        if metrics['mAP50_95'] is not None:
            print(f"  mAP@50-95:     {metrics['mAP50_95']:.4f} ({metrics['mAP50_95']*100:.2f}%)")
        if metrics['Precision'] is not None:
            print(f"  Precision:     {metrics['Precision']:.4f} ({metrics['Precision']*100:.2f}%)")
        if metrics['Recall'] is not None:
            print(f"  Recall:        {metrics['Recall']:.4f} ({metrics['Recall']*100:.2f}%)")
        
        print("\n📉 LOSS METRICS:")
        print("-" * 70)
        if metrics['box_loss'] is not None:
            print(f"  Box Loss:      {metrics['box_loss']:.4f}")
        if metrics['cls_loss'] is not None:
            print(f"  Class Loss:    {metrics['cls_loss']:.4f}")
        if metrics['dfl_loss'] is not None:
            print(f"  DFL Loss:      {metrics['dfl_loss']:.4f}")
        
        # Model info
        print("\n🤖 INFORMASI MODEL:")
        print("-" * 70)
        print(f"  Model: {model.model_name}")
        print(f"  Task: {model.task}")
        print(f"  Device: {model.device}")
        
        # Print full results object
        print("\n📋 DETAILED METRICS:")
        print("-" * 70)
        print(results)
        
    except Exception as e:
        print(f"Error parsing results: {e}")
        print(f"\nRaw results: {results}")


def calculate_inference_stats(model):
    """Calculate inference speed statistics"""
    print("\n" + "="*70)
    print("STATISTIK INFERENCE (KECEPATAN)")
    print("="*70)
    
    try:
        # Create dummy image for speed testing
        import cv2
        import numpy as np
        
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        # Warmup
        _ = model.predict(dummy_img, verbose=False)
        
        # Speed test
        import time
        start = time.time()
        for _ in range(10):
            _ = model.predict(dummy_img, verbose=False)
        elapsed = (time.time() - start) / 10
        
        print(f"  Inference time per image: {elapsed*1000:.2f} ms")
        print(f"  FPS (theoretical):         {1/elapsed:.1f}")
        
    except Exception as e:
        print(f"⚠️  Could not calculate inference stats: {e}")


def save_evaluation_report(model_name, results):
    """Save evaluation report to file"""
    try:
        report_path = f"evaluation_report_{model_name.replace('.pt', '')}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("LAPORAN EVALUASI MODEL\n")
            f.write("="*70 + "\n\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Results:\n{results}\n")
        
        print(f"\n✅ Laporan evaluasi disimpan ke: {report_path}")
    except Exception as e:
        print(f"⚠️  Could not save report: {e}")


def main():
    """Main evaluation workflow"""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "EVALUASI MODEL FINETUNED YOLOV8S" + " "*21 + "║")
    print("╚" + "="*68 + "╝")
    
    # Step 1: Check if model file exists
    model_path = "finetuned_yolov8s.pt"
    if not os.path.exists(model_path):
        print(f"\n❌ File model tidak ditemukan: {model_path}")
        print(f"   Cek apakah file ada di: {os.path.abspath(model_path)}")
        return
    
    # Step 2: Load model
    print("\n📦 LOADING MODEL...")
    print("-" * 70)
    model = load_model(model_path)
    if model is None:
        return
    
    # Step 3: Get dataset info
    print("\n📂 LOADING DATASET INFO...")
    print("-" * 70)
    dataset_config = get_dataset_info()
    
    # Step 4: Evaluate on validation dataset
    print("\n🔍 MENGEVALUASI MODEL...")
    print("-" * 70)
    results = evaluate_model(model)
    
    # Step 5: Display results
    if results is not None:
        display_results(results, model)
        
        # Step 6: Calculate inference speed
        calculate_inference_stats(model)
        
        # Step 7: Save report
        save_evaluation_report(model_path.split('/')[-1], results)
    
    print("\n" + "="*70)
    print("✅ EVALUASI SELESAI")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
