"""
Validate GitHub's bisindo.pt model with the BISINDOv2 dataset
to see what mAP they actually achieved
"""
from ultralytics import YOLO
import os

if __name__ == '__main__':
    # Model from GitHub
    model_path = "bisindo_github.pt"

    # Dataset that GitHub used
    dataset_yaml = "BISINDOv2-1/data.yaml"

    print("="*70)
    print("VALIDATING GITHUB MODEL (bisindo.pt) WITH BISINDOv2 DATASET")
    print("="*70)

    if not os.path.exists(model_path):
        print(f"\n❌ ERROR: Model file not found: {model_path}")
        print("   Please download bisindo.pt from GitHub first")
        exit(1)

    if not os.path.exists(dataset_yaml):
        print(f"\n❌ ERROR: Dataset not found: {dataset_yaml}")
        exit(1)

    print(f"\n📁 Model: {model_path}")
    print(f"📁 Dataset: {dataset_yaml}")

    # Load model
    print(f"\n⏳ Loading model...")
    model = YOLO(model_path)

    # Validate on the dataset it was trained on
    print(f"\n⏳ Running validation on BISINDOv2 valid dataset...")
    print("   This will show the actual performance on the original dataset")
    print()

    results = model.val(data=dataset_yaml, split='val', save_json=False, save_hybrid=False, workers=0)

    # Print results
    print("\n" + "="*70)
    print("VALIDATION RESULTS")
    print("="*70)
    print(f"Precision:     {results.results_dict['metrics/precision(B)']:.4f} ({results.results_dict['metrics/precision(B)']*100:.2f}%)")
    print(f"Recall:        {results.results_dict['metrics/recall(B)']:.4f} ({results.results_dict['metrics/recall(B)']*100:.2f}%)")
    print(f"mAP50:         {results.results_dict['metrics/mAP50(B)']:.4f} ({results.results_dict['metrics/mAP50(B)']*100:.2f}%)")
    print(f"mAP50-95:      {results.results_dict['metrics/mAP50-95(B)']:.4f} ({results.results_dict['metrics/mAP50-95(B)']*100:.2f}%)")
    print("="*70)

    if results.results_dict['metrics/mAP50(B)'] > 0.5:
        print("\n✅ GOOD MODEL: mAP50 > 50% - This dataset approach works!")
    else:
        print(f"\n⚠️  POOR MODEL: mAP50 = {results.results_dict['metrics/mAP50(B)']*100:.2f}%")
        print("   Even on the original dataset, this approach has low accuracy")
