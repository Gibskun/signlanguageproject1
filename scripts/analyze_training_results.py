"""
Analyze BISINDOv2 training results
"""
import pandas as pd
import matplotlib.pyplot as plt

# Read results
results_path = "runs/detect/bisindov2_25ep/results.csv"
df = pd.read_csv(results_path)
df.columns = df.columns.str.strip()

print("="*70)
print("BISINDOv2 TRAINING RESULTS (25 EPOCHS)")
print("="*70)

# Final epoch results
final = df.iloc[-1]
best_idx = df['metrics/mAP50(B)'].idxmax()
best = df.iloc[best_idx]

print(f"\n📊 FINAL RESULTS (Epoch 25):")
print(f"   Precision:     {final['metrics/precision(B)']:.4f} ({final['metrics/precision(B)']*100:.2f}%)")
print(f"   Recall:        {final['metrics/recall(B)']:.4f} ({final['metrics/recall(B)']*100:.2f}%)")
print(f"   mAP50:         {final['metrics/mAP50(B)']:.4f} ({final['metrics/mAP50(B)']*100:.2f}%)")
print(f"   mAP50-95:      {final['metrics/mAP50-95(B)']:.4f} ({final['metrics/mAP50-95(B)']*100:.2f}%)")

print(f"\n🏆 BEST RESULTS (Epoch {best_idx+1}):")
print(f"   Precision:     {best['metrics/precision(B)']:.4f} ({best['metrics/precision(B)']*100:.2f}%)")
print(f"   Recall:        {best['metrics/recall(B)']:.4f} ({best['metrics/recall(B)']*100:.2f}%)")
print(f"   mAP50:         {best['metrics/mAP50(B)']:.4f} ({best['metrics/mAP50(B)']*100:.2f}%)")
print(f"   mAP50-95:      {best['metrics/mAP50-95(B)']:.4f} ({best['metrics/mAP50-95(B)']*100:.2f}%)")

print(f"\n📈 TRAINING PROGRESSION:")
print(f"   Epoch 1:  mAP50 = {df.iloc[0]['metrics/mAP50(B)']*100:.2f}%")
print(f"   Epoch 5:  mAP50 = {df.iloc[4]['metrics/mAP50(B)']*100:.2f}%")
print(f"   Epoch 10: mAP50 = {df.iloc[9]['metrics/mAP50(B)']*100:.2f}%")
print(f"   Epoch 15: mAP50 = {df.iloc[14]['metrics/mAP50(B)']*100:.2f}%")
print(f"   Epoch 20: mAP50 = {df.iloc[19]['metrics/mAP50(B)']*100:.2f}%")
print(f"   Epoch 25: mAP50 = {df.iloc[24]['metrics/mAP50(B)']*100:.2f}%")

print(f"\n🎯 COMPARISON WITH GITHUB MODEL:")
print(f"   GitHub model:  mAP50 = 99.18%")
print(f"   Our model:     mAP50 = {best['metrics/mAP50(B)']*100:.2f}%")
print(f"   Difference:    {(best['metrics/mAP50(B)'] - 0.9918)*100:+.2f}%")

print(f"\n" + "="*70)
if best['metrics/mAP50(B)'] >= 0.99:
    print("✅ EXCELLENT: mAP50 >= 99% - Matching GitHub performance!")
elif best['metrics/mAP50(B)'] >= 0.95:
    print("✅ VERY GOOD: mAP50 >= 95% - Close to GitHub!")
elif best['metrics/mAP50(B)'] >= 0.90:
    print("✅ GOOD: mAP50 >= 90% - Usable model!")
elif best['metrics/mAP50(B)'] >= 0.70:
    print("⚠️  MODERATE: mAP50 70-90% - Needs improvement")
else:
    print("❌ POOR: mAP50 < 70% - Not usable")
print("="*70)

print(f"\n📁 Model saved to:")
print(f"   Best:  runs/detect/bisindov2_25ep/weights/best.pt")
print(f"   Last:  runs/detect/bisindov2_25ep/weights/last.pt")

# Training time
total_time = df['time'].sum()
hours = int(total_time // 3600)
minutes = int((total_time % 3600) // 60)
print(f"\n⏱️  Training time: {hours}h {minutes}m")
