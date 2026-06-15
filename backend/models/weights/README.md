# Model Weights Directory

This directory contains trained model weights:

## Files
- `yolo_hand_best.pt` - YOLOv8 hand detection model
- `gesture_cnn.pth` - CNN gesture classification model

## Training
Train models menggunakan scripts:
```bash
python scripts/train_yolo.py
python scripts/train_classifier.py
```

## Download
Jika model sudah tersedia, place files here.

## .gitignore
Model weights tidak di-commit ke git karena ukuran besar.
