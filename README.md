# Real-time BISINDO Sign Language Translator

Website aplikasi penerjemah bahasa isyarat BISINDO secara real-time menggunakan AI (YOLO) dengan output teks dan audio.

## 🎯 Fitur Utama
- ✅ Deteksi & klasifikasi gesture BISINDO menggunakan YOLOv11 (end-to-end)
- ✅ 36 gesture BISINDO (26 huruf + 10 kata)
- ✅ Output teks Bahasa Indonesia
- ✅ Text-to-Speech (audio) otomatis
- ✅ WebSocket untuk komunikasi real-time
- ✅ Optimasi performa untuk CPU dan GPU
- ✅ Prediction stabilization untuk hasil lebih akurat

## 🏗️ Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT (Browser)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐│
│  │   Webcam     │→ │  Next.js App │→ │  WebSocket Client      ││
│  │  Capture     │  │  (React)     │  │  + Web Speech API      ││
│  └──────────────┘  └──────────────┘  └────────────────────────┘│
└─────────────────────────────┬───────────────────────────────────┘
                              │ WebSocket (Base64 frames)
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     BACKEND SERVER (FastAPI)                     │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              WebSocket Handler (Async)                    │  │
│  └───────────────────────────┬──────────────────────────────┘  │
│                              ↓                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  STEP 1: YOLO Gesture Detection (BISINDOv2)              │  │
│  │  - Input: Frame dari webcam (640x640)                     │  │
│  │  - Output: Detected gestures + bounding boxes            │  │
│  │  - Model: YOLOv11 custom trained (99.32% mAP50)          │  │
│  │  - Classes: 36 gestures (A-Z + words)                    │  │
│  └───────────────────────────┬──────────────────────────────┘  │
│                              ↓                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  STEP 2: Prediction Stabilization                        │  │
│  │  - Confidence threshold filtering (0.5 minimum)           │  │
│  │  - Temporal smoothing (3-frame window)                   │  │
│  │  - Cooldown mechanism (500ms)                            │  │
│  └───────────────────────────┬──────────────────────────────┘  │
│                              ↓                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  STEP 3: Text Generation & Response                      │  │
│  │  - Convert gesture ke teks Indonesia                      │  │
│  │  - Send via WebSocket ke client                           │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────┬───────────────────────────────────┘
                              │ WebSocket (JSON response)
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT (Browser)                         │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Display Text + Trigger Web Speech API (TTS)             │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 📊 Flow Real-time Sistem

```
1. User membuka webcam di browser
   ↓
2. Frontend capture frame (30 FPS)
   ↓
3. Frame dikirim via WebSocket ke backend (Base64)
   ↓
4. Backend: YOLO BISINDOv2 mendeteksi gesture langsung
   ↓
5. Jika gesture terdeteksi dengan confidence > 0.5 → Process
   ↓
6. Prediction Stabilizer: Smoothing 3-frame window
   ↓
7. Jika stabil → Kirim hasil (cooldown 500ms)
   ↓
8. Backend kirim JSON: {gesture: "A", confidence: 0.85}
   ↓
9. Frontend tampilkan teks dan trigger TTS
   ↓
10. Audio keluar dari speaker
```

## 📁 Struktur Project

```
bisindo-translator/
│
├── backend/                       # FastAPI Backend
│   ├── main.py                   # Entry point FastAPI
│   ├── requirements.txt          # Python dependencies
│   ├── config.py                 # Configuration
│   │
│   ├── models/                   # AI Models
│   │   ├── yolo_gesture_detector.py  # YOLO BISINDOv2 detector
│   │   └── weights/             # Model weights
│   │       └── yolo_hand_detector.pt
│   │
│   ├── services/                 # Business Logic
│   │   ├── inference_service_v2.py # Main inference pipeline
│   │   └── prediction_stabilizer.py # Stabilize predictions
│   │
│   ├── utils/                    # Utilities
│   │   ├── image_processing.py  # OpenCV utils
│   │   └── websocket_manager.py # WebSocket handler
│   │
│   └── api/                      # API Routes
│       └── websocket_route.py   # WebSocket endpoint
│
├── frontend/                      # Next.js Frontend
│   ├── package.json
│   ├── next.config.js
│   │
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx         # Main page
│   │   │   └── layout.tsx       # Root layout
│   │   │
│   │   ├── components/
│   │   │   ├── WebcamCapture.tsx    # Webcam component
│   │   │   ├── GestureDisplay.tsx   # Display results
│   │   │   └── TTSController.tsx    # Text-to-Speech
│   │   │
│   │   ├── hooks/
│   │   │   ├── useWebSocket.ts      # WebSocket hook
│   │   │   └── useWebcam.ts         # Webcam hook
│   │   │
│   │   └── utils/
│   │       ├── websocket.ts         # WebSocket client
│   │       └── tts.ts               # TTS utility
│   │
│   └── public/
│       └── images/
│
├── docs/                          # Documentation
│   ├── ARCHITECTURE.md           # Technical architecture
│   ├── CLIENT_GUIDE.md           # Non-technical guide
│   └── DEPLOYMENT.md             # Deployment guide
│
└── scripts/                       # Training & Utils
    ├── train_yolo.py             # Train YOLO model
    ├── train_classifier.py       # Train CNN classifier
    └── download_dataset.py       # Download BISINDO from Roboflow
```

## 🚀 Technology Stack

### Backend
- **Framework**: FastAPI 0.104+
- **AI/ML**: 
  - YOLOv11 (Ultralytics) - Custom trained BISINDOv2
  - PyTorch 2.0+
  - TorchVision
- **Computer Vision**: OpenCV 4.8+
- **Real-time**: WebSocket (native FastAPI)
- **Server**: Uvicorn (ASGI)

### Frontend
- **Framework**: Next.js 14 (App Router)
- **Language**: TypeScript
- **UI**: Tailwind CSS
- **Real-time**: WebSocket API
- **Audio**: Web Speech API (browser native)

### Dataset & Model
- **Source**: Roboflow BISINDOv2 Dataset
- **Classes**: 36 gestures (A-Z + Apa, Halo, ILoveYou, Kamu, Malam, Nama, Pagi, Saya, Selamat-Terimakasih, Siapa)
- **Format**: YOLO format
- **Model Performance**: 99.32% mAP50
- **Training**: 25 epochs with YOLOv11

## 🗂️ Pengolahan Dataset

### Dataset Source
Project ini menggunakan **BISINDOv2** dataset dari Roboflow yang berisi 36 gesture BISINDO:
- **26 huruf**: A-Z (alphabet BISINDO)
- **10 kata umum**: Apa, Halo, ILoveYou, Kamu, Malam, Nama, Pagi, Saya, Selamat, Terimakasih, Siapa

### Dataset Statistics
```
Total Dataset: ~3,000+ images
- Training Set: ~2,400 images (80%)
- Validation Set: ~300 images (10%)
- Test Set: ~300 images (10%)

Format: YOLO format (.txt annotations)
Image Size: Variable (auto-resized to 640x640 saat training)
Augmentations: Roboflow preprocessing applied
```

### Download Dataset
Dataset otomatis diunduh dari Roboflow menggunakan API key:

```bash
# Activate virtual environment terlebih dahulu
cd scripts

# Download BISINDOv2 dataset
python download_bisindov2.py

# Dataset akan tersimpan di:
# BISINDOv2-1/
#   ├── train/
#   │   ├── images/
#   │   └── labels/
#   ├── valid/
#   │   ├── images/
#   │   └── labels/
#   └── data.yaml
```

### Dataset Structure
```
BISINDOv2-1/
│
├── data.yaml                    # YOLO configuration file
│   - path: Dataset root path
│   - train: Training images path
│   - val: Validation images path
│   - names: List of 36 class names
│
├── train/
│   ├── images/                 # Training images (JPG/PNG)
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   │
│   └── labels/                 # YOLO format annotations
│       ├── image_001.txt       # Format: <class_id> <x_center> <y_center> <width> <height>
│       ├── image_002.txt
│       └── ...
│
└── valid/
    ├── images/                 # Validation images
    └── labels/                 # Validation annotations
```

### YOLO Label Format
Setiap file `.txt` berisi bounding box dalam format YOLO:
```
<class_id> <x_center> <y_center> <width> <height>

Contoh:
0 0.5123 0.4567 0.2345 0.3456
```
- `class_id`: Index gesture (0-35)
- `x_center, y_center`: Koordinat center (normalized 0-1)
- `width, height`: Dimensi box (normalized 0-1)

### Data Verification
Verifikasi dataset sebelum training:
```bash
cd scripts

# Verify dataset integrity
python verify_dataset.py

# Analyze dataset statistics
python analyze_bisindov2.py

# Output:
# ✅ Class distribution
# ✅ Image dimensions
# ✅ Annotation quality
# ✅ Missing files check
```

## 🔬 Pengembangan Model

### Model Architecture
**YOLOv11n (nano)** - Lightweight & Fast
- Backbone: CSPDarknet
- Neck: PANet
- Head: YOLO Detection Head
- Parameters: ~2.6M
- Model size: ~6MB
- Ideal untuk real-time inference

### Training Pipeline

#### 1. Prepare Training Environment
```bash
# Pastikan dataset sudah didownload
cd scripts

# Verify CUDA availability (optional)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

#### 2. Start Training
```bash
cd scripts

# Train YOLOv11 dengan BISINDOv2 dataset
python train_bisindov2.py

# Training configuration:
# - Model: YOLOv11n (nano)
# - Epochs: 25
# - Batch size: 16
# - Image size: 640x640
# - Optimizer: AdamW
# - Learning rate: 0.001
# - Augmentations: Enabled
```

#### 3. Training Parameters
```python
# Default training settings di train_bisindov2.py
model.train(
    data='../BISINDOv2-1/data.yaml',
    epochs=25,
    imgsz=640,
    batch=16,
    device='cuda:0',        # GPU (atau 'cpu')
    workers=8,
    project='../runs/detect',
    name='bisindov2_25ep',
    exist_ok=False,
    pretrained=True,
    optimizer='AdamW',
    verbose=True,
    seed=42,
    
    # Data augmentation
    hsv_h=0.015,           # Hue augmentation
    hsv_s=0.7,             # Saturation
    hsv_v=0.4,             # Value
    degrees=0.0,           # Rotation
    translate=0.1,         # Translation
    scale=0.5,             # Scale
    fliplr=0.5,            # Horizontal flip
    mosaic=1.0,            # Mosaic augmentation
    mixup=0.0,             # Mixup
)
```

#### 4. Training Monitoring
Training progress ditampilkan real-time:
```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/25      2.1G      1.234      0.876      1.123         52        640
  2/25      2.1G      1.012      0.654      0.987         48        640
  ...
 25/25      2.1G      0.234      0.123      0.198         45        640

Training complete (0.5 hours)
Results saved to runs/detect/bisindov2_25ep/
```

#### 5. Training Output
```
runs/detect/bisindov2_25ep/
│
├── weights/
│   ├── best.pt              # Best model (highest mAP)
│   └── last.pt              # Last epoch model
│
├── results.png              # Training curves (loss, mAP, precision, recall)
├── confusion_matrix.png     # Confusion matrix
├── F1_curve.png            # F1-score curve
├── PR_curve.png            # Precision-Recall curve
├── P_curve.png             # Precision curve
├── R_curve.png             # Recall curve
│
├── val_batch0_pred.jpg     # Validation predictions sample
├── val_batch1_pred.jpg
│
└── args.yaml               # Training arguments
```

### Model Validation

#### Automatic Validation
Validation otomatis dilakukan setiap epoch:
```
Validating...
Class     Images  Instances      P      R  mAP50  mAP50-95
  all        300       1523  0.985  0.976  0.993     0.867

Per-class results:
     A        300         42  0.990  0.980  0.995     0.880
     B        300         38  0.985  0.975  0.990     0.865
   ...
  Siapa      300         40  0.988  0.978  0.994     0.875
```

#### Manual Validation
Validasi model dengan script terpisah:
```bash
cd scripts

# Validate trained model
python validate_bisindov2_model.py

# Output:
# ✅ mAP50: 99.32%
# ✅ mAP50-95: 86.7%
# ✅ Precision: 98.5%
# ✅ Recall: 97.6%
# ✅ F1-score: 98.0%
```

### Model Performance Metrics

#### Final Results (25 epochs)
```
╔═══════════════════════════════════════╗
║     BISINDOv2 Model Performance       ║
╠═══════════════════════════════════════╣
║ mAP@0.5          │  99.32%            ║
║ mAP@0.5:0.95     │  86.7%             ║
║ Precision        │  98.5%             ║
║ Recall           │  97.6%             ║
║ F1-Score         │  98.0%             ║
╠═══════════════════════════════════════╣
║ Model Size       │  ~6MB              ║
║ Parameters       │  2.6M              ║
║ Inference (GPU)  │  10-30ms/frame     ║
║ Inference (CPU)  │  110-200ms/frame   ║
╚═══════════════════════════════════════╝
```

#### Per-Class Accuracy
Semua 36 classes memiliki mAP50 > 98%:
```
Top 5 Performing Classes:
1. A       - 99.5% mAP50
2. Halo    - 99.4% mAP50
3. Saya    - 99.3% mAP50
4. B       - 99.1% mAP50
5. Pagi    - 99.0% mAP50

Lowest (still excellent):
32. Q      - 98.2% mAP50
```

### Model Testing

#### Test Single Image
```bash
cd scripts

# Test model dengan single image
python test_model.py --image path/to/test_image.jpg

# Output:
# Detected: "A" (confidence: 0.95)
# Processing time: 25ms
# Image saved to: runs/detect/test_results/
```

#### Test Webcam Real-time
```bash
cd scripts

# Test real-time detection
python test_webcam.py

# Features:
# - Real-time webcam feed
# - Bounding box visualization
# - Confidence display
# - FPS counter
# - Press 'q' to quit
```

### Model Optimization

#### Export untuk Production
```bash
cd backend

# Export ke ONNX (cross-platform)
python -c "
from ultralytics import YOLO
model = YOLO('../model_fix.pt')
model.export(format='onnx', dynamic=True, simplify=True)
"

# Export ke TorchScript (PyTorch optimized)
python -c "
from ultralytics import YOLO
model = YOLO('../model_fix.pt')
model.export(format='torchscript')
"
```

#### Quantization (Optional)
Untuk performa lebih cepat di CPU:
```bash
# INT8 quantization (requires calibration data)
python -c "
from ultralytics import YOLO
model = YOLO('../runs/detect/bisindov2_25ep/weights/best.pt')
model.export(format='onnx', int8=True)
"
```

### Transfer Learning (Optional)

Jika ingin fine-tune dengan data baru:
```python
from ultralytics import YOLO

# Load pretrained BISINDOv2 model
model = YOLO('../model_fix.pt')

# Fine-tune dengan new dataset
model.train(
    data='path/to/new_data.yaml',
    epochs=10,
    imgsz=640,
    batch=16,
    freeze=10,  # Freeze first 10 layers
)
```

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+ 
- Node.js 18+ & npm
- (Optional) NVIDIA GPU dengan CUDA untuk performa optimal

### Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Windows CMD:
# .venv\Scripts\activate.bat

# Linux/Mac:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Frontend Setup
```bash
cd frontend
npm install
```

### Model Setup
Model YOLO BISINDOv2 sudah tersedia di root directory dengan nama:
```
model_fix.pt
```

Path di config:
```
# backend/config.py
YOLO_MODEL_PATH: str = "../model_fix.pt"
```

Model file ini adalah hasil training dengan 99.32% mAP50 accuracy.
Jika ingin train ulang model, lihat documentation di `TRAINING_GUIDE.md`.

## 🏃 Running the Application

### 1. Start Backend Server
```bash
cd backend

# Pastikan virtual environment aktif
# .\.venv\Scripts\Activate.ps1

# Run server
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend akan berjalan di: `http://localhost:8000`
API Documentation: `http://localhost:8000/docs`

### 2. Start Frontend (Terminal Baru)
```bash
cd frontend
npm run dev
```

Frontend akan berjalan di: `http://localhost:3000`

### 3. Access Application
Buka browser dan akses: `http://localhost:3000`

### Configuration
Edit `backend/config.py` untuk mengubah settings:
- `USE_GPU`: Set `True` untuk GPU, `False` untuk CPU
- `YOLO_CONFIDENCE_THRESHOLD`: Minimum confidence (default: 0.5)
- `STABILIZATION_ENABLED`: Enable/disable prediction smoothing
- `COOLDOWN_MS`: Delay antar deteksi (default: 500ms)

## 🎯 Optimasi Performa Real-time

### 1. Hardware-Dependent Performance
Performance sangat bergantung pada hardware yang digunakan:

**GPU (CUDA-enabled):**
- Processing time: ~10-30ms per frame
- Frame rate: 30-60 FPS
- Recommended untuk production
- Smooth & instant response

**CPU:**
- Processing time: ~110-200ms per frame  
- Frame rate: 5-9 FPS
- Ada delay terasa
- Cukup untuk development/demo

### 2. YOLO Optimization (BISINDOv2)
- Model: YOLOv11 custom trained
- Input size: 640x640 (optimized untuk CPU)
- Confidence threshold: 0.5
- IOU threshold: 0.45
- Model accuracy: 99.32% mAP50

### 3. Prediction Stabilization
- Confidence threshold: 0.5 minimum
- Temporal smoothing: 3-frame window voting
- Cooldown period: 500ms antar gesture baru
- Frame skip: Process setiap 3 frame untuk CPU

### 4. WebSocket Optimization
- Async processing di backend
- Base64 frame transfer (efficient)
- JSON response (lightweight)
- Connection pooling

### 5. Enable GPU (Optional)
Untuk performa optimal, install PyTorch dengan CUDA:
```bash
# Uninstall existing PyTorch
pip uninstall torch torchvision

# Install PyTorch with CUDA (contoh untuk CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Set config.py
USE_GPU = True
```

## 📈 Expected Performance

### Latency Breakdown
**GPU Setup:**
- Webcam capture: ~33ms (30 FPS)
- WebSocket transfer: ~20-50ms
- YOLO inference: ~10-30ms
- Stabilization: ~5ms
- WebSocket response: ~20-50ms
- TTS trigger: ~10ms
- **Total**: ~100-200ms ✅ (excellent untuk real-time)

**CPU Setup:**
- Webcam capture: ~33ms (30 FPS)
- WebSocket transfer: ~20-50ms
- YOLO inference: ~110-200ms
- Stabilization: ~5ms
- WebSocket response: ~20-50ms
- TTS trigger: ~10ms
- **Total**: ~300-500ms ⚠️ (usable, ada delay)

### Recommended Hardware
**Development:**
- CPU: Intel i5/AMD Ryzen 5 atau lebih tinggi
- RAM: 8GB minimum
- OS: Windows 10/11, Ubuntu 20.04+, macOS

**Production (Optimal):**
- GPU: NVIDIA GTX 1650+ atau RTX series
- CPU: Intel i7/AMD Ryzen 7
- RAM: 16GB
- Cloud Alternative: AWS/Azure/GCP dengan GPU instance

## 🔐 Best Practices

1. **Security**
   - CORS configuration di `config.py`
   - WebSocket rate limiting (optional)
   - Input validation untuk frame data

2. **Error Handling**
   - Graceful fallback jika model gagal load
   - Auto-reconnect untuk WebSocket
   - User feedback yang informatif

3. **Monitoring & Logging**
   - Log inference time per frame
   - Track prediction confidence distribution
   - Monitor WebSocket connections
   - Logs tersimpan di `backend/logs/`

4. **Performance Tuning**
   - Adjust `FRAME_SKIP_INTERVAL` di config
   - Tune `YOLO_CONFIDENCE_THRESHOLD` sesuai kebutuhan
   - Enable/disable stabilization berdasarkan use case

## 📚 Documentation

- `PROJECT_SUMMARY.md` - Overview lengkap project
- `QUICKSTART.md` - Quick start guide
- `DEPLOYMENT_GUIDE.md` - Deployment instructions
- `TESTING_GUIDE.md` - Testing procedures
- `GESTURE_REFERENCE.md` - List semua 36 gestures

## 🐛 Troubleshooting

**Backend tidak start:**
- Pastikan virtual environment aktif
- Check dependencies: `pip install -r requirements.txt`
- Verify model path di `config.py`

**Performance lambat:**
- Set `USE_GPU = False` di config jika tidak ada GPU
- Increase `FRAME_SKIP_INTERVAL` untuk CPU
- Reduce `YOLO_INPUT_SIZE` ke 416

**WebSocket gagal connect:**
- Pastikan backend berjalan di port 8000
- Check CORS settings di `config.py`
- Refresh browser

## 📝 License
MIT License

## 👤 Author
Freelance Project - Sign Language Translator

---

**Note**: Performance bergantung pada hardware. Untuk production optimal, gunakan GPU. Model sudah trained dengan accuracy 99.32% mAP50.
