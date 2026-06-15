# 📊 DATASET SETUP GUIDE - Step by Step

Panduan lengkap untuk setup dataset BISINDO untuk training model detection dan classification.

---

## 📋 Table of Contents
1. [Overview Dataset](#overview-dataset)
2. [Opsi 1: Download dari Roboflow](#opsi-1-download-dari-roboflow)
3. [Opsi 2: Prepare Dataset Manual](#opsi-2-prepare-dataset-manual)
4. [Opsi 3: Menggunakan Dataset Public](#opsi-3-menggunakan-dataset-public)
5. [Verifikasi Dataset](#verifikasi-dataset)
6. [Struktur Dataset yang Dibutuhkan](#struktur-dataset-yang-dibutuhkan)

---

## 📖 Overview Dataset

Untuk project ini, kita membutuhkan **2 jenis dataset**:

### 1. **YOLO Dataset (Hand Detection)**
- **Format**: YOLO (images + labels .txt)
- **Tujuan**: Mendeteksi posisi tangan dalam frame
- **Struktur**:
  ```
  dataset_yolo/
  ├── train/
  │   ├── images/     # Gambar training
  │   └── labels/     # Label YOLO (.txt)
  ├── valid/
  │   ├── images/     # Gambar validation
  │   └── labels/     # Label YOLO (.txt)
  └── data.yaml       # Config file
  ```

### 2. **Classification Dataset (Gesture Recognition)**
- **Format**: Image folders by class
- **Tujuan**: Mengklasifikasikan gesture BISINDO (A, B, C, dst)
- **Struktur**:
  ```
  dataset_classifier/
  ├── train/
  │   ├── A/          # Semua gambar gesture A
  │   ├── B/          # Semua gambar gesture B
  │   ├── C/
  │   └── ...
  └── valid/
      ├── A/
      ├── B/
      ├── C/
      └── ...
  ```

---

## 🔥 Opsi 1: Download dari Roboflow (RECOMMENDED)

Roboflow adalah platform yang menyediakan dataset computer vision siap pakai.

### Step 1: Buat Account Roboflow
1. Kunjungi: https://roboflow.com/
2. Sign up (gratis untuk personal use)
3. Verify email

### Step 2: Cari atau Upload Dataset

#### **Opsi A: Gunakan Dataset Public**
1. Di dashboard, cari "BISINDO" atau "sign language" di search
2. Pilih dataset yang cocok (minimal 1000+ images)
3. Fork/Copy dataset ke workspace Anda

#### **Opsi B: Upload Dataset Sendiri**
1. Klik "Create New Project"
2. Pilih project type:
   - **Object Detection** (untuk YOLO - hand detection)
   - **Classification** (untuk gesture recognition)
3. Upload images dari dataset Anda
4. Annotate (label) images:
   - **Detection**: Draw bounding box di area tangan
   - **Classification**: Assign class label (A, B, C, dst)
5. Generate dataset version

### Step 3: Get API Key
1. Klik profile (pojok kanan atas)
2. Pilih "Roboflow API"
3. Copy API Key Anda (format: `aBcDeFgHiJkLmNoPqRsTuVwXyZ`)

### Step 4: Get Project Details
1. Buka project Anda
2. Catat:
   - **Workspace name**: (contoh: `john-doe-xyz123`)
   - **Project ID**: (contoh: `bisindo-hand-gestures`)
   - **Version**: (biasanya `1` untuk pertama kali)

### Step 5: Edit Script Download
1. Buka file: `scripts/download_dataset.py`
2. Edit bagian configuration:

```python
# Configuration
API_KEY = "aBcDeFgHiJkLmNoPqRsTuVwXyZ"  # ← Ganti dengan API key Anda
WORKSPACE = "john-doe-xyz123"            # ← Ganti dengan workspace name
PROJECT_ID = "bisindo-hand-gestures"     # ← Ganti dengan project ID
VERSION = 1                               # ← Version number
```

### Step 6: Run Download Script
```bash
# Pastikan virtual environment aktif
# Dari root folder project:

python scripts/download_dataset.py
```

### Step 7: Verifikasi Download
Script akan download dataset ke:
- `backend/models/weights/dataset_yolo/` - untuk YOLO
- `backend/models/weights/dataset_classifier/` - untuk classifier

---

## 🛠️ Opsi 2: Prepare Dataset Manual

Jika Anda sudah punya dataset sendiri (gambar gesture BISINDO).

### Dataset YOLO (Hand Detection)

#### Tools yang Dibutuhkan
- **LabelImg** atau **CVAT** untuk annotation
- Download LabelImg: https://github.com/HumanSignal/labelImg

#### Steps:
1. **Install LabelImg**:
   ```bash
   pip install labelImg
   labelImg
   ```

2. **Annotate Images**:
   - Open directory dengan images
   - Set format ke "YOLO"
   - Draw bounding box di area tangan
   - Save labels (akan generate file .txt)

3. **Organize Files**:
   ```bash
   backend/models/weights/dataset_yolo/
   ├── train/
   │   ├── images/
   │   │   ├── img001.jpg
   │   │   ├── img002.jpg
   │   │   └── ...
   │   └── labels/
   │       ├── img001.txt
   │       ├── img002.txt
   │       └── ...
   ├── valid/
   │   ├── images/
   │   └── labels/
   └── data.yaml
   ```

4. **Create data.yaml**:
   ```yaml
   # data.yaml
   train: ./train/images
   val: ./valid/images
   
   nc: 1  # number of classes (hanya "hand")
   names: ['hand']
   ```

### Dataset Classification (Gesture Recognition)

#### Steps:
1. **Organize by Class**:
   - Buat folder untuk setiap gesture (A, B, C, dst)
   - Pindahkan images ke folder masing-masing

2. **Split Train/Valid**:
   - 80% untuk training
   - 20% untuk validation

3. **Structure**:
   ```bash
   backend/models/weights/dataset_classifier/
   ├── train/
   │   ├── A/
   │   │   ├── gesture_a_001.jpg
   │   │   ├── gesture_a_002.jpg
   │   │   └── ...
   │   ├── B/
   │   │   ├── gesture_b_001.jpg
   │   │   └── ...
   │   └── ...
   └── valid/
       ├── A/
       ├── B/
       └── ...
   ```

**💡 Python Script untuk Auto-Split**:
```python
import os
import shutil
from pathlib import Path
import random

def split_dataset(source_dir, train_ratio=0.8):
    """Split images into train/valid"""
    
    source = Path(source_dir)
    train_dir = Path("backend/models/weights/dataset_classifier/train")
    valid_dir = Path("backend/models/weights/dataset_classifier/valid")
    
    # Get all class folders
    for class_folder in source.iterdir():
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.png"))
        
        # Shuffle
        random.shuffle(images)
        
        # Split
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        valid_images = images[split_idx:]
        
        # Create directories
        train_class_dir = train_dir / class_name
        valid_class_dir = valid_dir / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        valid_class_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files
        for img in train_images:
            shutil.copy(img, train_class_dir / img.name)
        
        for img in valid_images:
            shutil.copy(img, valid_class_dir / img.name)
        
        print(f"✅ {class_name}: {len(train_images)} train, {len(valid_images)} valid")

# Usage
split_dataset("path/to/your/images")
```

---

## 🌐 Opsi 3: Menggunakan Dataset Public

### Dataset Public yang Bisa Digunakan:

#### 1. **Kaggle Datasets**
- Link: https://www.kaggle.com/datasets
- Search: "sign language" atau "BISINDO"
- Download dan extract

**Steps**:
```bash
# Install Kaggle CLI
pip install kaggle

# Setup API token (dari Kaggle account settings)
# Download dataset
kaggle datasets download -d <dataset-name>

# Extract
unzip <dataset-name>.zip -d backend/models/weights/
```

#### 2. **Google Dataset Search**
- Link: https://datasetsearch.research.google.com/
- Search: "BISINDO gesture" atau "Indonesian sign language"

#### 3. **GitHub Repositories**
- Search di GitHub: "BISINDO dataset"
- Clone repository yang menyediakan dataset

**Example**:
```bash
git clone https://github.com/username/bisindo-dataset.git
cp -r bisindo-dataset/images backend/models/weights/dataset_classifier/
```

#### 4. **ASL/Other Sign Language Dataset (Alternative)**
Jika BISINDO tidak tersedia, bisa pakai dataset bahasa isyarat lain sebagai starting point:
- **ASL Alphabet**: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
- **Sign Language MNIST**: https://www.kaggle.com/datasets/datamunge/sign-language-mnist

⚠️ **Note**: Dataset non-BISINDO perlu di-adapt karena gesture bisa berbeda.

---

## ✅ Verifikasi Dataset

Setelah setup dataset, verifikasi struktur dengan menjalankan:

### Create Verification Script

**File**: `scripts/verify_dataset.py`
```python
"""
Verify Dataset Structure
Check apakah dataset structure sudah benar
"""

from pathlib import Path

def verify_yolo_dataset():
    """Verify YOLO dataset structure"""
    
    print("=" * 60)
    print("🔍 Verifying YOLO Dataset")
    print("=" * 60)
    
    yolo_path = Path("backend/models/weights/dataset_yolo")
    
    if not yolo_path.exists():
        print("❌ YOLO dataset not found!")
        return False
    
    # Check structure
    required = {
        'train/images': 0,
        'train/labels': 0,
        'valid/images': 0,
        'valid/labels': 0,
        'data.yaml': None
    }
    
    for path_str, expected_type in required.items():
        full_path = yolo_path / path_str
        
        if not full_path.exists():
            print(f"❌ Missing: {path_str}")
            return False
        
        if expected_type == 0:  # directory
            count = len(list(full_path.glob("*")))
            print(f"✅ {path_str}: {count} files")
        else:
            print(f"✅ {path_str}: exists")
    
    print("\n✅ YOLO dataset structure valid!")
    return True


def verify_classifier_dataset():
    """Verify classifier dataset structure"""
    
    print("\n" + "=" * 60)
    print("🔍 Verifying Classifier Dataset")
    print("=" * 60)
    
    classifier_path = Path("backend/models/weights/dataset_classifier")
    
    if not classifier_path.exists():
        print("❌ Classifier dataset not found!")
        return False
    
    # Check train folder
    train_path = classifier_path / "train"
    if not train_path.exists():
        print("❌ Missing train folder!")
        return False
    
    train_classes = [d for d in train_path.iterdir() if d.is_dir()]
    print(f"✅ Train classes: {len(train_classes)}")
    
    for cls in train_classes:
        count = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
        print(f"   - {cls.name}: {count} images")
    
    # Check valid folder
    valid_path = classifier_path / "valid"
    if not valid_path.exists():
        print("⚠️  Missing valid folder!")
        return False
    
    valid_classes = [d for d in valid_path.iterdir() if d.is_dir()]
    print(f"✅ Valid classes: {len(valid_classes)}")
    
    for cls in valid_classes:
        count = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
        print(f"   - {cls.name}: {count} images")
    
    print("\n✅ Classifier dataset structure valid!")
    return True


if __name__ == "__main__":
    yolo_ok = verify_yolo_dataset()
    classifier_ok = verify_classifier_dataset()
    
    print("\n" + "=" * 60)
    if yolo_ok and classifier_ok:
        print("✅ All datasets ready for training!")
        print("\nNext steps:")
        print("1. Train YOLO: python scripts/train_yolo.py")
        print("2. Train Classifier: python scripts/train_classifier.py")
    else:
        print("❌ Dataset setup incomplete. Please fix the issues above.")
    print("=" * 60)
```

### Run Verification
```bash
python scripts/verify_dataset.py
```

---

## 📂 Struktur Dataset yang Dibutuhkan (Summary)

### ✅ YOLO Dataset
```
backend/models/weights/dataset_yolo/
├── train/
│   ├── images/              # 800-1000+ images
│   │   ├── img_0001.jpg
│   │   ├── img_0002.jpg
│   │   └── ...
│   └── labels/              # Matching .txt files
│       ├── img_0001.txt     # Format: class x y w h (normalized)
│       ├── img_0002.txt
│       └── ...
├── valid/
│   ├── images/              # 200-300+ images
│   └── labels/
└── data.yaml                # Config file
```

**data.yaml example**:
```yaml
train: ./train/images
val: ./valid/images

nc: 1
names: ['hand']
```

### ✅ Classification Dataset
```
backend/models/weights/dataset_classifier/
├── train/
│   ├── A/                   # 50-100+ images per class
│   │   ├── gesture_a_001.jpg
│   │   ├── gesture_a_002.jpg
│   │   └── ...
│   ├── B/
│   ├── C/
│   └── ... (semua gesture BISINDO)
└── valid/
    ├── A/                   # 20-30+ images per class
    ├── B/
    ├── C/
    └── ...
```

---

## 📊 Minimum Dataset Requirements

Untuk hasil yang baik:

| Dataset Type | Train Images | Valid Images | Notes |
|-------------|--------------|--------------|-------|
| **YOLO (Hand Detection)** | 1000+ | 200+ | Berbagai pose tangan, background, lighting |
| **Classifier (Gesture)** | 50-100 per class | 20-30 per class | Variasi sudut, jarak, pencahayaan |

---

## 🚀 Quick Start (Recommended Path)

**Langkah paling cepat untuk mulai**:

1. **Sign up Roboflow** (5 menit)
   - https://roboflow.com/

2. **Cari dataset public** (10 menit)
   - Search "sign language" atau "hand gesture"
   - Fork ke workspace Anda

3. **Get API Key** (2 menit)
   - Profile → Roboflow API → Copy key

4. **Edit & Run Script** (5 menit)
   ```bash
   # Edit scripts/download_dataset.py
   # Update API_KEY, WORKSPACE, PROJECT_ID
   
   python scripts/download_dataset.py
   ```

5. **Verify** (2 menit)
   ```bash
   python scripts/verify_dataset.py
   ```

6. **Start Training** 🎉
   ```bash
   python scripts/train_yolo.py
   python scripts/train_classifier.py
   ```

---

## 💡 Tips & Best Practices

### Data Collection
- ✅ Gunakan berbagai background
- ✅ Variasi lighting (terang, gelap, natural, artificial)
- ✅ Berbagai sudut kamera
- ✅ Berbagai jarak (close-up, medium, far)
- ✅ Berbagai skin tones
- ✅ Left hand dan right hand

### Data Quality
- ✅ Resolution minimal: 640x640 (YOLO), 224x224 (classifier)
- ✅ Clear focus (tidak blur)
- ✅ Centered gesture
- ✅ Consistent labeling

### Data Augmentation
Training scripts sudah include augmentation:
- Random rotation
- Random flip
- Color jitter
- Random crop
- Brightness/contrast adjustment

---

## ❓ Troubleshooting

### Problem: "API Key not valid"
**Solution**: 
- Check API key di Roboflow settings
- Pastikan tidak ada extra spaces
- Copy-paste directly

### Problem: "Project not found"
**Solution**:
- Verify workspace name dan project ID
- Check capitalization
- Pastikan project visibility is "public" atau Anda punya access

### Problem: "Dataset download failed"
**Solution**:
- Check internet connection
- Try download manual dari Roboflow UI
- Export sebagai zip dan extract manual

### Problem: "Not enough images"
**Solution**:
- Minimum 1000 images untuk YOLO
- Minimum 50 per class untuk classifier
- Consider data augmentation
- Combine multiple datasets

---

## 📞 Need Help?

Jika masih bingung:
1. Check Roboflow documentation: https://docs.roboflow.com/
2. Check this project's GitHub issues
3. Contact: [Your contact info]

---

**Happy Training! 🚀**
