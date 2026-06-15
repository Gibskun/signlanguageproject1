"""
Configuration Management untuk Backend
Centralized configuration menggunakan Pydantic Settings
"""

from pydantic_settings import BaseSettings
from typing import Optional
import os
import torch


class Settings(BaseSettings):
    """Application Settings"""
    
    # Application
    APP_NAME: str = "BISINDO Sign Language Translator"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # CORS
    CORS_ORIGINS: list = [
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
    ]
    
    # Model Paths (relative to project root)
    YOLO_MODEL_PATH: str = "../model/newdataset-v6-yolov8m-100/best (5).pt"  # YOLOv8m Model from newdataset-v6 (100 epochs)
    GESTURE_MODEL_PATH: str = "models/weights/gesture_cnn.pth"  # Not used - YOLO detects gestures directly
    
    # Model Parameters
    YOLO_CONFIDENCE_THRESHOLD: float = 0.50  # Tingkatkan untuk mengurangi false positives
    YOLO_IOU_THRESHOLD: float = 0.45  # Standard value untuk better accuracy
    YOLO_INPUT_SIZE: int = 640  # Full resolution untuk GPU yang cepat
    
    # Model Info from newdataset-v6-yolov8m-100 (61 classes, trained 100 epochs)
    NUM_CLASSES: int = 61
    CLASS_NAMES: list = [
        'A', 'Ambil', 'Ayah', 'B', 'Berdoa', 'Berpikir', 'Bertemu', 'Betul', 'C', 'Cegah',
        'D', 'E', 'F', 'G', 'H', 'Halo', 'I', 'Ibu', 'J', 'Janji',
        'K', 'Kamu', 'L', 'Lagi', 'M', 'Makan', 'Malam', 'Mau', 'Minta', 'N',
        'Nama', 'O', 'P', 'Pagi', 'Q', 'R', 'S', 'Sama-Sama', 'Saya', 'Sekarang',
        'Semangat', 'Siapa', 'Sibuk', 'T', 'Terimakasih', 'Tidur', 'Toilet', 'Tolong', 'U', 'V',
        'W', 'X', 'Y', 'Z', 'bau', 'bodoh', 'cantik', 'cinta', 'hubungan', 'keren',
        'kuat'
    ]
    
    GESTURE_CONFIDENCE_THRESHOLD: float = 0.5  # Not used - YOLO handles everything
    GESTURE_INPUT_SIZE: int = 224
    
    # Inference Optimization
    USE_GPU: bool = True  # Use the NVIDIA GPU when CUDA is available
    DEVICE: str = "cuda:0" if USE_GPU else "cpu"
    FP16_INFERENCE: bool = True  # Enable untuk GPU lebih cepat
    
    # Prediction Stabilization
    STABILIZATION_ENABLED: bool = True  # Aktifkan untuk prediksi lebih stabil dan akurat
    STABILIZATION_WINDOW: int = 3  # Window lebih kecil untuk response lebih cepat
    COOLDOWN_MS: int = 300  # Cooldown lebih pendek karena GPU lebih cepat
    
    # WebSocket
    WS_HEARTBEAT_INTERVAL: int = 30  # seconds
    WS_MAX_CONNECTIONS: int = 100
    
    # Frame Processing
    MAX_FRAME_QUEUE_SIZE: int = 10
    FRAME_SKIP_INTERVAL: int = 1  # Proses setiap frame dengan GPU yang cepat
    
    # Logging
    LOG_LEVEL: str = "DEBUG"  # Debug mode untuk troubleshooting detection issues
    LOG_FILE: Optional[str] = "logs/app.log"
    
    # Dataset Classes - Updated to 61 classes from newdataset-v6-yolov8m-100 (YOLO detects directly)
    GESTURE_CLASSES: list = [
        'A', 'Ambil', 'Ayah', 'B', 'Berdoa', 'Berpikir', 'Bertemu', 'Betul', 'C', 'Cegah',
        'D', 'E', 'F', 'G', 'H', 'Halo', 'I', 'Ibu', 'J', 'Janji',
        'K', 'Kamu', 'L', 'Lagi', 'M', 'Makan', 'Malam', 'Mau', 'Minta', 'N',
        'Nama', 'O', 'P', 'Pagi', 'Q', 'R', 'S', 'Sama-Sama', 'Saya', 'Sekarang',
        'Semangat', 'Siapa', 'Sibuk', 'T', 'Terimakasih', 'Tidur', 'Toilet', 'Tolong', 'U', 'V',
        'W', 'X', 'Y', 'Z', 'bau', 'bodoh', 'cantik', 'cinta', 'hubungan', 'keren',
        'kuat'
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


# Normalize runtime device to prevent CUDA assertion crashes on CPU-only torch builds.
if settings.DEVICE.startswith("cuda") and not torch.cuda.is_available():
    settings.DEVICE = "cpu"
    settings.FP16_INFERENCE = False
    print("⚠️  CUDA requested but unavailable in current PyTorch environment. Using CPU instead.")


# Helper function untuk validate paths
def validate_model_paths():
    """Validate bahwa model files exist"""
    import pathlib
    import os
    
    # Get absolute paths relative to backend directory
    backend_dir = pathlib.Path(__file__).parent
    yolo_path = (backend_dir / settings.YOLO_MODEL_PATH).resolve()
    gesture_path = (backend_dir / settings.GESTURE_MODEL_PATH).resolve()
    
    if not yolo_path.exists():
        print(f"⚠️  Warning: YOLO model not found at {yolo_path}")
        print(f"   Model should be at: {settings.YOLO_MODEL_PATH}")
    else:
        print(f"✅ YOLO model found: {yolo_path}")
    
    if not gesture_path.exists():
        print(f"ℹ️  Optional gesture model not found at {gesture_path}")
        print("   Gesture model is optional because YOLO detects gestures directly")
    
    # Only YOLO model is required
    return yolo_path.exists()
