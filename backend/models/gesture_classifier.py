"""
Gesture Classifier
CNN-based classifier untuk BISINDO gesture recognition
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
from PIL import Image
from typing import Tuple, Dict, Optional
from loguru import logger

from config import settings


class GestureCNN(nn.Module):
    """
    CNN Model untuk Gesture Classification
    Menggunakan MobileNetV2 backbone (efficient untuk real-time)
    """
    
    def __init__(self, num_classes: int = 26, pretrained: bool = True):
        super(GestureCNN, self).__init__()
        
        # Load MobileNetV2 backbone (lightweight & fast)
        self.backbone = models.mobilenet_v2(pretrained=pretrained)
        
        # Modify classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


class GestureClassifier:
    """
    Gesture Classifier untuk real-time inference
    
    Features:
    - CNN-based classification
    - GPU/CPU support
    - Preprocessing & normalization
    - Confidence thresholding
    """
    
    def __init__(
        self,
        model_path: str = None,
        num_classes: int = 26,
        confidence_threshold: float = None,
        device: str = None
    ):
        """
        Initialize Gesture Classifier
        
        Args:
            model_path: Path ke model weights
            num_classes: Number of gesture classes (26 untuk A-Z)
            confidence_threshold: Minimum confidence untuk accept prediction
            device: 'cuda' atau 'cpu'
        """
        self.model_path = model_path or settings.GESTURE_MODEL_PATH
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold or settings.GESTURE_CONFIDENCE_THRESHOLD
        self.device = device or settings.DEVICE
        self.class_names = settings.GESTURE_CLASSES
        
        logger.info(f"🔧 Initializing Gesture Classifier...")
        logger.info(f"   Model: {self.model_path}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Classes: {self.num_classes}")
        logger.info(f"   Confidence Threshold: {self.confidence_threshold}")
        
        # Initialize model
        self.model = None
        self.load_model()
        
        # Setup preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((settings.GESTURE_INPUT_SIZE, settings.GESTURE_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info("   ✅ Gesture classifier ready")
    
    def load_model(self):
        """Load model dari weights file"""
        try:
            # Initialize model architecture
            self.model = GestureCNN(num_classes=self.num_classes, pretrained=False)
            
            # Load weights
            checkpoint = torch.load(
                self.model_path,
                map_location=self.device
            )
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
            
            # Move to device
            self.model.to(self.device)
            self.model.eval()
            
            # Enable FP16 jika tersedia
            if settings.FP16_INFERENCE and self.device.startswith("cuda"):
                self.model.half()
                logger.info("   ✅ FP16 inference enabled")
            
            logger.info("   ✅ Model weights loaded successfully")
            
        except FileNotFoundError:
            logger.warning(f"   ⚠️  Model file not found: {self.model_path}")
            logger.warning("   📝 Using untrained model for demo purposes")
            # Initialize untrained model untuk demo
            self.model = GestureCNN(num_classes=self.num_classes, pretrained=True)
            self.model.to(self.device)
            self.model.eval()
            
        except Exception as e:
            logger.error(f"   ❌ Failed to load model: {e}")
            raise
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image untuk model input
        
        Args:
            image: OpenCV image (BGR format)
        
        Returns:
            Preprocessed tensor
        """
        try:
            # Convert BGR to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)
            
            # Apply transforms
            tensor = self.transform(pil_image)
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0)
            
            return tensor.to(self.device)
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def predict(
        self,
        image: np.ndarray
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Predict gesture dari image
        
        Args:
            image: Cropped hand ROI (OpenCV format)
        
        Returns:
            Tuple of:
            - predicted_class: Gesture label (e.g., "A") atau None
            - confidence: Confidence score
            - all_probs: Dictionary of all class probabilities
        """
        try:
            # Preprocess
            input_tensor = self.preprocess(image)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(input_tensor)
                
                # Get probabilities
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probs, 1)
                
                confidence = confidence.item()
                predicted_idx = predicted_idx.item()
            
            # Get all probabilities
            all_probs = {
                self.class_names[i]: probs[0][i].item()
                for i in range(self.num_classes)
            }
            
            # Check confidence threshold
            if confidence < self.confidence_threshold:
                return None, confidence, all_probs
            
            predicted_class = self.class_names[predicted_idx]
            
            return predicted_class, confidence, all_probs
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None, 0.0, {}
    
    def predict_batch(
        self,
        images: list
    ) -> list:
        """
        Predict multiple images (untuk future batch processing)
        
        Args:
            images: List of OpenCV images
        
        Returns:
            List of (predicted_class, confidence) tuples
        """
        try:
            # Preprocess all images
            tensors = [self.preprocess(img) for img in images]
            batch_tensor = torch.cat(tensors, dim=0)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confidences, predicted_indices = torch.max(probs, 1)
            
            # Convert to list
            results = []
            for conf, idx in zip(confidences, predicted_indices):
                conf = conf.item()
                if conf >= self.confidence_threshold:
                    predicted_class = self.class_names[idx.item()]
                    results.append((predicted_class, conf))
                else:
                    results.append((None, conf))
            
            return results
            
        except Exception as e:
            logger.error(f"Error during batch prediction: {e}")
            return [(None, 0.0)] * len(images)


# Alternative: CNN-LSTM untuk temporal modeling
class GestureCNNLSTM(nn.Module):
    """
    CNN-LSTM Model untuk gesture recognition dengan temporal context
    Useful untuk gesture yang memerlukan sequence information
    """
    
    def __init__(
        self,
        num_classes: int = 26,
        hidden_size: int = 256,
        num_layers: int = 2,
        pretrained: bool = True
    ):
        super(GestureCNNLSTM, self).__init__()
        
        # CNN feature extractor
        backbone = models.mobilenet_v2(pretrained=pretrained)
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Get feature dimension
        feature_dim = 1280  # MobileNetV2 output channels
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        # Classifier
        self.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, sequence_length, channels, height, width)
        """
        batch_size, seq_length, c, h, w = x.size()
        
        # Process each frame through CNN
        features = []
        for t in range(seq_length):
            frame = x[:, t, :, :, :]
            feat = self.features(frame)
            feat = self.avgpool(feat)
            feat = feat.view(batch_size, -1)
            features.append(feat)
        
        # Stack features
        features = torch.stack(features, dim=1)  # (batch, seq_length, feature_dim)
        
        # LSTM
        lstm_out, _ = self.lstm(features)
        
        # Use last timestep
        last_output = lstm_out[:, -1, :]
        
        # Classify
        output = self.fc(last_output)
        
        return output


# Import cv2 untuk preprocessing
import cv2


# Singleton instance
_classifier_instance = None

def get_classifier() -> GestureClassifier:
    """Get singleton classifier instance"""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = GestureClassifier()
    return _classifier_instance
