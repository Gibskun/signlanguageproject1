"""
Image Processing Utilities
Helper functions untuk image processing dengan OpenCV
"""

import cv2
import numpy as np
import base64
from typing import Optional, Tuple
from loguru import logger


def decode_base64_image(base64_string: str) -> Optional[np.ndarray]:
    """
    Decode Base64 string ke OpenCV image
    
    Args:
        base64_string: Base64 encoded image string
    
    Returns:
        OpenCV image (BGR format) atau None jika error
    """
    try:
        # Remove header jika ada (data:image/jpeg;base64,)
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        # Decode base64
        img_bytes = base64.b64decode(base64_string)
        
        # Convert ke numpy array
        nparr = np.frombuffer(img_bytes, np.uint8)
        
        # Decode image
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return img
        
    except Exception as e:
        logger.error(f"Error decoding base64 image: {e}")
        return None


def encode_image_base64(image: np.ndarray, format: str = '.jpg') -> Optional[str]:
    """
    Encode OpenCV image ke Base64 string
    
    Args:
        image: OpenCV image
        format: Image format ('.jpg', '.png')
    
    Returns:
        Base64 string atau None jika error
    """
    try:
        # Encode image
        success, buffer = cv2.imencode(format, image)
        
        if not success:
            return None
        
        # Convert ke base64
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return img_base64
        
    except Exception as e:
        logger.error(f"Error encoding image to base64: {e}")
        return None


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    keep_aspect_ratio: bool = True
) -> np.ndarray:
    """
    Resize image dengan optional aspect ratio preservation
    
    Args:
        image: Input image
        target_size: (width, height)
        keep_aspect_ratio: Preserve aspect ratio atau tidak
    
    Returns:
        Resized image
    """
    if not keep_aspect_ratio:
        return cv2.resize(image, target_size)
    
    # Calculate aspect ratio
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    aspect = w / h
    target_aspect = target_w / target_h
    
    if aspect > target_aspect:
        # Width is limiting factor
        new_w = target_w
        new_h = int(target_w / aspect)
    else:
        # Height is limiting factor
        new_h = target_h
        new_w = int(target_h * aspect)
    
    # Resize
    resized = cv2.resize(image, (new_w, new_h))
    
    # Pad jika perlu
    if new_w != target_w or new_h != target_h:
        # Create canvas
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Calculate padding
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        
        # Place resized image di center
        canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        
        return canvas
    
    return resized


def preprocess_for_yolo(image: np.ndarray, target_size: int = 640) -> np.ndarray:
    """
    Preprocess image untuk YOLO input
    
    Args:
        image: Input image
        target_size: Target size (square)
    
    Returns:
        Preprocessed image
    """
    # Resize dengan aspect ratio
    resized = resize_image(image, (target_size, target_size), keep_aspect_ratio=True)
    
    return resized


def draw_bounding_box(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str = "",
    confidence: float = 0.0,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding box dengan label
    
    Args:
        image: Input image
        bbox: (x1, y1, x2, y2)
        label: Text label
        confidence: Confidence score
        color: Box color (BGR)
        thickness: Line thickness
    
    Returns:
        Annotated image
    """
    x1, y1, x2, y2 = bbox
    
    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label
    if label:
        text = f"{label}: {confidence:.2f}" if confidence > 0 else label
        
        # Get text size untuk background
        (text_w, text_h), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )
        
        # Draw background
        cv2.rectangle(
            image,
            (x1, y1 - text_h - 10),
            (x1 + text_w, y1),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    return image


def apply_brightness_contrast(
    image: np.ndarray,
    brightness: int = 0,
    contrast: int = 0
) -> np.ndarray:
    """
    Adjust brightness dan contrast
    
    Args:
        image: Input image
        brightness: Brightness adjustment (-100 to 100)
        contrast: Contrast adjustment (-100 to 100)
    
    Returns:
        Adjusted image
    """
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        
        image = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)
    
    if contrast != 0:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        
        image = cv2.addWeighted(image, alpha_c, image, 0, gamma_c)
    
    return image


def enhance_hand_region(roi: np.ndarray) -> np.ndarray:
    """
    Enhance hand ROI untuk better classification
    
    Args:
        roi: Hand region of interest
    
    Returns:
        Enhanced ROI
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    
    # Split channels
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE ke L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    # Merge channels
    enhanced_lab = cv2.merge([l, a, b])
    
    # Convert back to BGR
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    return enhanced


def validate_image(image: np.ndarray) -> bool:
    """
    Validate image format dan size
    
    Args:
        image: Input image
    
    Returns:
        True jika valid
    """
    if image is None:
        return False
    
    if not isinstance(image, np.ndarray):
        return False
    
    if len(image.shape) not in [2, 3]:
        return False
    
    if image.size == 0:
        return False
    
    return True
