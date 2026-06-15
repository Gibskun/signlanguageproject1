# Best Practices & Optimization Guide

## 🎯 Best Practices untuk Real-time Sign Language Translation

### 1. Model Selection & Training

#### YOLO Model Selection
```python
# Pilih berdasarkan use case:
- yolov8n (nano): Fastest, good untuk CPU, ~50-100ms inference
- yolov8s (small): Balanced, recommended untuk most cases
- yolov8m (medium): Better accuracy, perlu GPU yang decent
- yolov8l (large): Best accuracy, perlu powerful GPU

# Recommendation: yolov8n atau yolov8s untuk real-time
```

#### Gesture Classifier Architecture
```python
# MobileNetV2: ✅ Recommended (lightweight, fast)
# ResNet50: Good accuracy tapi slower
# EfficientNet: Best accuracy tapi complex
# Custom CNN: Untuk very simple gestures

# Balance antara speed dan accuracy
```

#### Training Tips
1. **Data Augmentation**: Essential untuk robustness
   - Rotation: ±15 degrees
   - Brightness/Contrast: ±20%
   - Flip: 50% horizontal
   - Scale: 0.8-1.2x

2. **Class Imbalance**: 
   - Use weighted loss jika class tidak balanced
   - Oversample minority classes
   - Data augmentation lebih aggressive untuk minority

3. **Transfer Learning**:
   - ALWAYS use pretrained weights
   - Fine-tune dengan small learning rate
   - Freeze early layers jika dataset kecil

4. **Validation Strategy**:
   - Separate validation set (15-20%)
   - Cross-validation untuk small datasets
   - Test dengan real-world conditions

---

### 2. Inference Optimization

#### Frame Processing Pipeline
```python
# Optimal pipeline:
1. Frame Capture (30 FPS dari webcam)
   ↓
2. Throttle to 8-10 FPS (skip frames)
   ↓
3. YOLO Detection (batched jika multiple users)
   ↓
4. ROI Crop + Cache (avoid reprocessing)
   ↓
5. Gesture Classification
   ↓
6. Stabilization + Filtering
   ↓
7. Output (text + audio)
```

#### GPU Optimization
```python
# Enable mixed precision (FP16)
if torch.cuda.is_available():
    model = model.half()  # FP16
    
# Batch processing jika applicable
batch_size = 4  # Process 4 frames together

# CUDA streams untuk async operations
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    output = model(input_tensor)
```

#### CPU Optimization
```python
# Use optimized libraries
import torch
torch.set_num_threads(4)  # Parallel processing

# ONNX Runtime untuk faster CPU inference
import onnxruntime
session = onnxruntime.InferenceSession("model.onnx")

# Quantization untuk model size reduction
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

#### Memory Management
```python
# Clear cache regularly
torch.cuda.empty_cache()

# Use context managers
with torch.no_grad():
    output = model(input)

# Delete unused tensors
del input_tensor, output_tensor
```

---

### 3. Prediction Stabilization

#### Temporal Smoothing
```python
# Voting mechanism (implemented in PredictionStabilizer)
- Window size: 5 predictions
- Threshold: 50% agreement
- Cooldown: 500ms antar gesture

# Exponential Moving Average (alternative)
alpha = 0.3
smoothed_confidence = alpha * current + (1-alpha) * previous
```

#### Confidence Thresholding
```python
# Cascaded thresholds:
YOLO_THRESHOLD = 0.5      # Hand detection
GESTURE_THRESHOLD = 0.7   # Gesture recognition
STABILITY_THRESHOLD = 0.8 # Extra confident untuk output

# Adaptive thresholding berdasarkan context
if previous_gesture == current_gesture:
    threshold = 0.6  # Lower untuk consistency
else:
    threshold = 0.8  # Higher untuk new gesture
```

#### False Positive Reduction
```python
# Multi-stage filtering:
1. YOLO filters out non-hand objects
2. Gesture classifier filters low-confidence
3. Stabilizer filters inconsistent predictions
4. Cooldown prevents rapid switching

# Reject ambiguous gestures
if second_best_confidence > 0.6:  # Too close to best
    reject_prediction()
```

---

### 4. WebSocket Optimization

#### Message Protocol
```python
# Efficient JSON structure:
{
    "type": "prediction",      # Message type
    "gesture": "A",            # Compact representation
    "confidence": 0.95,        # Float
    "is_new": true,            # Boolean flag
    "time": 1234567890         # Timestamp
}

# Avoid sending:
- Large base64 images back (unless necessary)
- Verbose text descriptions
- Redundant metadata
```

#### Connection Management
```python
# Heartbeat untuk keep-alive
async def heartbeat():
    while True:
        await websocket.send_json({"type": "ping"})
        await asyncio.sleep(30)

# Reconnection strategy
max_retries = 5
retry_delay = 3000  # ms
exponential_backoff = True

# Connection pooling untuk multiple users
connection_pool_size = 100
```

#### Bandwidth Optimization
```python
# Compress frames sebelum sending
- JPEG quality: 80-85 (good balance)
- Resize frame: 640x480 atau 800x600 (not full HD)
- Send only when needed (on-demand)

# Binary protocol alternative
- Use MessagePack instead of JSON
- Protocol Buffers untuk type safety
```

---

### 5. Audio/TTS Optimization

#### Speech Synthesis
```python
# Web Speech API settings:
utterance.rate = 1.0      # Normal speed
utterance.pitch = 1.0     # Normal pitch
utterance.volume = 1.0    # Full volume
utterance.lang = 'id-ID'  # Indonesian

# Queue management
speech_queue = []
max_queue_size = 3  # Prevent backup

# Cancel previous speech jika new gesture
speechSynthesis.cancel()
speechSynthesis.speak(new_utterance)
```

#### Audio Caching
```python
# Pre-generate audio untuk common gestures
audio_cache = {
    "A": preload_audio("A.mp3"),
    "B": preload_audio("B.mp3"),
    # ...
}

# Fallback to TTS jika not cached
```

---

### 6. Error Handling & Resilience

#### Graceful Degradation
```python
# Fallback strategies:
try:
    result = gpu_inference(image)
except RuntimeError:  # GPU OOM
    logger.warning("GPU failed, falling back to CPU")
    result = cpu_inference(image)

# Model unavailable
if not model_loaded:
    return {"status": "model_unavailable", "message": "..."}

# Network issues
if not websocket.connected:
    cache_predictions()  # Process later
```

#### Rate Limiting
```python
# Prevent abuse
@app.middleware("http")
async def rate_limit_middleware(request, call_next):
    client_ip = request.client.host
    
    if request_count[client_ip] > 100:  # per minute
        return JSONResponse(
            status_code=429,
            content={"error": "Too many requests"}
        )
    
    return await call_next(request)
```

#### Logging & Monitoring
```python
# Structured logging
logger.info("Inference", extra={
    "processing_time_ms": 150,
    "gesture": "A",
    "confidence": 0.95,
    "device": "cuda"
})

# Metrics tracking
inference_time_histogram.observe(processing_time)
prediction_counter.inc()
error_counter.inc() if error else None
```

---

### 7. Testing & Quality Assurance

#### Unit Tests
```python
# Test model inference
def test_yolo_detection():
    detector = YOLOHandDetector()
    frame = load_test_image("test_hand.jpg")
    _, bbox, conf = detector.detect(frame)
    
    assert bbox is not None
    assert conf > 0.5

# Test gesture classification
def test_gesture_classification():
    classifier = GestureClassifier()
    roi = load_test_image("gesture_A.jpg")
    gesture, conf, _ = classifier.predict(roi)
    
    assert gesture == "A"
    assert conf > 0.7
```

#### Integration Tests
```python
# Test full pipeline
@pytest.mark.asyncio
async def test_inference_pipeline():
    service = InferenceService()
    frame = load_test_frame()
    
    result = service.process_frame(frame)
    
    assert result["status"] in ["success", "no_hand_detected"]
    assert "processing_time" in result
```

#### Load Testing
```bash
# WebSocket load test dengan Artillery
artillery quick --count 50 --num 100 ws://localhost:8000/ws/inference

# Expected:
- < 500ms latency untuk 50 concurrent users
- < 1% error rate
- Stable memory usage
```

---

### 8. Deployment Best Practices

#### Docker Setup
```dockerfile
# Multi-stage build untuk smaller image
FROM python:3.9-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user -r requirements.txt

FROM python:3.9-slim
WORKDIR /app
COPY --from=builder /root/.local /root/.local
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Production Configuration
```python
# Use environment-specific configs
if os.getenv("ENV") == "production":
    DEBUG = False
    LOG_LEVEL = "WARNING"
    CORS_ORIGINS = ["https://yourdomain.com"]
    USE_GPU = True
else:
    DEBUG = True
    LOG_LEVEL = "INFO"
    CORS_ORIGINS = ["http://localhost:3000"]
```

#### Scaling Strategy
```yaml
# Kubernetes deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: bisindo-backend
spec:
  replicas: 3
  selector:
    matchLabels:
      app: bisindo-backend
  template:
    spec:
      containers:
      - name: backend
        image: bisindo-backend:latest
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
            nvidia.com/gpu: "1"
```

---

### 9. Security Considerations

#### Input Validation
```python
# Validate frame size
MAX_FRAME_SIZE = 5 * 1024 * 1024  # 5MB
if len(frame_data) > MAX_FRAME_SIZE:
    raise ValueError("Frame too large")

# Sanitize inputs
from bleach import clean
user_input = clean(user_input)
```

#### API Security
```python
# Rate limiting (already covered)
# CORS configuration (restrictive)
# API key authentication (jika public API)
# Input sanitization
# Output encoding
```

#### Model Security
```python
# Model integrity check
import hashlib

def verify_model(model_path, expected_hash):
    with open(model_path, 'rb') as f:
        model_hash = hashlib.sha256(f.read()).hexdigest()
    
    if model_hash != expected_hash:
        raise ValueError("Model integrity check failed")
```

---

### 10. Performance Benchmarks

#### Target Metrics
```
End-to-End Latency:
- Excellent: < 200ms
- Good: 200-400ms
- Acceptable: 400-600ms
- Poor: > 600ms

Accuracy:
- YOLO Hand Detection: > 95%
- Gesture Recognition: > 85%
- End-to-End: > 80%

Throughput:
- Single user: 8-10 FPS
- Multi-user (10): 5-8 FPS per user
- Multi-user (50): 3-5 FPS per user

Resource Usage:
- CPU: < 50% (with GPU)
- Memory: < 2GB per instance
- GPU Memory: < 2GB
- Network: < 100 KB/s per user
```

---

## 📊 Monitoring & Maintenance

### Key Metrics to Track
1. **Inference Time**: Average, P95, P99
2. **Accuracy**: Per-class, overall
3. **Error Rate**: False positives, false negatives
4. **Resource Usage**: CPU, Memory, GPU
5. **User Metrics**: Session duration, gestures per session

### Alerting Rules
```python
# Alert if:
- Average inference time > 500ms for 5 minutes
- Error rate > 5% for 10 minutes
- GPU memory > 90% for 5 minutes
- WebSocket disconnections > 10 per minute
```

---

**Remember**: 
- Profile before optimizing
- Measure everything
- Iterate based on real data
- Don't over-engineer early

**Good luck with your BISINDO Translator project! 🚀**
