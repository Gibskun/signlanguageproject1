"""
FastAPI Main Application
Entry point untuk backend server
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from loguru import logger
import sys

from config import settings, validate_model_paths
from api.websocket_route import router as websocket_router


# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level=settings.LOG_LEVEL
)

if settings.LOG_FILE:
    logger.add(
        settings.LOG_FILE,
        rotation="10 MB",
        retention="7 days",
        level=settings.LOG_LEVEL
    )


# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage startup and shutdown events
    Replaces deprecated @app.on_event("startup") and @app.on_event("shutdown")
    """
    # Startup
    logger.info("=" * 60)
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 60)
    
    # Validate model paths
    logger.info("📦 Validating model files...")
    models_exist = validate_model_paths()
    
    if not models_exist:
        logger.warning("⚠️  Some model files are missing!")
        logger.warning("   The system will initialize but may not work correctly.")
        logger.warning("   Please train or download models first.")
    else:
        logger.info("✅ All model files found")
    
    # Log configuration
    logger.info(f"🔧 Configuration:")
    logger.info(f"   Device: {settings.DEVICE}")
    logger.info(f"   YOLO Confidence: {settings.YOLO_CONFIDENCE_THRESHOLD}")
    logger.info(f"   Gesture Confidence: {settings.GESTURE_CONFIDENCE_THRESHOLD}")
    logger.info(f"   Stabilization: {settings.STABILIZATION_ENABLED}")
    logger.info(f"   Debug Mode: {settings.DEBUG}")
    
    logger.info("=" * 60)
    logger.info("✅ Server ready to accept connections!")
    logger.info("=" * 60)
    
    yield
    
    # Shutdown
    logger.info("👋 Shutting down gracefully...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Real-time BISINDO Sign Language Translator API",
    lifespan=lifespan
)


# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include routers
app.include_router(websocket_router, tags=["WebSocket"])

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "BISINDO Sign Language Translator API",
        "version": settings.APP_VERSION,
        "status": "running",
        "endpoints": {
            "websocket_inference": "/ws/inference",
            "websocket_test": "/ws/test",
            "health": "/health",
            "info": "/info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


@app.get("/info")
async def get_info():
    """Get system information"""
    import torch
    
    info = {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "gesture_classes": settings.GESTURE_CLASSES,
        "num_classes": len(settings.GESTURE_CLASSES),
        "config": {
            "yolo_confidence": settings.YOLO_CONFIDENCE_THRESHOLD,
            "gesture_confidence": settings.GESTURE_CONFIDENCE_THRESHOLD,
            "stabilization_enabled": settings.STABILIZATION_ENABLED,
            "stabilization_window": settings.STABILIZATION_WINDOW,
            "cooldown_ms": settings.COOLDOWN_MS
        }
    }
    
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_allocated"] = f"{torch.cuda.memory_allocated(0) / 1024**2:.2f} MB"
    
    return info


@app.get("/stats")
async def get_stats():
    """Get inference statistics"""
    from services.inference_service import get_inference_service
    from utils.websocket_manager import manager
    
    inference_service = get_inference_service()
    
    return {
        "inference": inference_service.get_stats(),
        "websocket": manager.get_stats()
    }


@app.post("/reset")
async def reset_service():
    """Reset inference service"""
    from services.inference_service import get_inference_service
    
    inference_service = get_inference_service()
    inference_service.reset()
    
    return {
        "message": "Service reset successfully"
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
