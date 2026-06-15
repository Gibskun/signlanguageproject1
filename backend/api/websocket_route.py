"""
WebSocket API Route
Main WebSocket endpoint untuk real-time communication
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger
import asyncio
import uuid
import cv2
import numpy as np

from utils.websocket_manager import manager
from utils.image_processing import decode_base64_image, encode_image_base64
from services.inference_service_v2 import get_inference_service


router = APIRouter()


@router.websocket("/ws/inference")
async def websocket_inference_endpoint(websocket: WebSocket):
    """
    Main WebSocket endpoint untuk real-time inference
    
    Protocol:
    Client → Server: {type: "frame", data: base64_image}
    Server → Client: {type: "prediction", gesture: "A", confidence: 0.95, ...}
    """
    
    # Generate unique client ID
    client_id = str(uuid.uuid4())
    
    # Initialize inference service
    inference_service = get_inference_service()
    
    await manager.connect(websocket, client_id)
    
    try:
        # Send welcome message
        await manager.send_message(client_id, {
            "type": "connected",
            "client_id": client_id,
            "message": "Connected to BISINDO Translator"
        })
        
        # Start heartbeat task
        heartbeat_task = asyncio.create_task(
            manager.heartbeat(client_id, interval=30)
        )
        
        # Main loop
        while True:
            # Receive message
            data = await websocket.receive_json()
            
            message_type = data.get("type")
            
            if message_type == "frame":
                # Process frame
                await handle_frame_message(
                    client_id,
                    data,
                    inference_service
                )
            
            elif message_type == "reset":
                # Reset inference service
                inference_service.reset()
                await manager.send_message(client_id, {
                    "type": "reset_confirmation",
                    "message": "Service reset successfully"
                })
            
            elif message_type == "stats":
                # Send statistics
                stats = inference_service.get_stats()
                await manager.send_message(client_id, {
                    "type": "stats",
                    "data": stats
                })
            
            elif message_type == "ping":
                # Respond to ping
                await manager.send_message(client_id, {
                    "type": "pong"
                })
            
            else:
                logger.warning(f"Unknown message type: {message_type}")
    
    except WebSocketDisconnect:
        logger.info(f"Client {client_id} disconnected normally")
        manager.disconnect(client_id)
        heartbeat_task.cancel()
    
    except Exception as e:
        logger.error(f"Error in WebSocket connection {client_id}: {e}")
        manager.disconnect(client_id)
        heartbeat_task.cancel()


async def handle_frame_message(
    client_id: str,
    data: dict,
    inference_service
):
    """
    Handle incoming frame message
    
    Args:
        client_id: Client identifier
        data: Message data dengan base64 frame
        inference_service: Inference service instance
    """
    try:
        # Extract frame data
        frame_data = data.get("data")
        
        if not frame_data:
            await manager.send_message(client_id, {
                "type": "error",
                "message": "No frame data provided"
            })
            return
        
        # Decode base64 image
        frame = decode_base64_image(frame_data)
        
        if frame is None:
            await manager.send_message(client_id, {
                "type": "error",
                "message": "Failed to decode frame"
            })
            return
        
        # Update metadata
        manager.connection_metadata[client_id]["frames_received"] += 1
        
        # Process frame
        result = inference_service.process_frame(
            frame,
            return_visualization=False  # Set True jika ingin return annotated frame
        )
        
        # Prepare response
        response = {
            "type": "prediction",
            "gesture": result.get("gesture"),
            "confidence": result.get("confidence"),
            "is_new": result.get("is_new"),
            "status": result.get("status"),
            "processing_time": result.get("processing_time"),
            "bbox": result.get("bbox"),
            "all_detections": result.get("all_detections", [])  # Include all detected gestures
        }
        
        # Optional: Include visualization
        if "visualization" in result:
            vis_base64 = encode_image_base64(result["visualization"])
            response["visualization"] = vis_base64
        
        # Send response
        await manager.send_message(client_id, response)
    
    except Exception as e:
        logger.error(f"Error handling frame from {client_id}: {e}")
        await manager.send_message(client_id, {
            "type": "error",
            "message": f"Processing error: {str(e)}"
        })


@router.websocket("/ws/test")
async def websocket_test_endpoint(websocket: WebSocket):
    """
    Simple test WebSocket endpoint untuk debugging
    """
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"Echo: {data}")
    
    except WebSocketDisconnect:
        logger.info("Test client disconnected")
