"""
WebSocket Manager
Mengelola WebSocket connections dan communication
"""

from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, Set
from loguru import logger
import asyncio
import json


class ConnectionManager:
    """
    Manage WebSocket connections
    
    Features:
    - Multiple concurrent connections
    - Broadcast messages
    - Connection tracking
    - Auto cleanup
    """
    
    def __init__(self):
        # Active connections
        self.active_connections: Dict[str, WebSocket] = {}
        
        # Connection metadata
        self.connection_metadata: Dict[str, Dict] = {}
        
        logger.info("🔌 WebSocket Manager initialized")
    
    async def connect(self, websocket: WebSocket, client_id: str):
        """Accept new WebSocket connection"""
        await websocket.accept()
        self.active_connections[client_id] = websocket
        self.connection_metadata[client_id] = {
            "connected_at": asyncio.get_event_loop().time(),
            "frames_received": 0,
            "messages_sent": 0
        }
        
        logger.info(f"✅ Client {client_id} connected. Total: {len(self.active_connections)}")
    
    def disconnect(self, client_id: str):
        """Remove connection"""
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            del self.connection_metadata[client_id]
            logger.info(f"❌ Client {client_id} disconnected. Total: {len(self.active_connections)}")
    
    async def send_message(self, client_id: str, message: dict):
        """Send message ke specific client"""
        if client_id in self.active_connections:
            try:
                websocket = self.active_connections[client_id]
                await websocket.send_json(message)
                self.connection_metadata[client_id]["messages_sent"] += 1
            except Exception as e:
                logger.error(f"Error sending to {client_id}: {e}")
                self.disconnect(client_id)
    
    async def broadcast(self, message: dict):
        """Broadcast message ke semua clients"""
        disconnected = []
        
        for client_id, websocket in self.active_connections.items():
            try:
                await websocket.send_json(message)
                self.connection_metadata[client_id]["messages_sent"] += 1
            except Exception as e:
                logger.error(f"Error broadcasting to {client_id}: {e}")
                disconnected.append(client_id)
        
        # Cleanup disconnected
        for client_id in disconnected:
            self.disconnect(client_id)
    
    def get_stats(self) -> Dict:
        """Get connection statistics"""
        return {
            "total_connections": len(self.active_connections),
            "connections": self.connection_metadata
        }
    
    async def heartbeat(self, client_id: str, interval: int = 30):
        """Send periodic heartbeat ke keep connection alive"""
        while client_id in self.active_connections:
            try:
                await self.send_message(client_id, {"type": "heartbeat"})
                await asyncio.sleep(interval)
            except Exception as e:
                logger.error(f"Heartbeat failed for {client_id}: {e}")
                break


# Singleton instance
manager = ConnectionManager()
