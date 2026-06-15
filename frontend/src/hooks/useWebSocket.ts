/**
 * Custom Hook: useWebSocket
 * React hook untuk mengelola WebSocket connection
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import { WebSocketClient, PredictionResult } from '@/utils/websocket';

interface UseWebSocketOptions {
  url: string;
  autoConnect?: boolean;
}

interface UseWebSocketReturn {
  isConnected: boolean;
  lastPrediction: PredictionResult | null;
  sendFrame: (frameBase64: string) => void;
  reset: () => void;
  connect: () => void;
  disconnect: () => void;
}

export const useWebSocket = (options: UseWebSocketOptions): UseWebSocketReturn => {
  const [isConnected, setIsConnected] = useState(false);
  const [lastPrediction, setLastPrediction] = useState<PredictionResult | null>(null);
  const wsClientRef = useRef<WebSocketClient | null>(null);

  const connect = useCallback(() => {
    if (wsClientRef.current) {
      return; // Already connected or connecting
    }

    wsClientRef.current = new WebSocketClient({
      url: options.url,
      onOpen: () => {
        setIsConnected(true);
      },
      onClose: () => {
        setIsConnected(false);
        wsClientRef.current = null;
      },
      onError: (error) => {
        console.error('WebSocket error:', error);
        setIsConnected(false);
      },
      onMessage: (data) => {
        if (data.type === 'prediction') {
          setLastPrediction(data);
        }
      },
    });

    wsClientRef.current.connect();
  }, [options.url]);

  const disconnect = useCallback(() => {
    if (wsClientRef.current) {
      wsClientRef.current.disconnect();
      wsClientRef.current = null;
      setIsConnected(false);
    }
  }, []);

  const sendFrame = useCallback((frameBase64: string) => {
    wsClientRef.current?.sendFrame(frameBase64);
  }, []);

  const reset = useCallback(() => {
    wsClientRef.current?.reset();
    setLastPrediction(null);
  }, []);

  // Auto connect on mount if enabled
  useEffect(() => {
    if (options.autoConnect) {
      connect();
    }

    // Cleanup on unmount
    return () => {
      disconnect();
    };
  }, [options.autoConnect, connect, disconnect]);

  return {
    isConnected,
    lastPrediction,
    sendFrame,
    reset,
    connect,
    disconnect,
  };
};
