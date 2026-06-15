/**
 * WebSocket Client Utility
 * Mengelola WebSocket connection dengan backend
 */

export interface PredictionResult {
  type: string;
  gesture: string | null;
  confidence: number;
  is_new: boolean;
  status: string;
  processing_time: number;
  bbox?: number[];
}

export interface WebSocketConfig {
  url: string;
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (error: Event) => void;
  onMessage?: (data: any) => void;
  reconnectAttempts?: number;
  reconnectDelay?: number;
}

export class WebSocketClient {
  private ws: WebSocket | null = null;
  private config: WebSocketConfig;
  private reconnectCount = 0;
  private isManualClose = false;

  constructor(config: WebSocketConfig) {
    this.config = {
      reconnectAttempts: 5,
      reconnectDelay: 3000,
      ...config,
    };
  }

  connect(): void {
    try {
      this.ws = new WebSocket(this.config.url);

      this.ws.onopen = () => {
        console.log('✅ WebSocket connected');
        this.reconnectCount = 0;
        this.config.onOpen?.();
      };

      this.ws.onclose = () => {
        console.log('❌ WebSocket closed');
        this.config.onClose?.();

        // Attempt reconnection jika bukan manual close
        if (!this.isManualClose && this.reconnectCount < (this.config.reconnectAttempts || 5)) {
          this.reconnectCount++;
          console.log(`🔄 Reconnecting... (${this.reconnectCount}/${this.config.reconnectAttempts})`);
          
          setTimeout(() => {
            this.connect();
          }, this.config.reconnectDelay);
        }
      };

      this.ws.onerror = (error) => {
        console.error('❌ WebSocket error:', error);
        this.config.onError?.(error);
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.config.onMessage?.(data);
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };
    } catch (error) {
      console.error('Error creating WebSocket:', error);
    }
  }

  disconnect(): void {
    this.isManualClose = true;
    this.ws?.close();
    this.ws = null;
  }

  sendFrame(frameBase64: string): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({
        type: 'frame',
        data: frameBase64,
      }));
    }
  }

  sendMessage(message: any): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(message));
    }
  }

  reset(): void {
    this.sendMessage({ type: 'reset' });
  }

  getStats(): void {
    this.sendMessage({ type: 'stats' });
  }

  isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}
