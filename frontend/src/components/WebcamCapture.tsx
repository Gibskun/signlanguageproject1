/**
 * WebcamCapture Component
 * Komponen untuk menampilkan webcam feed dan mengirim frames ke backend
 */

'use client';

import React, { useEffect, useRef } from 'react';
import Webcam from 'react-webcam';
import { useWebcam } from '@/hooks/useWebcam';

interface WebcamCaptureProps {
  isActive: boolean;
  onFrame: (frameBase64: string) => void;
  frameRate?: number; // FPS untuk throttling
}

export const WebcamCapture: React.FC<WebcamCaptureProps> = ({
  isActive,
  onFrame,
  frameRate = 10, // Default 10 FPS
}) => {
  const { webcamRef } = useWebcam();
  const intervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    if (isActive) {
      // Start frame capture interval
      const intervalMs = 1000 / frameRate;
      
      intervalRef.current = setInterval(() => {
        if (webcamRef.current) {
          const frame = webcamRef.current.getScreenshot();
          if (frame) {
            onFrame(frame);
          }
        }
      }, intervalMs);
    } else {
      // Stop frame capture
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    }

    // Cleanup on unmount
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [isActive, frameRate, onFrame, webcamRef]);

  return (
    <div className="relative w-full max-w-2xl mx-auto">
      <div className="relative aspect-video bg-gray-900 rounded-lg overflow-hidden shadow-2xl">
        <Webcam
          ref={webcamRef}
          audio={false}
          screenshotFormat="image/jpeg"
          videoConstraints={{
            width: 1280,
            height: 720,
            facingMode: "user"
          }}
          className="w-full h-full object-cover"
        />
        
        {/* Status indicator */}
        <div className="absolute top-4 right-4">
          <div className={`flex items-center space-x-2 px-3 py-2 rounded-full ${
            isActive ? 'bg-green-500' : 'bg-gray-500'
          }`}>
            <div className={`w-2 h-2 rounded-full ${
              isActive ? 'bg-white animate-pulse' : 'bg-gray-300'
            }`} />
            <span className="text-white text-sm font-medium">
              {isActive ? 'Aktif' : 'Tidak Aktif'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
