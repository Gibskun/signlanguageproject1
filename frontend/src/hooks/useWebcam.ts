/**
 * Custom Hook: useWebcam
 * React hook untuk mengelola webcam access dan frame capture
 */

import { useState, useRef, useCallback } from 'react';
import Webcam from 'react-webcam';

interface UseWebcamReturn {
  webcamRef: React.RefObject<Webcam>;
  isActive: boolean;
  error: string | null;
  startWebcam: () => void;
  stopWebcam: () => void;
  captureFrame: () => string | null;
}

export const useWebcam = (): UseWebcamReturn => {
  const webcamRef = useRef<Webcam>(null);
  const [isActive, setIsActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const startWebcam = useCallback(() => {
    setIsActive(true);
    setError(null);
  }, []);

  const stopWebcam = useCallback(() => {
    setIsActive(false);
  }, []);

  const captureFrame = useCallback((): string | null => {
    if (webcamRef.current) {
      const imageSrc = webcamRef.current.getScreenshot();
      return imageSrc;
    }
    return null;
  }, []);

  return {
    webcamRef,
    isActive,
    error,
    startWebcam,
    stopWebcam,
    captureFrame,
  };
};
