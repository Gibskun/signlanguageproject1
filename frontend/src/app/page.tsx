/**
 * Main Page Component
 * Real-time BISINDO Sign Language Translator
 */

'use client';

import React, { useState, useCallback, useEffect } from 'react';
import { WebcamCapture } from '@/components/WebcamCapture';
import { GestureDisplay } from '@/components/GestureDisplay';
import { TTSControllerComponent } from '@/components/TTSController';
import { useWebSocket } from '@/hooks/useWebSocket';

const WS_URL = 'ws://localhost:8000/ws/inference';

export default function Home() {
  const [isActive, setIsActive] = useState<boolean>(false);
  const [ttsEnabled, setTtsEnabled] = useState<boolean>(true);
  const [history, setHistory] = useState<string[]>([]);
  const [lastGesture, setLastGesture] = useState<string | null>(null);
  const [ttsText, setTtsText] = useState<string | null>(null);

  const { isConnected, lastPrediction, sendFrame, reset, connect, disconnect } = useWebSocket({
    url: WS_URL,
    autoConnect: false,
  });

  useEffect(() => {
    if (lastPrediction && lastPrediction.gesture && lastPrediction.is_new) {
      const gesture = lastPrediction.gesture;
      setLastGesture(gesture);
      setHistory((prev) => [...prev, gesture]);

      if (ttsEnabled) {
        setTtsText(gesture);
      }
    }
  }, [lastPrediction, ttsEnabled]);

  const handleStart = () => {
    if (!isConnected) {
      connect();
    }
    setIsActive(true);
  };

  const handleStop = () => {
    setIsActive(false);
    disconnect();
  };

  const handleReset = () => {
    reset();
    setHistory([]);
    setLastGesture(null);
  };

  const handleFrame = useCallback(
    (frameBase64: string) => {
      if (isConnected) {
        sendFrame(frameBase64);
      }
    },
    [isConnected, sendFrame]
  );

  return (
    <div className="min-h-screen pb-12">
      <header className="relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-br from-sky-100/60 via-white to-emerald-50" />
        <div className="container mx-auto px-4 pt-10 pb-6 relative">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
            <div className="space-y-3">
              <div className="accent-pill w-fit">BISINDO • Real-time AI</div>
              <h1 className="text-4xl lg:text-5xl font-extrabold text-slate-900 leading-tight">Translator Isyarat BISINDO</h1>
              <p className="text-lg text-slate-600 max-w-2xl">
                Deteksi gesture dengan model YOLO, stabilisasi prediksi, dan TTS dalam satu layar. Optimized GPU mode aktif.
              </p>
              <div className="flex flex-wrap gap-2">
                <span className="pill-muted">GPU: {lastPrediction ? 'CUDA' : 'Siap'}</span>
                <span className="pill-muted">Auto Spasi</span>
                <span className="pill-muted">TTS</span>
              </div>
            </div>

            <div className="glass-card rounded-2xl px-5 py-4 w-full max-w-sm">
              <div className="flex items-center justify-between mb-4">
                <div className="text-sm text-slate-600">Koneksi</div>
                <div
                  className={`px-3 py-1 rounded-full text-xs font-semibold ${
                    isConnected ? 'bg-emerald-100 text-emerald-700' : 'bg-rose-100 text-rose-700'
                  }`}
                >
                  {isConnected ? 'Connected' : 'Disconnected'}
                </div>
              </div>
              <div className="grid grid-cols-3 gap-3 text-center text-sm text-slate-700">
                <div className="p-3 rounded-xl bg-white/80 border border-white/60 shadow-sm">
                  <div className="text-xs text-slate-500">Gesture</div>
                  <div className="text-2xl font-bold text-slate-900">{history.length}</div>
                </div>
                <div className="p-3 rounded-xl bg-white/80 border border-white/60 shadow-sm">
                  <div className="text-xs text-slate-500">Confidence</div>
                  <div className="text-2xl font-bold text-slate-900">
                    {lastPrediction ? `${(lastPrediction.confidence * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div className="p-3 rounded-xl bg-white/80 border border-white/60 shadow-sm">
                  <div className="text-xs text-slate-500">Latency</div>
                  <div className="text-2xl font-bold text-slate-900">
                    {lastPrediction ? `${lastPrediction.processing_time.toFixed(0)}ms` : '—'}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 pt-4">
        <div className="max-w-3xl mx-auto mb-10">
          <div className="glass-card rounded-2xl p-6 lg:p-7">
            <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h2 className="text-xl font-bold text-slate-900">Kontrol</h2>
                <p className="text-sm text-slate-500">Mulai/berhenti streaming kamera, reset riwayat, dan cek status.</p>
              </div>
              <div className="flex flex-wrap gap-3">
                {!isActive ? (
                  <button
                    onClick={handleStart}
                    className="px-5 py-3 rounded-xl bg-emerald-500 text-white font-semibold shadow-md shadow-emerald-200 hover:bg-emerald-600 transition"
                  >
                    ▶️ Mulai
                  </button>
                ) : (
                  <button
                    onClick={handleStop}
                    className="px-5 py-3 rounded-xl bg-rose-500 text-white font-semibold shadow-md shadow-rose-200 hover:bg-rose-600 transition"
                  >
                    ⏸️ Berhenti
                  </button>
                )}
                <button
                  onClick={handleReset}
                  className="px-5 py-3 rounded-xl bg-sky-500 text-white font-semibold shadow-md shadow-sky-200 hover:bg-sky-600 transition"
                >
                  🔄 Reset
                </button>
              </div>
            </div>

            <div className="mt-5 grid gap-3 md:grid-cols-2">
              <div className="p-4 rounded-xl bg-white/80 border border-white/60">
                <p className="text-sm text-slate-600 font-semibold mb-2">Cara Penggunaan</p>
                <ol className="text-sm text-slate-600 space-y-1 list-decimal list-inside">
                  <li>Klik "Mulai" untuk mengaktifkan webcam</li>
                  <li>Tunjukkan gesture BISINDO di depan kamera</li>
                  <li>Deteksi dan TTS berjalan otomatis</li>
                  <li>Gunakan tombol Spasi / Auto Spasi di panel Kalimat</li>
                </ol>
              </div>
              <div className="p-4 rounded-xl bg-white/80 border border-white/60">
                <p className="text-sm text-slate-600 font-semibold mb-2">Status Sistem</p>
                <div className="space-y-2 text-sm text-slate-700">
                  <div className="flex items-center justify-between">
                    <span>WebSocket</span>
                    <span
                      className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                        isConnected ? 'bg-emerald-100 text-emerald-700' : 'bg-rose-100 text-rose-700'
                      }`}
                    >
                      {isConnected ? 'Terhubung' : 'Putus'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>TTS</span>
                    <span
                      className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                        ttsEnabled ? 'bg-blue-100 text-blue-700' : 'bg-slate-200 text-slate-700'
                      }`}
                    >
                      {ttsEnabled ? 'Aktif' : 'Mati'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>Auto Spasi</span>
                    <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700">
                      5s idle → spasi
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          <div className="lg:col-span-2 space-y-6">
            <WebcamCapture isActive={isActive} onFrame={handleFrame} frameRate={10} />
            <GestureDisplay prediction={lastPrediction} history={history} isActive={isActive} />
          </div>

          <div className="space-y-6">
            <TTSControllerComponent text={ttsText} enabled={ttsEnabled} onToggle={setTtsEnabled} />

            <div className="glass-card rounded-2xl p-6">
              <h3 className="text-lg font-semibold text-slate-900 mb-4">📊 Statistik</h3>

              <div className="space-y-3 text-sm text-slate-700">
                <div className="flex justify-between">
                  <span>Total Gesture</span>
                  <span className="font-semibold">{history.length}</span>
                </div>

                {lastPrediction && (
                  <>
                    <div className="flex justify-between">
                      <span>Confidence</span>
                      <span className="font-semibold">{(lastPrediction.confidence * 100).toFixed(1)}%</span>
                    </div>

                    <div className="flex justify-between">
                      <span>Processing Time</span>
                      <span className="font-semibold">{lastPrediction.processing_time.toFixed(1)}ms</span>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
