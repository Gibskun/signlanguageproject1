/**
 * GestureDisplay Component
 * Menampilkan hasil prediksi gesture dan kalimat terbangun.
 */

'use client';

import React, { useEffect, useState } from 'react';
import { PredictionResult } from '@/utils/websocket';

interface GestureDisplayProps {
  prediction: PredictionResult | null;
  history?: string[];
  isActive?: boolean;
}

const IDLE_SPACE_MS = 5000;

export const GestureDisplay: React.FC<GestureDisplayProps> = ({
  prediction,
  history = [],
  isActive = false,
}) => {
  const [displayText, setDisplayText] = useState<string>('');
  const [sentence, setSentence] = useState<string>('');
  const [autoSpaceEnabled, setAutoSpaceEnabled] = useState<boolean>(true);
  const [lastActivityTs, setLastActivityTs] = useState<number>(Date.now());
  const [idleSpaceInserted, setIdleSpaceInserted] = useState<boolean>(false);
  const [hasActivity, setHasActivity] = useState<boolean>(false);

  useEffect(() => {
    if (prediction && prediction.gesture && prediction.is_new) {
      setDisplayText(prediction.gesture);
      const separator = prediction.gesture.length > 1 ? ' ' : '';
      setSentence((prev) => prev + separator + prediction.gesture);
      setLastActivityTs(Date.now());
      setIdleSpaceInserted(false);
      setHasActivity(true);
    }
  }, [prediction]);

  useEffect(() => {
    if (!autoSpaceEnabled || !isActive || !hasActivity) return;

    const interval = setInterval(() => {
      const now = Date.now();
      const idleMs = now - lastActivityTs;
      if (idleMs >= IDLE_SPACE_MS && !idleSpaceInserted) {
        setSentence((prev) => {
          if (!prev || prev.endsWith(' ')) return prev;
          return prev + ' ';
        });
        setIdleSpaceInserted(true);
      }
    }, 250);

    return () => clearInterval(interval);
  }, [autoSpaceEnabled, isActive, hasActivity, lastActivityTs, idleSpaceInserted]);

  const addManualSpace = () => {
    setSentence((prev) => {
      if (!prev || prev.endsWith(' ')) return prev;
      return prev + ' ';
    });
    setIdleSpaceInserted(true);
  };

  const clearSentence = () => {
    setSentence('');
    setDisplayText('');
    setIdleSpaceInserted(false);
    setHasActivity(false);
  };

  const getStatusColor = () => {
    if (!isActive) return 'text-slate-400';
    if (!prediction) return 'text-yellow-500';
    if (prediction.confidence < 0.5) return 'text-orange-500';
    return 'text-green-500';
  };

  const getStatusText = () => {
    if (!isActive) return 'Kamera belum aktif';
    if (!prediction) return 'Mencari gesture';
    if (prediction.confidence < 0.5) return 'Keyakinan rendah';
    return 'Gesture terdeteksi';
  };

  const statusColor = getStatusColor();

  return (
    <div className="w-full max-w-2xl mx-auto space-y-4">
      <div className="glass-card rounded-2xl p-6">
        <h3 className="text-lg font-semibold text-slate-900 mb-4">Gesture Saat Ini</h3>
        <div className="flex items-center justify-center h-32">
          {displayText ? (
            <div className="text-center">
              <div
                className={`font-extrabold text-slate-900 mb-2 ${
                  displayText.length === 1 ? 'text-8xl' : 'text-5xl'
                }`}
              >
                {displayText}
              </div>
              {prediction && (
                <div className="text-sm text-slate-500">
                  Confidence: {(prediction.confidence * 100).toFixed(1)}%
                </div>
              )}
            </div>
          ) : (
            <div className="text-center text-slate-400">
              <div className="text-4xl mb-2">👋</div>
              <div className="text-sm">Tunjukkan gesture BISINDO</div>
            </div>
          )}
        </div>

        <div className="mt-4 flex items-center justify-between text-sm text-slate-600">
          <div className="flex items-center gap-2">
            <span>Status:</span>
            <span
              className={`px-2.5 py-1 rounded-full text-xs font-semibold border ${
                statusColor === 'text-green-500'
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-100'
                  : statusColor === 'text-yellow-500'
                  ? 'bg-amber-50 text-amber-700 border-amber-100'
                  : statusColor === 'text-orange-500'
                  ? 'bg-orange-50 text-orange-700 border-orange-100'
                  : 'bg-slate-100 text-slate-600 border-slate-200'
              }`}
            >
              {getStatusText()}
            </span>
          </div>
          {prediction && (
            <div className="text-slate-600">Processing: {prediction.processing_time.toFixed(1)}ms</div>
          )}
        </div>
      </div>

      <div className="glass-card rounded-2xl p-6">
        <div className="flex flex-col gap-3 mb-4 sm:flex-row sm:items-center sm:justify-between">
          <h3 className="text-lg font-semibold text-slate-900">Kalimat</h3>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={addManualSpace}
              className="px-3 py-2 text-sm bg-emerald-500 text-white rounded-lg hover:bg-emerald-600 transition-colors shadow-sm shadow-emerald-200"
            >
              ➕ Spasi
            </button>
            <button
              onClick={() => setAutoSpaceEnabled((v) => !v)}
              className={`px-3 py-2 text-sm rounded-lg transition-colors border ${
                autoSpaceEnabled
                  ? 'bg-sky-500 text-white border-sky-500 hover:bg-sky-600 shadow-sm shadow-sky-200'
                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
              }`}
            >
              {autoSpaceEnabled ? 'Auto Spasi: ON' : 'Auto Spasi: OFF'}
            </button>
            <button
              onClick={clearSentence}
              className="px-3 py-2 text-sm bg-rose-500 text-white rounded-lg hover:bg-rose-600 transition-colors shadow-sm shadow-rose-200"
            >
              Hapus
            </button>
          </div>
        </div>

        <div className="min-h-[80px] p-4 bg-white/70 rounded-xl border border-white/60">
          <p className="text-2xl font-semibold text-slate-900 break-words">
            {sentence || 'Mulai spelling untuk membuat kalimat...'}
          </p>
        </div>

        <div className="mt-2 text-sm text-slate-600 flex items-center gap-2">
          <span className="px-2.5 py-1 rounded-full bg-slate-100 text-slate-700">Idle 5s → Spasi</span>
          <span className={autoSpaceEnabled ? 'text-emerald-600' : 'text-slate-500'}>
            {autoSpaceEnabled ? 'Otomatis aktif' : 'Otomatis mati'}
          </span>
        </div>

        {sentence && <div className="mt-2 text-sm text-slate-500">{sentence.length} karakter</div>}
      </div>

      {history.length > 0 && (
        <div className="glass-card rounded-2xl p-6">
          <h3 className="text-lg font-semibold text-slate-900 mb-4">Riwayat Gesture</h3>
          <div className="flex flex-wrap gap-2">
            {history.slice(-10).map((gesture, index) => (
              <div
                key={`${gesture}-${index}`}
                className="px-3 py-2 rounded-lg bg-sky-50 text-sky-700 border border-sky-100 font-semibold"
              >
                {gesture}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
