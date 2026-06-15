/**
 * TTSController Component
 * Komponen untuk mengontrol Text-to-Speech
 */

'use client';

import React, { useEffect, useState } from 'react';
import { getTTS } from '@/utils/tts';

interface TTSControllerProps {
  text: string | null;
  enabled: boolean;
  onToggle: (enabled: boolean) => void;
}

export const TTSControllerComponent: React.FC<TTSControllerProps> = ({
  text,
  enabled,
  onToggle,
}) => {
  const [tts] = useState(() => getTTS());
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoice, setSelectedVoice] = useState<string>('');

  useEffect(() => {
    // Load available voices
    const loadVoices = () => {
      const availableVoices = tts.getVoices();
      setVoices(availableVoices);
      
      // Set default voice
      if (availableVoices.length > 0 && !selectedVoice) {
        const indonesianVoice = availableVoices.find(v => 
          v.lang.startsWith('id') || v.lang.startsWith('in')
        );
        setSelectedVoice(indonesianVoice?.voiceURI || availableVoices[0].voiceURI);
      }
    };

    loadVoices();

    // Listen for voice changes
    window.speechSynthesis.addEventListener('voiceschanged', loadVoices);

    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', loadVoices);
    };
  }, [tts, selectedVoice]);

  useEffect(() => {
    // Enable/disable TTS based on prop
    if (enabled) {
      tts.enable();
    } else {
      tts.disable();
    }
  }, [enabled, tts]);

  useEffect(() => {
    // Speak when new text arrives and enabled
    if (text && enabled) {
      console.log('🔊 Speaking:', text);
      tts.speak(text);
    }
  }, [text, enabled, tts]);

  const handleVoiceChange = (voiceURI: string) => {
    setSelectedVoice(voiceURI);
    tts.setVoice(voiceURI);
  };

  const handleTest = () => {
    console.log('🔊 Testing TTS...');
    const testText = 'Halo, ini adalah tes suara BISINDO';
    tts.speak(testText);
  };

  return (
    <div className="glass-card rounded-2xl p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">🔊 Audio (Text-to-Speech)</h3>
          <p className="text-sm text-slate-500">Suara otomatis untuk setiap gesture baru.</p>
        </div>
        <button
          onClick={() => onToggle(!enabled)}
          className={`relative inline-flex h-7 w-12 items-center rounded-full transition-colors ${
            enabled ? 'bg-emerald-500' : 'bg-slate-300'
          }`}
        >
          <span
            className={`inline-block h-5 w-5 transform rounded-full bg-white transition-transform ${
              enabled ? 'translate-x-6' : 'translate-x-1'
            }`}
          />
        </button>
      </div>

      {/* Voice Selection */}
      {voices.length > 0 && (
        <div>
          <label className="block text-sm text-slate-600 mb-2">
            Pilih Suara
          </label>
          <select
            value={selectedVoice}
            onChange={(e) => handleVoiceChange(e.target.value)}
            className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white/80 focus:outline-none focus:ring-2 focus:ring-sky-300"
          >
            {voices.map((voice) => (
              <option key={voice.voiceURI} value={voice.voiceURI}>
                {voice.name} ({voice.lang})
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="flex gap-3">
        <button
          onClick={handleTest}
          disabled={!enabled}
          className={`flex-1 px-4 py-2 rounded-lg font-semibold transition-colors ${
            enabled
              ? 'bg-sky-500 text-white hover:bg-sky-600 shadow-sm shadow-sky-200'
              : 'bg-slate-200 text-slate-500 cursor-not-allowed'
          }`}
        >
          Test Suara
        </button>
        <span className={`px-3 py-2 text-xs rounded-full font-semibold ${enabled ? 'bg-emerald-100 text-emerald-700' : 'bg-slate-100 text-slate-500'}`}>
          {enabled ? 'Aktif' : 'Mati'}
        </span>
      </div>

      <div className="text-xs text-slate-500 space-y-1">
        <p>✅ Audio otomatis berbunyi saat gesture baru terdeteksi.</p>
        <p>🔊 Toggle di atas untuk mengaktifkan / menonaktifkan.</p>
      </div>
    </div>
  );
};
