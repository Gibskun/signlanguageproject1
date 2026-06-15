/**
 * Text-to-Speech Utility
 * Menggunakan Web Speech API untuk convert text ke audio
 */

export class TTSController {
  private synth: SpeechSynthesis | null = null;
  private voice: SpeechSynthesisVoice | null = null;
  private enabled: boolean = true;

  constructor() {
    // Check if running in browser environment
    if (typeof window !== 'undefined') {
      this.synth = window.speechSynthesis;
      this.loadVoices();
    }
  }

  private loadVoices(): void {
    if (!this.synth) return;
    
    // Load available voices
    const voices = this.synth.getVoices();
    
    // Cari Indonesian voice jika tersedia
    const indonesianVoice = voices.find(voice => 
      voice.lang.startsWith('id') || voice.lang.startsWith('in')
    );
    
    if (indonesianVoice) {
      this.voice = indonesianVoice;
      console.log('✅ Indonesian voice found:', indonesianVoice.name);
    } else {
      // Fallback ke English atau default voice
      this.voice = voices[0] || null;
      console.log('⚠️ No Indonesian voice found, using:', this.voice?.name);
    }

    // Voice loading bisa async, jadi listen untuk changes
    if (voices.length === 0) {
      this.synth.addEventListener('voiceschanged', () => {
        this.loadVoices();
      });
    }
  }

  speak(text: string, options?: {
    rate?: number;
    pitch?: number;
    volume?: number;
  }): void {
    if (!this.enabled || !this.synth) {
      return;
    }

    // Cancel previous speech
    this.synth.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    
    // Set voice
    if (this.voice) {
      utterance.voice = this.voice;
    }

    // Set options
    utterance.rate = options?.rate || 1.0;
    utterance.pitch = options?.pitch || 1.0;
    utterance.volume = options?.volume || 1.0;

    // Event listeners
    utterance.onstart = () => {
      console.log('🔊 Speaking:', text);
    };

    utterance.onend = () => {
      console.log('✅ Speech finished');
    };

    utterance.onerror = (error) => {
      console.error('❌ Speech error:', error);
    };

    // Speak
    this.synth.speak(utterance);
  }

  stop(): void {
    if (this.synth) {
      this.synth.cancel();
    }
  }

  enable(): void {
    this.enabled = true;
  }

  disable(): void {
    this.enabled = false;
    if (this.synth) {
      this.synth.cancel();
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  getVoices(): SpeechSynthesisVoice[] {
    return this.synth ? this.synth.getVoices() : [];
  }

  setVoice(voiceURI: string): void {
    const voices = this.getVoices();
    const selectedVoice = voices.find(v => v.voiceURI === voiceURI);
    if (selectedVoice) {
      this.voice = selectedVoice;
      console.log('Voice changed to:', selectedVoice.name);
    }
  }
}

// Singleton instance
let ttsInstance: TTSController | null = null;

export const getTTS = (): TTSController => {
  // Only create instance in browser environment
  if (typeof window !== 'undefined' && !ttsInstance) {
    ttsInstance = new TTSController();
  }
  return ttsInstance || new TTSController();
};
