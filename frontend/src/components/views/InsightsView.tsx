import React from 'react';
import { Eye, Volume2, Scissors, MessageSquare, Keyboard } from 'lucide-react';

export const InsightsView: React.FC = () => {
  return (
    <div className="space-y-6 select-none animate-in fade-in duration-200">
      <div>
        <h2 className="text-xl sm:text-2xl font-extrabold font-display uppercase tracking-tight text-[var(--text-primary)]">
          Credo Methodology & Verification Guide
        </h2>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="bento-card p-6 space-y-3">
          <div className="flex items-center gap-3">
            <Eye className="w-5 h-5 text-[var(--accent-lime)]" />
            <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
              1. Visual Realism & GAN Deconvolution
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Measures 2D Radial FFT high-frequency noise profiles and Error Level Analysis (ELA).
            Generative adversarial networks (GANs) and diffusion algorithms leave distinct spectral
            fingerprints in the Laplacian frequency domain that differ from physical camera sensors.
          </p>
        </div>

        <div className="bento-card p-6 space-y-3">
          <div className="flex items-center gap-3">
            <Volume2 className="w-5 h-5 text-[var(--accent-orange)]" />
            <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
              2. Acoustic Forensics & Vocoder Cutoff
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Neural vocoders (e.g. HiFi-GAN, WaveGlow, ElevenLabs) often truncate upper acoustic
            frequencies above 4kHz-8kHz or produce unnatural spectral flux stability. Credo isolates
            the vocal track using Demucs and analyzes short-time Fourier transform (STFT) rolloff.
          </p>
        </div>

        <div className="bento-card p-6 space-y-3">
          <div className="flex items-center gap-3">
            <Scissors className="w-5 h-5 text-[var(--accent-orange)]" />
            <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
              3. Temporal Splice & Lip Sync Telemetry
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Scans frame-to-frame Structural Similarity (SSIM) to flag hidden cuts, face-swapping seam
            transitions, and cross-modal lip desynchronization. Deepfake swaps frequently reveal temporal
            boundary flickering or acoustic-lip lag.
          </p>
        </div>

        <div className="bento-card p-6 space-y-3">
          <div className="flex items-center gap-3">
            <MessageSquare className="w-5 h-5 text-[var(--accent-lime)]" />
            <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
              4. Retrieval-Augmented Fact Veracity
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Transcribes spoken dialogue and cross-references extracted factual assertions against
            public registry records and historical event databases to detect out-of-context misattributions.
          </p>
        </div>
      </div>

      <div className="bento-card p-6 sm:p-7 space-y-4">
        <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
          <Keyboard className="w-4 h-4 text-[var(--accent-lime)]" />
          Productivity Keyboard Shortcuts
        </h3>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4 pt-1">
          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] flex items-center justify-between">
            <span className="text-xs text-[var(--text-secondary)] font-medium">Focus Search Input</span>
            <kbd className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] text-xs font-mono font-bold text-[var(--text-primary)]">
              Ctrl+K
            </kbd>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] flex items-center justify-between">
            <span className="text-xs text-[var(--text-secondary)] font-medium">Toggle Developer Mode</span>
            <kbd className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] text-xs font-mono font-bold text-[var(--text-primary)]">
              D
            </kbd>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] flex items-center justify-between">
            <span className="text-xs text-[var(--text-secondary)] font-medium">Open Audit History</span>
            <kbd className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] text-xs font-mono font-bold text-[var(--text-primary)]">
              H
            </kbd>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] flex items-center justify-between">
            <span className="text-xs text-[var(--text-secondary)] font-medium">Reset to New Scan</span>
            <kbd className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] text-xs font-mono font-bold text-[var(--text-primary)]">
              R
            </kbd>
          </div>
        </div>
      </div>
    </div>
  );
};
