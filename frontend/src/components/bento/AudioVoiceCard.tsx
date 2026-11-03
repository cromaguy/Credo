import React from 'react';
import { Volume2, ArrowUp, ArrowDown, Activity } from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';

interface AudioVoiceCardProps {
  scorecard: TrustScoreCard | null;
  developerMode: boolean;
}

export const AudioVoiceCard: React.FC<AudioVoiceCardProps> = ({
  scorecard,
  developerMode,
}) => {
  const hasData = scorecard !== null;
  const audioDetector = scorecard?.detector_breakdown?.audio_detector;
  const audioScore = audioDetector?.audio_fake_score ?? 0;
  const organicRate = Math.max(0, Math.min(100, Math.round((1 - audioScore) * 100 * 10) / 10));
  const synthRate = Math.max(0, Math.min(100, Math.round(audioScore * 100 * 10) / 10));
  const vocoder = audioDetector?.vocoder_type || (hasData ? 'Natural Acoustics' : 'None');
  const cutoffKhz = audioDetector?.spectral_anomaly_freq_khz ?? null;
  // Only the dot matrix needs a number to plot against; the footer reports the real value.
  const cutoffForPlot = cutoffKhz ?? 15;
  const isClone = Boolean(audioDetector?.voice_clone_label);

  const numRows = 7;
  const numCols = 15;

  const dotMatrix: Array<Array<'green' | 'orange' | 'neutral' | 'empty'>> = [];

  for (let r = 0; r < numRows; r++) {
    const row: Array<'green' | 'orange' | 'neutral' | 'empty'> = [];
    for (let c = 0; c < numCols; c++) {
      if (!hasData) {
        row.push('neutral');
      } else {
        const rowThreshold = (numRows - 1 - r) / (numRows - 1);
        const freqKhz = 1.0 + (c / (numCols - 1)) * 14.0;

        if (isClone) {
          const isNearCutoff = Math.abs(freqKhz - cutoffForPlot) < 1.8;
          const isAboveCutoff = freqKhz > cutoffForPlot;

          if (isAboveCutoff) {
            row.push(rowThreshold <= 0.15 ? 'neutral' : 'empty');
          } else if (isNearCutoff) {
            row.push(rowThreshold <= 0.85 ? 'orange' : 'empty');
          } else {
            row.push(rowThreshold <= 0.6 ? (r >= 4 ? 'green' : 'neutral') : 'empty');
          }
        } else {
          const vocalEnergy = Math.max(0.1, 1.0 - (freqKhz / 16.0) * 0.85);
          if (rowThreshold <= vocalEnergy) {
            row.push(rowThreshold <= 0.4 ? 'green' : 'neutral');
          } else {
            row.push('empty');
          }
        }
      }
    }
    dotMatrix.push(row);
  }

  return (
    <div className="flex flex-col justify-between flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Volume2 className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            {developerMode ? 'Vocoder & STFT Spectrum' : 'Voice & Audio'}
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {developerMode ? 'SPECTRAL' : 'AUDIO'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-5">
        <div>
          <div className="flex items-center gap-1.5 text-xs text-[var(--accent-lime)] font-semibold mb-1">
            <ArrowUp className="w-3.5 h-3.5 fill-current" />
            <span className="text-3xl font-extrabold text-[var(--text-primary)] font-display">
              {hasData ? `${organicRate}%` : '--'}
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            {hasData ? (developerMode ? 'Formant Energy' : 'Human Voice') : 'Awaiting Audio'}
          </p>
        </div>

        <div>
          <div className="flex items-center gap-1.5 text-xs text-[var(--accent-orange)] font-semibold mb-1">
            <ArrowDown className="w-3.5 h-3.5 fill-current" />
            <span className="text-3xl font-extrabold text-[var(--text-primary)] font-display">
              {hasData ? `${synthRate}%` : '--'}
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            {hasData ? (developerMode ? `Neural Clone (${vocoder})` : 'Cloned Voice') : 'No Synth Voice'}
          </p>
        </div>
      </div>

      <div className="flex flex-col items-center justify-center">
        <div className="grid grid-rows-7 gap-1.5 w-full">
          {dotMatrix.map((row, rIdx) => (
            <div key={rIdx} className="flex items-center justify-between gap-1 w-full">
              {row.map((dot, cIdx) => {
                let dotClass = 'opacity-0';
                if (!hasData) {
                  dotClass = 'bg-[var(--border-subtle)] opacity-30';
                } else if (dot === 'green') {
                  dotClass = 'bg-[var(--accent-lime)] opacity-100 shadow-sm shadow-[var(--accent-lime)]/20';
                } else if (dot === 'orange') {
                  dotClass = 'bg-[var(--accent-orange)] opacity-100 shadow-sm shadow-[var(--accent-orange)]/20';
                } else if (dot === 'neutral') {
                  dotClass = 'bg-[var(--border-subtle)] opacity-70';
                }

                return (
                  <div
                    key={cIdx}
                    className={`w-2.5 h-2.5 sm:w-3 sm:h-3 rounded-full transition-all duration-200 ${dotClass}`}
                  />
                );
              })}
            </div>
          ))}
        </div>

        <div className="w-full flex items-center justify-between mt-4 text-[10px] text-[var(--text-muted)] font-mono">
          <span>
            {hasData
              ? cutoffKhz != null
                ? `${cutoffKhz.toFixed(1)}kHz Spectral Envelope`
                : 'Spectral envelope not measured'
              : '16kHz Demucs Audio Isolate'}
          </span>
          <span className={`font-semibold flex items-center gap-1.5 ${hasData && isClone ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'}`}>
            <Activity className="w-3 h-3" />
            {hasData ? (isClone ? `Cutoff Anomaly (${vocoder})` : 'Natural Resonance') : 'Standby'}
          </span>
        </div>
      </div>
    </div>
  );
};
