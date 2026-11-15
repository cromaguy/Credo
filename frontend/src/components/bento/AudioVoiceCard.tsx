import React, { useMemo, useState } from 'react';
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
  const [hoveredBar, setHoveredBar] = useState<number | null>(null);

  const hasData = scorecard !== null;
  const audioDetector = scorecard?.detector_breakdown?.audio_detector;
  const audioScore = audioDetector?.audio_fake_score ?? 0;
  const organicRate = Math.max(0, Math.min(100, Math.round((1 - audioScore) * 100 * 10) / 10));
  const synthRate = Math.max(0, Math.min(100, Math.round(audioScore * 100 * 10) / 10));
  const vocoder = audioDetector?.vocoder_type || (hasData ? 'Natural Acoustics' : 'None');
  const cutoffKhz = audioDetector?.spectral_anomaly_freq_khz ?? null;
  const isClone = Boolean(audioDetector?.voice_clone_label) || audioScore > 0.45;

  const metrics = audioDetector?.metrics ?? {};
  const speechRatio = typeof metrics.speech_band_ratio === 'number' ? metrics.speech_band_ratio : 0.65;
  const decayRatio = typeof metrics.decay_ratio === 'number' ? metrics.decay_ratio : 0.35;
  const effectiveCutoff = cutoffKhz ?? (isClone ? 12.0 : 18.0);

  const numBars = 22;
  const spectrumBars = useMemo(() => {
    const bars: Array<{ freqKhz: number; heightPct: number; isCutoff: boolean; isAnomaly: boolean }> = [];

    for (let i = 0; i < numBars; i++) {
      const freqKhz = 0.5 + (i / (numBars - 1)) * 19.5;
      let power = 0;

      if (!hasData) {
        power = 15;
      } else {
        if (freqKhz <= 4.0) {
          power = Math.min(95, Math.max(40, speechRatio * 100 + (Math.sin(i * 1.2) * 15)));
        } else if (freqKhz <= effectiveCutoff) {
          const decayProgress = (freqKhz - 4.0) / Math.max(1, effectiveCutoff - 4.0);
          power = Math.max(18, 70 - decayProgress * (1 - decayRatio) * 60 + Math.sin(i * 0.9) * 8);
        } else {
          if (isClone) {
            power = Math.max(4, 12 - (freqKhz - effectiveCutoff) * 2);
          } else {
            power = Math.max(8, 28 - (freqKhz - effectiveCutoff) * 1.5 + Math.sin(i * 0.8) * 4);
          }
        }
      }

      const isNearCutoff = Math.abs(freqKhz - effectiveCutoff) < 1.2 && isClone;
      const isAboveAnomalyCutoff = freqKhz > effectiveCutoff && isClone;

      bars.push({
        freqKhz: Math.round(freqKhz * 10) / 10,
        heightPct: Math.max(6, Math.min(98, Math.round(power))),
        isCutoff: isNearCutoff,
        isAnomaly: isAboveAnomalyCutoff || isNearCutoff,
      });
    }

    return bars;
  }, [hasData, speechRatio, decayRatio, effectiveCutoff, isClone]);

  const activeBar = hoveredBar !== null && spectrumBars[hoveredBar] ? spectrumBars[hoveredBar] : null;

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

      <div className="relative h-28 w-full mt-6 flex flex-col justify-end">
        <div className="absolute inset-x-0 bottom-0 h-full border-b border-[var(--border-subtle)] flex items-end justify-between gap-1 pb-1">
          {spectrumBars.map((bar, idx) => {
            const isHovered = hoveredBar === idx;
            let barBg = 'bg-[var(--bg-pill)] opacity-50';
            if (hasData) {
              if (bar.isAnomaly) {
                barBg = 'bg-[var(--accent-orange)] shadow-xs';
              } else {
                barBg = 'bg-[var(--accent-lime)] shadow-xs';
              }
            }

            return (
              <div
                key={idx}
                className="relative flex-1 h-full flex items-end justify-center group cursor-pointer"
                onMouseEnter={() => setHoveredBar(idx)}
                onMouseLeave={() => setHoveredBar(null)}
              >
                <div
                  className={`w-full max-w-[8px] rounded-t-full transition-all duration-200 ${barBg} ${
                    isHovered ? 'scale-y-105 brightness-125' : ''
                  }`}
                  style={{ height: `${bar.heightPct}%` }}
                />
              </div>
            );
          })}
        </div>

        {activeBar && (
          <div
            className="absolute -top-7 pointer-events-none transform -translate-x-1/2 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl border border-[var(--border-subtle)] text-[11px] font-mono text-[var(--text-primary)] shadow-xl whitespace-nowrap z-30 animate-fade-in"
            style={{
              left: `${Math.max(15, Math.min(85, ((hoveredBar! + 0.5) / numBars) * 100))}%`,
            }}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                activeBar.isAnomaly
                  ? 'bg-[var(--accent-orange)] animate-pulse'
                  : 'bg-[var(--accent-lime)]'
              }`}
            />
            <span className="font-bold text-[var(--text-primary)]">{activeBar.freqKhz} kHz</span>
            <span className="text-[var(--text-muted)] opacity-40">·</span>
            <span className="text-[var(--text-secondary)] font-sans">{activeBar.heightPct}% energy</span>
            {activeBar.isAnomaly && (
              <>
                <span className="text-[var(--text-muted)] opacity-40">·</span>
                <span className="text-[var(--accent-orange)] font-semibold font-sans">Cutoff Rolloff</span>
              </>
            )}
          </div>
        )}

        <div className="absolute bottom-1 inset-x-0 flex items-center justify-between text-[9px] font-mono text-[var(--text-muted)] pointer-events-none">
          <span>0.5k</span>
          <span>4kHz Formants</span>
          <span>10k</span>
          <span>{cutoffKhz != null ? `${cutoffKhz}k Cutoff` : '16kHz Nyquist'}</span>
        </div>
      </div>

      <div className="w-full flex items-center justify-between mt-4 text-[10px] text-[var(--text-muted)] font-mono">
        <span>
          {hasData
            ? cutoffKhz != null
              ? `${cutoffKhz.toFixed(1)}kHz Spectral Envelope`
              : 'Spectral envelope nominal'
            : '16 kHz conditioned speech'}
        </span>
        <span
          className={`font-semibold flex items-center gap-1.5 ${
            hasData && isClone ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'
          }`}
        >
          <Activity className="w-3 h-3" />
          {hasData ? (isClone ? `Cutoff Anomaly (${vocoder})` : 'Natural Resonance') : 'Standby'}
        </span>
      </div>
    </div>
  );
};
