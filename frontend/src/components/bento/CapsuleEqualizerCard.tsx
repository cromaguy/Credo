import React, { useState } from 'react';
import { Activity } from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';

interface CapsuleEqualizerCardProps {
  scorecard: TrustScoreCard | null;
  developerMode: boolean;
}

export const CapsuleEqualizerCard: React.FC<CapsuleEqualizerCardProps> = ({
  scorecard,
  developerMode,
}) => {
  const [hoveredCol, setHoveredCol] = useState<number | null>(null);

  const hasData = scorecard !== null;

  let columns: Array<{
    label: string;
    top: { val: number | string; color: 'green' | 'orange' | 'neutral'; tall?: boolean };
    bottom: { val: number | string; color: 'green' | 'orange' | 'neutral' };
  }> = [];

  let totalSignals = 0;
  let validCount = 0;
  let anomalyCount = 0;

  if (hasData) {
    const visual = scorecard.detector_breakdown?.visual_detector;
    const audio = scorecard.detector_breakdown?.audio_detector;
    const splice = scorecard.detector_breakdown?.splice_detector;
    const claim = scorecard.detector_breakdown?.claim_verifier;

    const visualNatural = Math.max(1, Math.min(99, Math.round((1 - (visual?.visual_fake_score ?? 0)) * 100)));
    const visualArtifacts = Math.max(1, Math.min(99, Math.round((visual?.visual_fake_score ?? 0) * 100)));

    const audioOrganic = Math.max(1, Math.min(99, Math.round((1 - (audio?.audio_fake_score ?? 0)) * 100)));
    const audioSynth = Math.max(1, Math.min(99, Math.round((audio?.audio_fake_score ?? 0) * 100)));

    const syncContinuity = Math.max(1, Math.min(99, Math.round((1 - (splice?.sync_error_rate ?? 0)) * 100)));
    const syncError = Math.max(1, Math.min(99, Math.round((splice?.sync_error_rate ?? 0) * 100)));

    const claimTruth = Math.max(1, Math.min(99, Math.round((claim?.claim_confidence ?? 0.5) * 100)));
    const compressionScore = Math.max(1, Math.min(99, Math.round((1 - (visual?.compression_rate ?? 0.05)) * 100)));

    const cutsCount = splice?.cut_timestamps_seconds?.length || 0;
    const overallScore = Math.max(1, Math.min(99, Math.round(scorecard.credibility_score * 100)));
    const syncLagMs = splice?.sync_offset_ms || 0;

    const cutoffVal = audio?.spectral_anomaly_freq_khz != null
      ? `${audio.spectral_anomaly_freq_khz.toFixed(1)}k`
      : typeof audio?.metrics?.cutoff_khz === 'number'
      ? `${audio.metrics.cutoff_khz.toFixed(0)}k`
      : 'Nominal';

    const vocoderVal = audio?.vocoder_type || (audio?.voice_clone_label ? 'Synth' : 'Human');

    const claimConfVal = claim?.claim_confidence != null
      ? `${Math.round(claim.claim_confidence * 100)}%`
      : `${claimTruth}%`;

    const overallConfVal = scorecard.confidence_level != null
      ? `${Math.round(scorecard.confidence_level * 100)}%`
      : `${overallScore}%`;

    columns = [
      {
        label: 'Visual Realism',
        top: { val: visualNatural, color: visualNatural > 60 ? 'green' : 'orange', tall: true },
        bottom: { val: visualArtifacts, color: visualArtifacts > 40 ? 'orange' : 'neutral' },
      },
      {
        label: 'Compression',
        top: { val: compressionScore, color: 'green' },
        bottom: { val: Math.round((visual?.compression_rate ?? 0.05) * 100), color: 'neutral' },
      },
      {
        label: 'Voice Acoustics',
        top: { val: audioOrganic, color: audioOrganic > 60 ? 'green' : 'orange', tall: true },
        bottom: { val: audioSynth, color: audioSynth > 40 ? 'orange' : 'neutral' },
      },
      {
        label: 'Vocoder Cutoff',
        top: { val: cutoffVal, color: audio?.voice_clone_label ? 'orange' : 'green' },
        bottom: { val: vocoderVal, color: audio?.voice_clone_label ? 'orange' : 'green' },
      },
      {
        label: 'Detected Cuts',
        top: { val: cutsCount, color: cutsCount > 0 ? 'orange' : 'green', tall: cutsCount > 0 },
        bottom: {
          val: splice?.sync_measurable === false ? 'n/a' : `${Math.min(999, syncLagMs)}ms`,
          color: splice?.sync_measurable === false ? 'neutral' : syncLagMs > 200 ? 'orange' : 'neutral',
        },
      },
      {
        label: 'A/V Sync',
        top: { val: syncContinuity, color: syncContinuity > 60 ? 'green' : 'orange' },
        bottom: { val: syncError, color: syncError > 40 ? 'orange' : 'neutral' },
      },
      {
        label: 'Fact Veracity',
        top: { val: claimTruth, color: claimTruth > 60 ? 'green' : 'orange', tall: true },
        bottom: { val: claimConfVal, color: 'neutral' },
      },
      {
        label: 'Overall Trust',
        top: { val: overallScore, color: overallScore > 50 ? 'green' : 'orange', tall: true },
        bottom: { val: overallConfVal, color: 'neutral' },
      },
    ];

    totalSignals = columns.length * 2 + (scorecard.evidence_trail?.length || 0);
    validCount = columns.filter((c) => c.top.color === 'green').length + columns.filter((c) => c.bottom.color === 'green').length;
    anomalyCount = columns.filter((c) => c.top.color === 'orange').length + columns.filter((c) => c.bottom.color === 'orange').length;
  }

  const activeCol = hoveredCol !== null && columns[hoveredCol] ? columns[hoveredCol] : null;

  return (
    <div className="flex flex-col justify-between flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Activity className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            {developerMode ? 'Modality Signal Frequencies' : 'Forensic Signals'}
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {developerMode ? 'MODALITIES' : 'SIGNALS'}
        </span>
      </div>

      {!hasData ? (
        <div className="py-12 flex flex-col items-center justify-center text-center space-y-2">
          <Activity className="w-8 h-8 text-[var(--text-muted)] stroke-[1.5]" />
          <p className="text-xs font-semibold text-[var(--text-primary)]">
            Awaiting Video Verification
          </p>
          <p className="text-[11px] text-[var(--text-muted)] max-w-sm">
            Paste a social video URL or drop an MP4 clip to measure real forensic frequencies across visual, voice, cut, and claim detectors.
          </p>
        </div>
      ) : (
        <div className="relative flex items-center justify-between gap-2 h-44">
          {columns.map((col, idx) => {
            const isHovered = hoveredCol === idx;
            const getPillStyle = (item: { color: string; tall?: boolean }) => {
              const isGreen = item.color === 'green';
              const isOrange = item.color === 'orange';

              return {
                bg: isGreen
                  ? 'bg-[var(--accent-lime)] text-on-accent shadow-xs'
                  : isOrange
                  ? 'bg-[var(--accent-orange)] text-on-accent shadow-xs'
                  : 'bg-[var(--bg-pill)] text-[var(--text-primary)] border border-[var(--border-subtle)]',
                height: item.tall ? 'h-14 sm:h-16' : 'h-10 sm:h-11',
              };
            };

            const topStyle = getPillStyle(col.top);
            const bottomStyle = getPillStyle(col.bottom);

            return (
              <div
                key={idx}
                className="relative flex-1 flex flex-col items-center justify-between h-full group/stem cursor-pointer"
                onMouseEnter={() => setHoveredCol(idx)}
                onMouseLeave={() => setHoveredCol(null)}
              >
                <div
                  className={`absolute inset-y-0 w-[1.5px] transition-colors duration-150 ${
                    isHovered ? 'bg-[var(--accent-lime)]' : 'bg-[var(--border-subtle)]'
                  }`}
                />

                <div
                  className={`relative z-10 w-7 sm:w-8 ${topStyle.height} rounded-full ${topStyle.bg} flex items-center justify-center font-bold text-[10px] sm:text-[11px] font-display transition-transform duration-150 ${
                    isHovered ? 'scale-110 shadow-md ring-2 ring-[var(--accent-lime)]/30' : ''
                  }`}
                >
                  {col.top.val}
                </div>

                <div
                  className={`relative z-10 w-7 sm:w-8 ${bottomStyle.height} rounded-full ${bottomStyle.bg} flex items-center justify-center font-bold text-[10px] sm:text-[11px] font-display transition-transform duration-150 ${
                    isHovered ? 'scale-110 shadow-md ring-2 ring-[var(--accent-orange)]/30' : ''
                  }`}
                >
                  {col.bottom.val}
                </div>
              </div>
            );
          })}

          {activeCol && (
            <div
              className="absolute -top-7 pointer-events-none transform -translate-x-1/2 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl border border-[var(--border-subtle)] text-[11px] font-mono text-[var(--text-primary)] shadow-xl whitespace-nowrap z-30 animate-fade-in"
              style={{
                left: `${Math.max(15, Math.min(85, ((hoveredCol! + 0.5) / columns.length) * 100))}%`,
              }}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  activeCol.top.color === 'orange'
                    ? 'bg-[var(--accent-orange)] animate-pulse'
                    : 'bg-[var(--accent-lime)]'
                }`}
              />
              <span className="font-bold text-[var(--text-primary)]">{activeCol.label}</span>
              <span className="text-[var(--text-muted)] opacity-40">·</span>
              <span
                className={`font-semibold ${
                  activeCol.top.color === 'orange'
                    ? 'text-[var(--accent-orange)]'
                    : 'text-[var(--accent-lime)]'
                }`}
              >
                Top: {activeCol.top.val}
              </span>
              <span className="text-[var(--text-muted)] opacity-40">/</span>
              <span className="text-[var(--text-secondary)] font-sans">Base: {activeCol.bottom.val}</span>
            </div>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 pt-4 mt-6 text-xs text-[var(--text-secondary)]">
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--bg-pill)]" />
            <span>Baseline</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-lime)]" />
            <span>Passed ({hasData ? validCount : 0})</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-orange)]" />
            <span>Flagged ({hasData ? anomalyCount : 0})</span>
          </div>
        </div>

        <div className="font-mono text-xs text-[var(--text-muted)]">
          Telemetry Readings: <strong className="text-[var(--text-primary)]">{hasData ? totalSignals : 0}</strong>
        </div>
      </div>
    </div>
  );
};
