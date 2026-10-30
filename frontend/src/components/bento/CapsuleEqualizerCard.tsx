import React from 'react';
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
        top: { val: audio?.spectral_anomaly_freq_khz ? `${audio.spectral_anomaly_freq_khz}k` : '15k', color: audio?.voice_clone_label ? 'orange' : 'green' },
        bottom: { val: audio?.voice_clone_label ? 'Synth' : 'Human', color: audio?.voice_clone_label ? 'orange' : 'green' },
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
        bottom: { val: Math.round((1 - (claim?.claim_confidence ?? 0.5)) * 100), color: 'neutral' },
      },
      {
        label: 'Overall Trust',
        top: { val: overallScore, color: overallScore > 50 ? 'green' : 'orange', tall: true },
        bottom: { val: Math.round((scorecard.confidence_level || 0.9) * 100), color: 'neutral' },
      },
    ];

    totalSignals = columns.length * 2 + (scorecard.evidence_trail?.length || 0);
    validCount = columns.filter((c) => c.top.color === 'green').length + columns.filter((c) => c.bottom.color === 'green').length;
    anomalyCount = columns.filter((c) => c.top.color === 'orange').length + columns.filter((c) => c.bottom.color === 'orange').length;
  }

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
            const getPillStyle = (item: { color: string; tall?: boolean }) => {
              const isGreen = item.color === 'green';
              const isOrange = item.color === 'orange';

              return {
                bg: isGreen
                  ? 'bg-[var(--accent-lime)] text-on-accent'
                  : isOrange
                  ? 'bg-[var(--accent-orange)] text-on-accent'
                  : 'bg-[var(--bg-pill)] text-[var(--text-primary)]',
                height: item.tall ? 'h-16' : 'h-11',
              };
            };

            const topStyle = getPillStyle(col.top);
            const bottomStyle = getPillStyle(col.bottom);

            return (
              <div
                key={idx}
                className="relative flex-1 flex flex-col items-center justify-between h-full group/stem"
                title={`${col.label}: Top ${col.top.val} / Bottom ${col.bottom.val}`}
              >
                <div className="absolute inset-y-0 w-[1px] bg-[var(--border-subtle)]" />

                <div
                  className={`relative z-10 w-7 sm:w-8 ${topStyle.height} rounded-full ${topStyle.bg} flex items-center justify-center font-bold text-[10px] sm:text-[11px] font-display hover:scale-105 transition-transform duration-150 cursor-pointer`}
                >
                  {col.top.val}
                </div>

                <div
                  className={`relative z-10 w-7 sm:w-8 ${bottomStyle.height} rounded-full ${bottomStyle.bg} flex items-center justify-center font-bold text-[10px] sm:text-[11px] font-display hover:scale-105 transition-transform duration-150 cursor-pointer`}
                >
                  {col.bottom.val}
                </div>
              </div>
            );
          })}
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
