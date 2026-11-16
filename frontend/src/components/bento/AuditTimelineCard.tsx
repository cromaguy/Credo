import React, { useRef, useState } from 'react';
import { Check, AlertTriangle, Clock } from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';
import { formatReportedGenre } from '../../utils/genre';

interface AuditTimelineCardProps {
  scorecard: TrustScoreCard | null;
  developerMode: boolean;
}

export const AuditTimelineCard: React.FC<AuditTimelineCardProps> = ({
  scorecard,
  developerMode,
}) => {
  const [scrubber, setScrubber] = useState<{ xPct: number; timeS: number } | null>(null);
  const trackAreaRef = useRef<HTMLDivElement | null>(null);

  const hasData = scorecard !== null;

  const cuts = scorecard?.detector_breakdown?.splice_detector?.cut_timestamps_seconds || [];
  const evidence = scorecard?.evidence_trail || [];
  const splice = scorecard?.detector_breakdown?.splice_detector;
  const audio = scorecard?.detector_breakdown?.audio_detector;
  const claim = scorecard?.detector_breakdown?.claim_verifier;
  const durationReported = scorecard?.content?.duration_seconds;

  const maxCut = cuts.length > 0 ? Math.max(...cuts) : 0;
  const maxEvidence = evidence.reduce(
    (max, e) => Math.max(max, e.timestamp_end_s || e.timestamp_start_s || 0),
    0
  );
  const totalDuration = Math.max(
    15,
    Math.ceil(Math.max(durationReported || 0, maxCut, maxEvidence, 20))
  );

  interface TimelineBar {
    timeLabel: string;
    label: string;
    color: 'green' | 'orange' | 'neutral';
    badge: string | number;
    offsetPercent: number;
    widthPercent: number;
  }

  const rows: TimelineBar[] = [];

  if (hasData) {
    if (cuts.length > 0) {
      const firstCut = cuts[0];
      const lastCut = cuts[cuts.length - 1];
      const startPct = Math.max(2, Math.min(80, Math.round((firstCut / totalDuration) * 100)));
      const endPct = Math.min(98, Math.max(startPct + 12, Math.round((lastCut / totalDuration) * 100)));
      const widthPct = Math.max(14, endPct - startPct);

      rows.push({
        timeLabel: `${firstCut.toFixed(1)}s`,
        label: `Detected Cut Splices (${cuts.length})`,
        color: 'orange',
        badge: `${cuts.length} SSIM cuts`,
        offsetPercent: startPct,
        widthPercent: widthPct,
      });
    } else {
      rows.push({
        timeLabel: '0.0s',
        label: 'Continuous Visual Sequence',
        color: 'green',
        badge: 'No Splices',
        offsetPercent: 2,
        widthPercent: 96,
      });
    }

    const isClone = Boolean(audio?.voice_clone_label) || (audio?.audio_fake_score ?? 0) > 0.45;
    const audioCutoff = audio?.spectral_anomaly_freq_khz
      ? `${audio.spectral_anomaly_freq_khz.toFixed(1)}kHz`
      : 'Natural';
    const vocoderLabel = audio?.vocoder_type || (isClone ? 'Neural Vocoder' : 'Organic Acoustics');
    rows.push({
      timeLabel: `0.0s – ${totalDuration.toFixed(0)}s`,
      label: isClone ? `Vocoder Cutoff (${audioCutoff})` : 'Acoustic Resonance',
      color: isClone ? 'orange' : 'green',
      badge: vocoderLabel,
      offsetPercent: 2,
      widthPercent: isClone ? 78 : 96,
    });

    const syncOffset = splice?.sync_offset_ms || 0;
    const syncSampled = splice?.sync_measurable !== false;
    const isDesync = syncSampled && (syncOffset > 150 || (splice?.sync_error_rate || 0) > 0.35);
    rows.push({
      timeLabel: syncSampled ? `${syncOffset}ms` : 'N/A',
      label: 'A/V Temporal Alignment',
      color: isDesync ? 'orange' : syncSampled ? 'green' : 'neutral',
      badge: syncSampled ? `${syncOffset}ms lag · ${((splice?.sync_error_rate || 0) * 100).toFixed(0)}% err` : 'Sparse frames',
      offsetPercent: syncSampled ? Math.min(60, Math.max(5, Math.round((syncOffset / 500) * 50))) : 5,
      widthPercent: syncSampled ? 70 : 90,
    });

    const claimGenre = formatReportedGenre(claim?.content_type, claim?.is_satire_or_entertainment);
    const claimLabel = claim?.is_satire_or_entertainment
      ? 'Not applicable'
      : claim?.veracity_label || 'Unverified';
    const isRefuted = claimLabel.toLowerCase() === 'refuted';
    rows.push({
      timeLabel: claimGenre,
      label: `Narrative Context (${claimGenre})`,
      color: isRefuted ? 'orange' : 'neutral',
      badge: claim?.is_satire_or_entertainment
        ? `${claimGenre} · format match`
        : `${claimLabel} (${Math.round((claim?.claim_confidence ?? 0.5) * 100)}% claim conf)`,
      offsetPercent: 2,
      widthPercent: 96,
    });

    evidence.slice(0, 2).forEach((item) => {
      const startS = item.timestamp_start_s || 0;
      const endS = item.timestamp_end_s || (startS > 0 ? startS + 3 : totalDuration);
      const startPct = Math.min(85, Math.max(2, Math.round((startS / totalDuration) * 100)));
      const endPct = Math.min(98, Math.max(startPct + 12, Math.round((endS / totalDuration) * 100)));
      const widthPct = Math.max(12, endPct - startPct);

      rows.push({
        timeLabel: startS > 0 ? `${startS.toFixed(1)}s` : 'Global',
        label: item.modality.replace('_', ' '),
        color: item.confidence > 0.5 ? 'orange' : 'green',
        badge: `${Math.round(item.confidence * 100)}% ${item.score_label ?? 'confidence'}`,
        offsetPercent: startPct,
        widthPercent: widthPct,
      });
    });
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!trackAreaRef.current) return;
    const rect = trackAreaRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const xPct = (x / rect.width) * 100;
    const timeS = Math.round((x / rect.width) * totalDuration * 10) / 10;
    setScrubber({ xPct, timeS });
  };

  return (
    <div className="flex flex-col justify-between flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Clock className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            {developerMode ? 'Temporal Splice & A/V Sync' : 'Verification Timeline'}
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {developerMode ? 'TEMPORAL' : 'TIMELINE'}
        </span>
      </div>

      {!hasData ? (
        <div className="py-16 flex flex-col items-center justify-center text-center space-y-2 my-auto">
          <Clock className="w-8 h-8 text-[var(--text-muted)] stroke-[1.5]" />
          <p className="text-xs font-semibold text-[var(--text-primary)]">
            Awaiting Video Timeline
          </p>
          <p className="text-[11px] text-[var(--text-muted)] max-w-sm">
            Video frames, audio segments, and detected cut splices will plot along the time axis once analyzed.
          </p>
        </div>
      ) : (
        <div
          ref={trackAreaRef}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setScrubber(null)}
          className="relative py-2 flex-1 flex flex-col justify-between cursor-crosshair"
        >
          <div className="absolute inset-0 flex justify-between pointer-events-none px-12">
            {[0, 1, 2, 3, 4, 5, 6].map((i) => (
              <div
                key={i}
                className="h-full border-r border-dashed border-[var(--border-subtle)]"
              />
            ))}
          </div>

          {scrubber && (
            <div
              className="absolute inset-y-0 w-[1.5px] bg-[var(--accent-lime)] shadow-[0_0_8px_var(--accent-lime)] pointer-events-none z-30"
              style={{ left: `calc(${scrubber.xPct}% * 0.85 + 48px)` }}
            >
              <div className="absolute -top-6 -translate-x-1/2 inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl border border-[var(--border-subtle)] text-[10px] font-mono font-bold text-[var(--accent-lime)] shadow-xl whitespace-nowrap animate-fade-in">
                <span className="w-1.5 h-1.5 rounded-full shrink-0 bg-[var(--accent-lime)]" />
                <span>{scrubber.timeS.toFixed(1)}s</span>
              </div>
            </div>
          )}

          <div className="space-y-4 relative z-10 my-auto">
            {rows.map((row, idx) => {
              const isGreen = row.color === 'green';
              const isOrange = row.color === 'orange';

              const bgClass = isGreen
                ? 'bg-[var(--accent-lime)] text-on-accent shadow-xs'
                : isOrange
                ? 'bg-[var(--accent-orange)] text-on-accent shadow-xs'
                : 'bg-[var(--bg-pill)] text-[var(--text-primary)] border border-[var(--border-subtle)]';

              return (
                <div key={idx} className="flex items-center gap-3 text-xs">
                  <span className="w-16 text-[10px] font-mono font-medium text-[var(--text-muted)] text-right shrink-0 truncate">
                    {row.timeLabel}
                  </span>

                  <div className="flex-1 relative h-6 sm:h-7">
                    <div
                      style={{
                        left: `${row.offsetPercent}%`,
                        width: `${row.widthPercent}%`,
                      }}
                      className={`absolute inset-y-0 rounded-full ${bgClass} flex items-center justify-between px-3 text-[10px] sm:text-[11px] font-bold font-display hover:scale-[1.02] transition-transform duration-150 cursor-pointer`}
                      title={`${row.label} (${row.timeLabel})`}
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        {isGreen ? (
                          <Check className="w-3 h-3 stroke-[2.5] shrink-0" />
                        ) : (
                          <AlertTriangle className="w-3 h-3 stroke-[2.5] shrink-0" />
                        )}
                        <span className="hidden sm:inline font-semibold truncate">{row.label}</span>
                      </div>

                      <span className="opacity-95 font-mono shrink-0 ml-2">{row.badge}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="flex items-center justify-between pl-16 pr-1 pt-3 text-[10px] font-mono text-[var(--text-muted)]">
            <span>0s</span>
            <span>{Math.round(totalDuration * 0.16)}s</span>
            <span>{Math.round(totalDuration * 0.33)}s</span>
            <span>{Math.round(totalDuration * 0.5)}s</span>
            <span>{Math.round(totalDuration * 0.66)}s</span>
            <span>{Math.round(totalDuration * 0.83)}s</span>
            <span>{Math.round(totalDuration)}s</span>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 pt-4 mt-6 text-xs text-[var(--text-secondary)]">
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-lime)]" />
            <span>Consistent</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-orange)]" />
            <span>Anomaly</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[var(--bg-pill)]" />
            <span>Context</span>
          </div>
        </div>

        <div className="font-mono text-xs text-[var(--text-muted)]">
          Cuts Flagged: <strong className="text-[var(--text-primary)]">{hasData ? cuts.length : 0}</strong>
        </div>
      </div>
    </div>
  );
};
