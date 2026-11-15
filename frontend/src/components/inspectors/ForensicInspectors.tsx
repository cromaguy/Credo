import React, { useEffect, useMemo, useState } from 'react';
import {
  Eye,
  Volume2,
  Scissors,
  MessageSquare,
  CheckCircle2,
  Sparkles,
  ZoomIn,
  Fingerprint,
  ImageOff,
  Cpu,
  AlertTriangle,
} from 'lucide-react';
import type { FrameInspection, TrustScoreCard } from '../../types/credo';

interface ForensicInspectorsProps {
  scorecard: TrustScoreCard;
}

const pct = (value?: number | null) => `${((value ?? 0) * 100).toFixed(1)}%`;

const verdictTone = (verdict?: string) => {
  if (verdict === 'synthetic') return 'text-[var(--accent-danger)]';
  if (verdict === 'suspicious') return 'text-[var(--accent-orange)]';
  if (verdict === 'natural') return 'text-[var(--accent-lime)]';
  return 'text-[var(--text-secondary)]';
};

export const ForensicInspectors: React.FC<ForensicInspectorsProps> = ({ scorecard }) => {
  const [activeTab, setActiveTab] = useState<'visual' | 'audio' | 'splice' | 'claim'>('visual');
  const [selected, setSelected] = useState<{
    url: string;
    index: number;
    inspection?: FrameInspection;
  } | null>(null);
  const [frames, setFrames] = useState<string[]>([]);
  const [brokenFrames, setBrokenFrames] = useState<Record<string, boolean>>({});
  const [audioTrack, setAudioTrack] = useState<'full' | 'vocals' | 'background'>('full');
  const [showMask, setShowMask] = useState<boolean>(false);

  const { detector_breakdown, video_id } = scorecard;
  const { visual_detector, audio_detector, splice_detector, claim_verifier } = detector_breakdown;

  const inspections = useMemo(
    () => visual_detector.frame_inspections ?? [],
    [visual_detector.frame_inspections],
  );
  const inspectionByName = useMemo(() => {
    const map = new Map<string, FrameInspection>();
    inspections.forEach((inspection) => {
      if (inspection.filename) map.set(inspection.filename, inspection);
    });
    return map;
  }, [inspections]);
  const flaggedIndices = useMemo(() => {
    if (inspections.length > 0) {
      return new Set(
        inspections.filter((f) => f.fake_probability >= 0.5).map((i) => i.index),
      );
    }
    return new Set(visual_detector.suspicious_frame_indices ?? []);
  }, [inspections, visual_detector.suspicious_frame_indices]);

  useEffect(() => {
    let cancelled = false;
    setFrames([]);
    setBrokenFrames({});

    (async () => {
      try {
        const resp = await fetch(`/api/v1/reports/${video_id}/frames?_t=${Date.now()}`, {
          cache: 'no-store',
        });
        const data = await resp.json();
        if (!cancelled) setFrames(Array.isArray(data?.frames) ? data.frames : []);
      } catch {
        if (!cancelled) setFrames([]);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [video_id]);

  const audioMetrics = audio_detector.metrics ?? {};
  const visionMode = visual_detector.mode ?? 'heuristic';
  const modelActive = visionMode === 'hybrid_model';

  const tabs = [
    {
      id: 'visual',
      label: 'Visual Forgeries',
      badge: `${(visual_detector.visual_fake_score * 100).toFixed(0)}% Fake`,
      isAlert: visual_detector.visual_fake_score > 0.5 || flaggedIndices.size > 0,
      icon: Eye,
    },
    {
      id: 'audio',
      label: 'Audio & Vocoder',
      badge: `${(audio_detector.audio_fake_score * 100).toFixed(0)}% Fake`,
      isAlert: audio_detector.audio_fake_score > 0.5,
      icon: Volume2,
    },
    {
      id: 'splice',
      label: 'Splice & A/V Sync',
      badge:
        splice_detector.sync_measurable === false
          ? 'Sparse Sampling'
          : `${splice_detector.sync_offset_ms}ms Lag`,
      isAlert: splice_detector.ssim_drop_flag || splice_detector.sync_error_rate > 0.4,
      icon: Scissors,
    },
    {
      id: 'claim',
      label: 'Claim & Intent',
      badge: claim_verifier.is_satire_or_entertainment
        ? 'Satire/Parody'
        : claim_verifier.veracity_label,
      isAlert: !claim_verifier.is_satire_or_entertainment && claim_verifier.veracity_label === 'Refuted',
      icon: MessageSquare,
    },
  ];

  return (
    <div className="flex flex-col select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Fingerprint className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            Modality Inspectors
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          DEEP DIVE
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2 mb-6 overflow-x-auto">
        {tabs.map((t) => {
          const isActive = activeTab === t.id;
          const IconComp = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id as 'visual' | 'audio' | 'splice' | 'claim')}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-full text-xs font-semibold whitespace-nowrap transition-all cursor-pointer ${
                isActive
                  ? 'bg-accent-active font-bold'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
              }`}
            >
              <IconComp
                className={`w-4 h-4 ${isActive ? 'text-on-accent' : 'text-[var(--text-muted)]'}`}
              />
              <span>{t.label}</span>
              <span
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold ${
                  isActive
                    ? t.isAlert
                      ? 'bg-[var(--bg-surface)] text-[var(--accent-orange)]'
                      : 'bg-[var(--bg-surface)] text-[var(--text-primary)]'
                    : t.isAlert
                      ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
                      : 'bg-[var(--bg-pill)] text-[var(--text-secondary)]'
                }`}
              >
                {t.badge}
              </span>
            </button>
          );
        })}
      </div>

      <div className="flex-1">
        {activeTab === 'visual' && (
          <div className="space-y-6 animate-fade-in">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Detected Forgery Type
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono">
                  {visual_detector.forgery_type}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {modelActive ? 'Learned classifier + FFT/ELA' : 'FFT/ELA heuristics'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  AI Frame Score
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    visual_detector.visual_fake_score > 0.5
                      ? 'text-[var(--accent-orange)]'
                      : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {(visual_detector.visual_fake_score * 100).toFixed(1)}%
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {modelActive
                    ? `${visual_detector.model_id ?? 'HF model'} · ${inspections.length} frames`
                    : `Heuristic only · ${inspections.length} frames`}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Compression Differential
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono">
                  {visual_detector.compression_rate.toFixed(3)}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  Mean ELA re-save residue
                </span>
              </div>
            </div>

            {!modelActive && (
              <div className="flex items-start gap-2 p-3 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] text-[11px] text-[var(--text-secondary)] leading-relaxed">
                <AlertTriangle className="w-4 h-4 text-[var(--accent-orange)] shrink-0 mt-0.5" />
                <span>
                  This audit used frequency heuristics only
                  {visual_detector.model_error ? ` (${visual_detector.model_error})` : ''}. Install the
                  vision stack and re-run to add the per-frame learned classifier.
                </span>
              </div>
            )}

            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Analysed Keyframes ({frames.length} extracted · {flaggedIndices.size} flagged)
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">
                  {inspections.length > 0 ? 'Click a frame for its measurements' : 'Content lake frames'}
                </span>
              </div>

              {frames.length === 0 ? (
                <div className="p-5 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)] leading-relaxed">
                  No keyframes are cached for this audit, so there is nothing to inspect. Re-run the
                  verification to extract frames again.
                </div>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-3">
                  {frames.map((frameName, idx) => {
                    const frameUrl = `/lake/${video_id}/frames/${frameName}`;
                    const inspection = inspectionByName.get(frameName) ?? inspections[idx];
                    const isFlagged = flaggedIndices.has(inspection?.index ?? idx);
                    const score = inspection?.fake_probability ?? 0;

                    return (
                      <button
                        key={frameName}
                        onClick={() =>
                          setSelected({ url: frameUrl, index: inspection?.index ?? idx, inspection })
                        }
                        className="group relative rounded-xl overflow-hidden bg-[var(--bg-pill)] border border-[var(--border-subtle)] hover:border-[var(--accent-lime)] transition-all cursor-pointer aspect-video flex items-center justify-center text-left"
                      >
                        {brokenFrames[frameName] ? (
                          <span className="flex flex-col items-center gap-1 text-[var(--text-muted)]">
                            <ImageOff className="w-4 h-4" />
                            <span className="text-[10px] font-mono">unavailable</span>
                          </span>
                        ) : (
                          <img
                            src={frameUrl}
                            alt={`Frame #${idx}`}
                            loading="lazy"
                            className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-105"
                            onError={() =>
                              setBrokenFrames((prev) => ({ ...prev, [frameName]: true }))
                            }
                          />
                        )}
                        <div className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] font-mono text-white">
                          #{inspection?.index ?? idx}
                          {inspection?.timestamp_s != null
                            ? ` · ${inspection.timestamp_s.toFixed(0)}s`
                            : ''}
                        </div>
                        {inspection && (
                          <div
                            className={`absolute bottom-1.5 left-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${
                              isFlagged
                                ? 'bg-[var(--accent-danger)] text-white'
                                : 'bg-black/70 text-white'
                            }`}
                          >
                            {(score * 100).toFixed(0)}%
                          </div>
                        )}
                        {isFlagged && (
                          <div className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-[var(--accent-danger)] text-[10px] font-bold text-white uppercase tracking-wider">
                            Flagged
                          </div>
                        )}
                        <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                          <ZoomIn className="w-5 h-5 text-white" />
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'audio' && (
          <div className="space-y-6 animate-fade-in">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Voice Synthesis Status
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    audio_detector.voice_clone_label
                      ? 'text-[var(--accent-orange)]'
                      : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {audio_detector.voice_clone_label
                    ? 'Synthetic Voice Clone'
                    : 'Genuine Human Speech'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  STFT cutoff + spectral flux
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Identified Vocoder Type
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono truncate">
                  {audio_detector.vocoder_type || 'None'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  Neural synthesis architecture
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Spectral Anomaly Cutoff
                </span>
                <p className="text-lg font-bold text-[var(--accent-lime)] mt-1 font-mono">
                  {audio_detector.spectral_anomaly_freq_khz
                    ? `> ${audio_detector.spectral_anomaly_freq_khz} kHz`
                    : 'Natural Rolloff'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  STFT high-frequency attenuation
                </span>
              </div>
            </div>

            {Object.keys(audioMetrics).length > 0 && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  ['Cutoff score', audioMetrics.cutoff_score?.toFixed(2)],
                  ['Flux score', audioMetrics.flux_score?.toFixed(2)],
                  ['High-band energy', audioMetrics.upper_ratio?.toFixed(5)],
                  ['Silence', pct(audioMetrics.silence_ratio)],
                ].map(([label, value]) => (
                  <div
                    key={label}
                    className="p-3 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]"
                  >
                    <span className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
                      {label}
                    </span>
                    <p className="text-sm font-mono font-bold text-[var(--text-primary)] mt-1">
                      {value ?? '—'}
                    </p>
                  </div>
                ))}
              </div>
            )}

            {audio_detector.reasons && audio_detector.reasons.length > 0 && (
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-2">
                <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                  Detection notes
                </span>
                {audio_detector.reasons.map((reason, idx) => (
                  <p
                    key={idx}
                    className="text-[11px] text-[var(--text-secondary)] leading-relaxed"
                  >
                    {reason}
                  </p>
                ))}
              </div>
            )}

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Conditioned Audio & STFT Spectrogram
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">16 kHz conditioned audio</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-4">
                <div className="relative rounded-lg overflow-hidden bg-[var(--bg-card)] border border-[var(--border-subtle)] flex items-center justify-center max-h-48">
                  <img
                    src={`/lake/${video_id}/audio/mel_spectrogram.png`}
                    alt="STFT spectrogram"
                    className="w-full h-auto object-contain"
                    onError={(e) => {
                      (e.target as HTMLElement).style.display = 'none';
                    }}
                  />
                  <div className="absolute top-2 right-2 px-2.5 py-0.5 rounded-full bg-[var(--bg-pill)] text-[10px] font-mono text-[var(--accent-lime)] border border-[var(--border-subtle)]">
                    Log-power STFT · 1024-pt
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-2">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">Track:</span>
                  {(['full', 'vocals', 'background'] as const).map((t) => (
                    <button
                      key={t}
                      onClick={() => setAudioTrack(t)}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-mono transition-colors cursor-pointer ${
                        audioTrack === t
                          ? 'bg-[var(--accent-lime)] text-black font-bold'
                          : 'bg-[var(--bg-card)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-[var(--border-subtle)]'
                      }`}
                    >
                      {t === 'full' ? 'Full Mix' : t === 'vocals' ? 'Separated Vocals' : 'Separated Background'}
                    </button>
                  ))}
                </div>
                <div className="pt-1">
                  <audio
                    key={audioTrack}
                    controls
                    className="w-full h-9 rounded-lg opacity-90"
                    src={
                      audioTrack === 'vocals'
                        ? `/lake/${video_id}/audio/vocals.wav`
                        : audioTrack === 'background'
                        ? `/lake/${video_id}/audio/background.wav`
                        : `/lake/${video_id}/audio/speech_conditioned_16k.wav`
                    }
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'splice' && (
          <div className="space-y-6 animate-fade-in">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Splice Cuts Detected
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    splice_detector.ssim_drop_flag
                      ? 'text-[var(--accent-orange)]'
                      : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {splice_detector.ssim_drop_flag ? 'Hidden Cuts Flagged' : 'Continuous Sequence'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {splice_detector.cut_timestamps_seconds.length} SSIM frame-to-frame drops
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  A/V Synchronization Offset
                </span>
                <p className="text-lg font-bold text-[var(--accent-orange)] mt-1 font-mono">
                  {splice_detector.sync_measurable === false
                    ? 'not sampled'
                    : `${splice_detector.sync_offset_ms} ms`}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {splice_detector.sync_measurable === false
                    ? 'Frames too sparse across this duration'
                    : 'Acoustic envelope to visual motion'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Desynchronization Severity
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono">
                  {(splice_detector.sync_error_rate * 100).toFixed(1)}%
                </p>
                <span className="text-xs text-[var(--text-muted)]">Cross-modal correlation loss</span>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Cut Timeline
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">
                  SSIM threshold &lt; 0.65
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] max-h-40 overflow-y-auto">
                {splice_detector.cut_timestamps_seconds.length === 0 ? (
                  <p className="text-[11px] text-[var(--text-muted)]">
                    No frame-to-frame SSIM drop crossed the cut threshold.
                  </p>
                ) : (
                  <div className="grid grid-cols-3 sm:grid-cols-5 gap-1.5">
                    {splice_detector.cut_timestamps_seconds.map((seconds) => (
                      <span
                        key={seconds}
                        className="px-2 py-1 rounded bg-[var(--bg-card)] border border-[var(--border-subtle)] text-[11px] font-mono text-[var(--accent-orange)]"
                      >
                        {seconds.toFixed(1)}s
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] flex justify-center">
                <video
                  controls
                  className="rounded-lg max-h-72 w-auto border border-[var(--border-subtle)] shadow-lg"
                  src={`/lake/${video_id}/raw_video.mp4`}
                />
              </div>
            </div>
          </div>
        )}

        {activeTab === 'claim' && (
          <div className="space-y-6 animate-fade-in">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Content Genre
                </span>
                <p className="text-lg font-bold mt-1 font-mono text-[var(--accent-cyan)] capitalize truncate">
                  {claim_verifier.content_type?.replace(/_/g, ' ') || 'Factual Claim'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {claim_verifier.is_satire_or_entertainment ? 'Satire / Entertainment' : 'Factual claim'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Claim Veracity Status
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    claim_verifier.veracity_label === 'Refuted'
                      ? 'text-[var(--accent-danger)]'
                      : claim_verifier.veracity_label === 'Supported'
                        ? 'text-[var(--accent-lime)]'
                        : 'text-[var(--accent-orange)]'
                  }`}
                >
                  {claim_verifier.veracity_label}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {claim_verifier.is_satire_or_entertainment ? 'Authentic performance' : 'Narrative correlation'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Claim Verification Confidence
                </span>
                <p className="text-lg font-bold text-[var(--accent-lime)] mt-1 font-mono">
                  {(claim_verifier.claim_confidence * 100).toFixed(1)}%
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  1.0 = Verified True, 0.0 = Refuted False
                </span>
              </div>
            </div>

            {claim_verifier.content_summary && (
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-2">
                <span className="text-xs font-semibold text-[var(--accent-cyan)] uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[var(--accent-cyan)]" />
                  Video Narrative & Content Overview
                </span>
                <p className="text-sm text-[var(--text-primary)] leading-relaxed font-sans">
                  {claim_verifier.content_summary}
                </p>
              </div>
            )}

            {claim_verifier.reasoning_trace && (
              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-2">
                <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
                  Forensic Reasoning Trace
                </span>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed font-mono whitespace-pre-wrap">
                  {claim_verifier.reasoning_trace}
                </p>
              </div>
            )}

            {(() => {
              const cleanedEvidence = (claim_verifier.retrieved_evidence || []).filter(
                (snippet) =>
                  Boolean(snippet) &&
                  !snippet.toLowerCase().includes("evidence snippet") &&
                  !(snippet.startsWith("<") && snippet.endsWith(">"))
              );
              if (cleanedEvidence.length === 0) return null;
              return (
                <div className="space-y-2">
                  <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                    Retrieved Fact-Checking Evidence & Registry Sources
                  </span>
                  <div className="space-y-2">
                    {cleanedEvidence.map((snippet, idx) => (
                      <div
                        key={idx}
                        className="p-3.5 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] text-xs text-[var(--text-secondary)] flex items-start gap-2"
                      >
                        <CheckCircle2 className="w-4 h-4 text-[var(--accent-lime)] mt-0.5 shrink-0" />
                        <span>{snippet}</span>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}
          </div>
        )}
      </div>

      {selected && (
        <div
          onClick={() => setSelected(null)}
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md cursor-pointer animate-fade-in"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl max-h-[90vh] overflow-y-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-2xl cursor-default"
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="space-y-2">
                <div className="flex items-center gap-1.5 pb-1">
                  <button
                    onClick={() => setShowMask(false)}
                    className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition-colors cursor-pointer ${
                      !showMask
                        ? 'bg-[var(--accent-lime)] text-black font-bold'
                        : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    Original Frame
                  </button>
                  <button
                    onClick={() => setShowMask(true)}
                    className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition-colors cursor-pointer ${
                      showMask
                        ? 'bg-[var(--accent-orange)] text-white font-bold'
                        : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    Spatial Manipulation Mask
                  </button>
                </div>
                {showMask ? (
                  <div className="relative rounded-lg overflow-hidden bg-black/60 flex items-center justify-center min-h-[220px]">
                    <img
                      src={`/lake/${video_id}/masks/mask_f${String(selected.index).padStart(3, '0')}.png`}
                      alt={`Manipulation Mask #${selected.index}`}
                      className="w-full h-auto rounded-lg object-contain"
                      onError={(e) => {
                        (e.target as HTMLImageElement).src = selected.url;
                      }}
                    />
                    <div className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-black/75 text-[10px] font-mono text-amber-300">
                      Spatial ELA Residue Heatmap
                    </div>
                  </div>
                ) : (
                  <img
                    src={selected.url}
                    alt={`Keyframe #${selected.index}`}
                    className="w-full h-auto rounded-lg object-contain bg-black/40"
                  />
                )}
              </div>
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h4 className="text-sm font-bold text-[var(--text-primary)]">
                    Frame #{selected.index}
                    {selected.inspection?.timestamp_s != null
                      ? ` · ${selected.inspection.timestamp_s.toFixed(1)}s`
                      : ''}
                  </h4>
                  <span
                    className={`text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-full bg-[var(--bg-pill)] ${verdictTone(selected.inspection?.verdict)}`}
                  >
                    {selected.inspection?.verdict ?? 'no verdict'}
                  </span>
                </div>

                {selected.inspection ? (
                  <>
                    <div className="grid grid-cols-2 gap-2">
                      {[
                        [
                          'Learned model',
                          selected.inspection.model_fake_probability != null
                            ? `${(selected.inspection.model_fake_probability * 100).toFixed(1)}%`
                            : 'not run',
                        ],
                        ['Heuristic', selected.inspection.heuristic_score?.toFixed(3) ?? '—'],
                        ['FFT anomaly', selected.inspection.fft_anomaly?.toFixed(3) ?? '—'],
                        ['ELA', selected.inspection.ela_score?.toFixed(3) ?? '—'],
                        [
                          'HF energy ratio',
                          selected.inspection.high_frequency_ratio?.toFixed(4) ?? '—',
                        ],
                        ['Blockiness', selected.inspection.blockiness?.toFixed(3) ?? '—'],
                        [
                          'Chroma smooth',
                          selected.inspection.chroma_smoothness?.toFixed(3) ?? '—',
                        ],
                        [
                          'Noise uniformity',
                          selected.inspection.noise_uniformity?.toFixed(3) ?? '—',
                        ],
                      ].map(([label, value]) => (
                        <div
                          key={label}
                          className="p-2.5 rounded-lg bg-[var(--bg-pill)] border border-[var(--border-subtle)]"
                        >
                          <span className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
                            {label}
                          </span>
                          <p className="text-xs font-mono font-bold text-[var(--text-primary)] mt-0.5">
                            {value}
                          </p>
                        </div>
                      ))}
                    </div>

                    <div className="p-3 rounded-lg bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-1.5">
                      <span className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-semibold flex items-center gap-1.5">
                        <Cpu className="w-3 h-3" /> Detector reasoning
                      </span>
                      {(selected.inspection.reasons ?? []).map((reason, idx) => (
                        <p
                          key={idx}
                          className="text-[11px] text-[var(--text-secondary)] leading-relaxed"
                        >
                          {reason}
                        </p>
                      ))}
                    </div>

                    <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)]">
                      <span>Combined frame score</span>
                      <span className="font-bold text-[var(--text-primary)]">
                        {(selected.inspection.fake_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                  </>
                ) : (
                  <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                    This audit predates per-frame metrics. Re-run the verification to record each
                    frame&apos;s measurements and decision.
                  </p>
                )}
              </div>
            </div>
            <p className="text-center text-xs text-[var(--text-muted)] py-2">
              Click outside the panel to close
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
