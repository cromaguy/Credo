import React, { useEffect, useState } from 'react';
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
} from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';

interface ForensicInspectorsProps {
  scorecard: TrustScoreCard;
}

export const ForensicInspectors: React.FC<ForensicInspectorsProps> = ({ scorecard }) => {
  const [activeTab, setActiveTab] = useState<'visual' | 'audio' | 'splice' | 'claim'>('visual');
  const [selectedFrame, setSelectedFrame] = useState<string | null>(null);
  const [frames, setFrames] = useState<string[]>([]);
  const [brokenFrames, setBrokenFrames] = useState<Record<string, boolean>>({});

  const { detector_breakdown, video_id } = scorecard;
  const { visual_detector, audio_detector, splice_detector, claim_verifier } = detector_breakdown;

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

  const tabs = [
    {
      id: 'visual',
      label: 'Visual Forgeries',
      badge: `${(visual_detector.visual_fake_score * 100).toFixed(0)}% Fake`,
      isAlert: visual_detector.visual_fake_score > 0.5,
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
      badge: splice_detector.sync_measurable === false ? 'Sparse Sampling' : `${splice_detector.sync_offset_ms}ms Lag`,
      isAlert: splice_detector.ssim_drop_flag || splice_detector.sync_error_rate > 0.4,
      icon: Scissors,
    },
    {
      id: 'claim',
      label: 'Claim & Intent',
      badge: claim_verifier.veracity_label,
      isAlert: claim_verifier.veracity_label === 'Refuted',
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
              onClick={() => setActiveTab(t.id as any)}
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
                <span className="text-xs text-[var(--text-muted)]">Radial FFT 2D deconvolution grid</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Synthesis Probability
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    visual_detector.visual_fake_score > 0.5 ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {(visual_detector.visual_fake_score * 100).toFixed(1)}%
                </p>
                <span className="text-xs text-[var(--text-muted)]">Error Level Analysis (ELA q=90)</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Compression Differential
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono">
                  {visual_detector.compression_rate.toFixed(3)}
                </p>
                <span className="text-xs text-[var(--text-muted)]">Foreground/Background variance</span>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Analyzed Keyframes ({frames.length} extracted ·{' '}
                  {visual_detector.suspicious_frame_indices.length} flagged)
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">
                  {frames.length > 10 ? `showing first 10 · ` : ''}Content Lake Frames
                </span>
              </div>

              {frames.length === 0 ? (
                <div className="p-5 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)] leading-relaxed">
                  No keyframes are cached for this audit, so there is nothing to inspect. Re-run the
                  verification to extract frames again.
                </div>
              ) : (
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                {frames.slice(0, 10).map((frameName, idx) => {
                  const frameUrl = `/lake/${video_id}/frames/${frameName}`;
                  const isFlagged = visual_detector.suspicious_frame_indices.includes(idx);

                  return (
                    <div
                      key={frameName}
                      onClick={() => setSelectedFrame(frameUrl)}
                      className="group relative rounded-xl overflow-hidden bg-[var(--bg-pill)] border border-[var(--border-subtle)] hover:border-[var(--accent-lime)] transition-all cursor-pointer aspect-video flex items-center justify-center"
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
                        #{idx}
                      </div>
                      {isFlagged && (
                        <div className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-[var(--accent-danger)] text-[10px] font-bold text-white uppercase tracking-wider">
                          Flagged
                        </div>
                      )}
                      <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                        <ZoomIn className="w-5 h-5 text-white" />
                      </div>
                    </div>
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
                    audio_detector.voice_clone_label ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {audio_detector.voice_clone_label ? 'Synthetic Voice Clone' : 'Genuine Human Speech'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">Spectral Flux dynamic analysis</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Identified Vocoder Type
                </span>
                <p className="text-lg font-bold text-[var(--text-primary)] mt-1 font-mono truncate">
                  {audio_detector.vocoder_type || 'None'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">Neural synthesis architecture</span>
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
                <span className="text-xs text-[var(--text-muted)]">STFT high-frequency attenuation</span>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Conditioned Mel-Spectrogram & Audio Stream
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">16kHz Demucs Isolate</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-4">
                <div className="relative rounded-lg overflow-hidden bg-[var(--bg-card)] border border-[var(--border-subtle)] flex items-center justify-center max-h-48">
                  <img
                    src={`/lake/${video_id}/audio/mel_spectrogram.png`}
                    alt="Mel Spectrogram"
                    className="w-full h-auto object-contain"
                    onError={(e) => {
                      (e.target as HTMLElement).style.display = 'none';
                    }}
                  />
                  <div className="absolute top-2 right-2 px-2.5 py-0.5 rounded-full bg-[var(--bg-pill)] text-[10px] font-mono text-[var(--accent-lime)] border border-[var(--border-subtle)]">
                    STFT Mel-Scale (80 bins)
                  </div>
                </div>

                <div className="pt-1">
                  <audio
                    controls
                    className="w-full h-9 rounded-lg opacity-90"
                    src={`/lake/${video_id}/audio/speech_conditioned_16k.wav`}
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
                    splice_detector.ssim_drop_flag ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {splice_detector.ssim_drop_flag ? 'Hidden Cuts Flagged' : 'Continuous Sequence'}
                </p>
                <span className="text-xs text-[var(--text-muted)]">SSIM frame-to-frame drop metric</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  A/V Synchronization Offset
                </span>
                <p className="text-lg font-bold text-[var(--accent-orange)] mt-1 font-mono">
                  {splice_detector.sync_measurable === false ? 'not sampled' : `${splice_detector.sync_offset_ms} ms`}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {splice_detector.sync_measurable === false
                    ? 'Frames too sparse across this duration'
                    : 'Acoustic envelope to lip motion'}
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
                  Video Preview & Timeline Cut Markers
                </h4>
                {splice_detector.cut_timestamps_seconds.length > 0 && (
                  <span className="text-xs text-[var(--accent-orange)] font-mono">
                    Cuts at: {splice_detector.cut_timestamps_seconds.map((s) => `${s.toFixed(1)}s`).join(', ')}
                  </span>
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
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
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
                <span className="text-xs text-[var(--text-muted)]">Fact-checking registry cross-reference</span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Claim Verification Confidence
                </span>
                <p className="text-lg font-bold text-[var(--accent-lime)] mt-1 font-mono">
                  {(claim_verifier.claim_confidence * 100).toFixed(1)}%
                </p>
                <span className="text-xs text-[var(--text-muted)]">1.0 = Verified True, 0.0 = Refuted False</span>
              </div>
            </div>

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

            {claim_verifier.retrieved_evidence.length > 0 && (
              <div className="space-y-2">
                <span className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                  Retrieved Fact-Checking Evidence & Registry Sources
                </span>
                <div className="space-y-2">
                  {claim_verifier.retrieved_evidence.map((snippet, idx) => (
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
            )}
          </div>
        )}
      </div>

      {selectedFrame && (
        <div
          onClick={() => setSelectedFrame(null)}
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md cursor-pointer animate-fade-in"
        >
          <div className="max-w-4xl max-h-[90vh] overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 shadow-2xl">
            <img src={selectedFrame} alt="Keyframe Zoom" className="w-full h-auto max-h-[80vh] object-contain" />
            <p className="text-center text-xs text-[var(--text-muted)] py-2">Click anywhere to close</p>
          </div>
        </div>
      )}
    </div>
  );
};
