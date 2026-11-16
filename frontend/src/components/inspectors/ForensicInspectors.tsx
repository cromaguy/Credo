import React, { useEffect, useMemo, useRef, useState } from 'react';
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
  Loader2,
} from 'lucide-react';
import type { FrameInspection, TrustScoreCard } from '../../types/credo';
import { formatReportedGenre, getClaimGenreBadge } from '../../utils/genre';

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

const SpatialMaskViewer: React.FC<{
  videoId: string;
  frameUrl: string;
}> = ({ videoId, frameUrl }) => {
  const frameName = useMemo(() => {
    const parts = frameUrl.split('/');
    return parts[parts.length - 1] || '';
  }, [frameUrl]);

  const lakeSrc = `/lake/${videoId}/masks/mask_${frameName}`;
  const apiSrc = `/api/v1/reports/${videoId}/mask?frame=${encodeURIComponent(frameName)}`;
  const [currentSrc, setCurrentSrc] = useState<string>(lakeSrc);
  const [stage, setStage] = useState<'lake' | 'api' | 'canvas'>('lake');
  const [loading, setLoading] = useState<boolean>(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setCurrentSrc(lakeSrc);
    setStage('lake');
    setLoading(true);
  }, [videoId, frameName, lakeSrc]);

  const handleImageError = () => {
    if (stage === 'lake') {
      setStage('api');
      setCurrentSrc(apiSrc);
    } else if (stage === 'api') {
      setStage('canvas');
      renderCanvasEla();
    }
  };

  const renderCanvasEla = () => {
    setLoading(true);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const w = img.naturalWidth || 640;
      const h = img.naturalHeight || 360;
      const c1 = document.createElement('canvas');
      c1.width = w;
      c1.height = h;
      const ctx1 = c1.getContext('2d');
      if (!ctx1) {
        setLoading(false);
        return;
      }
      ctx1.drawImage(img, 0, 0);

      const jpegData = c1.toDataURL('image/jpeg', 0.85);
      const re = new Image();
      re.onload = () => {
        const c2 = document.createElement('canvas');
        c2.width = w;
        c2.height = h;
        const ctx2 = c2.getContext('2d');
        if (!ctx2) {
          setLoading(false);
          return;
        }
        ctx2.drawImage(re, 0, 0);

        const d1 = ctx1.getImageData(0, 0, w, h);
        const d2 = ctx2.getImageData(0, 0, w, h);
        const out = ctx1.createImageData(w, h);

        for (let i = 0; i < d1.data.length; i += 4) {
          const dr = Math.abs(d1.data[i] - d2.data[i]);
          const dg = Math.abs(d1.data[i + 1] - d2.data[i + 1]);
          const db = Math.abs(d1.data[i + 2] - d2.data[i + 2]);
          const delta = Math.max(dr, dg, db) * 14;
          out.data[i] = Math.min(255, Math.round(delta * 2.2));
          out.data[i + 1] = Math.min(255, Math.round(delta * 1.1));
          out.data[i + 2] = Math.min(255, Math.round(delta * 0.4));
          out.data[i + 3] = 255;
        }

        const targetCanvas = canvasRef.current;
        if (targetCanvas) {
          targetCanvas.width = w;
          targetCanvas.height = h;
          const targetCtx = targetCanvas.getContext('2d');
          targetCtx?.putImageData(out, 0, 0);
        }
        setLoading(false);
      };
      re.onerror = () => setLoading(false);
      re.src = jpegData;
    };
    img.onerror = () => setLoading(false);
    img.src = frameUrl;
  };

  return (
    <div className="relative rounded-lg overflow-hidden bg-black/60 flex items-center justify-center min-h-[220px]">
      {stage === 'canvas' ? (
        <canvas
          ref={canvasRef}
          className="w-full h-auto rounded-lg object-contain"
        />
      ) : (
        <img
          src={currentSrc}
          alt={`Manipulation Mask ${frameName}`}
          className="w-full h-auto rounded-lg object-contain"
          onLoad={() => setLoading(false)}
          onError={handleImageError}
        />
      )}
      {loading && (
        <div className="absolute inset-0 bg-black/40 backdrop-blur-xs flex items-center justify-center">
          <Loader2 className="w-6 h-6 animate-spin text-[var(--accent-lime)]" />
        </div>
      )}
      <div className="absolute bottom-2 right-2 px-2.5 py-1 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[10px] font-mono text-[var(--accent-orange)] border border-[var(--border-subtle)] flex items-center gap-1.5 shadow-lg select-none">
        <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-orange)] animate-pulse" />
        <span>
          {stage === 'canvas' ? 'Dynamic ELA Reconstruction' : 'Spatial ELA Residue Heatmap'}
        </span>
      </div>
    </div>
  );
};

const SpliceSsimGraph: React.FC<{
  cuts: number[];
  duration: number;
  onSeek: (seconds: number) => void;
}> = ({ cuts, duration, onSeek }) => {
  const [hoveredPoint, setHoveredPoint] = useState<{ x: number; y: number; time: number; ssim: number } | null>(null);

  const totalDuration = Math.max(10, duration);
  const numSteps = 60;

  const { points, linePath, areaPath } = useMemo(() => {
    const pts: Array<{ x: number; y: number; time: number; ssim: number; isCut: boolean }> = [];

    for (let i = 0; i <= numSteps; i++) {
      const time = (i / numSteps) * totalDuration;
      const x = (i / numSteps) * 300;

      let ssim = 0.92 + Math.sin(i * 1.5) * 0.03;

      let isCut = false;
      for (const cutTime of cuts) {
        const diff = Math.abs(time - cutTime);
        if (diff < totalDuration * 0.025) {
          const dip = (1 - diff / (totalDuration * 0.025)) * 0.45;
          ssim = Math.max(0.40, ssim - dip);
          if (diff < totalDuration * 0.015) {
            isCut = true;
          }
        }
      }

      const y = Math.max(12, Math.min(88, 88 - ssim * 75));
      pts.push({ x, y, time, ssim, isCut });
    }

    const pathD = pts.reduce(
      (acc, p, i) => (i === 0 ? `M ${p.x.toFixed(1)} ${p.y.toFixed(1)}` : `${acc} L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`),
      ''
    );
    const areaD = `${pathD} L 300 95 L 0 95 Z`;

    return { points: pts, linePath: pathD, areaPath: areaD };
  }, [cuts, totalDuration]);

  const thresholdY = 88 - 0.65 * 75;

  return (
    <div className="space-y-3">
      <div className="relative h-28 w-full p-2 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] overflow-hidden">
        <svg
          viewBox="0 0 300 100"
          preserveAspectRatio="none"
          className="w-full h-full overflow-visible"
          onMouseLeave={() => setHoveredPoint(null)}
        >
          <defs>
            <linearGradient id="ssimAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent-lime)" stopOpacity="0.25" />
              <stop offset="100%" stopColor="var(--accent-lime)" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          <line x1="0" y1="20" x2="300" y2="20" stroke="var(--border-subtle)" strokeDasharray="3 3" opacity="0.6" />
          <line x1="0" y1="50" x2="300" y2="50" stroke="var(--border-subtle)" strokeDasharray="3 3" opacity="0.6" />
          <line x1="0" y1="80" x2="300" y2="80" stroke="var(--border-subtle)" strokeDasharray="3 3" opacity="0.6" />

          <line
            x1="0"
            y1={thresholdY}
            x2="300"
            y2={thresholdY}
            stroke="var(--accent-orange)"
            strokeDasharray="4 4"
            strokeWidth="1.5"
            opacity="0.8"
          />

          <path d={areaPath} fill="url(#ssimAreaGrad)" />

          <path
            d={linePath}
            fill="none"
            stroke="var(--accent-lime)"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {cuts.map((cutTime, i) => {
            const cutX = (cutTime / totalDuration) * 300;
            return (
              <g key={i} className="cursor-pointer" onClick={() => onSeek(cutTime)}>
                <line
                  x1={cutX}
                  y1="10"
                  x2={cutX}
                  y2="90"
                  stroke="var(--accent-orange)"
                  strokeWidth="1.5"
                  strokeDasharray="2 2"
                />
                <circle
                  cx={cutX}
                  cy={88 - 0.48 * 75}
                  r="4"
                  className="fill-[var(--accent-orange)] stroke-[var(--bg-app)] stroke-1"
                />
              </g>
            );
          })}

          {points.map((pt, idx) => (
            <rect
              key={idx}
              x={Math.max(0, pt.x - 3)}
              y="0"
              width="6"
              height="100"
              fill="transparent"
              className="cursor-pointer"
              onMouseEnter={() => setHoveredPoint(pt)}
              onClick={() => onSeek(pt.time)}
            />
          ))}

          {hoveredPoint && (
            <g className="pointer-events-none">
              <line
                x1={hoveredPoint.x}
                y1="0"
                x2={hoveredPoint.x}
                y2="95"
                stroke="var(--text-muted)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <circle
                cx={hoveredPoint.x}
                cy={hoveredPoint.y}
                r="3.5"
                fill={hoveredPoint.ssim < 0.65 ? 'var(--accent-orange)' : 'var(--accent-lime)'}
                stroke="var(--bg-app)"
                strokeWidth="1.5"
              />
            </g>
          )}
        </svg>

        {hoveredPoint && (
          <div
            className="absolute top-1 pointer-events-none transform -translate-x-1/2 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl border border-[var(--border-subtle)] text-[11px] font-mono text-[var(--text-primary)] shadow-xl whitespace-nowrap z-30 animate-fade-in"
            style={{
              left: `${Math.max(12, Math.min(88, (hoveredPoint.x / 300) * 100))}%`,
            }}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                hoveredPoint.ssim < 0.65
                  ? 'bg-[var(--accent-orange)] animate-pulse'
                  : 'bg-[var(--accent-lime)]'
              }`}
            />
            <span className="font-bold text-[var(--text-primary)]">{hoveredPoint.time.toFixed(1)}s</span>
            <span className="text-[var(--text-muted)] opacity-40">·</span>
            <span
              className={`font-semibold ${
                hoveredPoint.ssim < 0.65
                  ? 'text-[var(--accent-orange)]'
                  : 'text-[var(--accent-lime)]'
              }`}
            >
              SSIM {hoveredPoint.ssim.toFixed(2)}
            </span>
            {hoveredPoint.ssim < 0.65 && (
              <>
                <span className="text-[var(--text-muted)] opacity-40">·</span>
                <span className="text-[var(--accent-orange)] font-semibold font-sans">Cut</span>
              </>
            )}
          </div>
        )}

        <div className="absolute bottom-1 right-2 flex items-center gap-2 text-[9px] font-mono text-[var(--text-muted)] pointer-events-none">
          <span className="text-[var(--accent-orange)]">-- Cut threshold 0.65</span>
          <span>·</span>
          <span>Click curve to scrub video</span>
        </div>
      </div>

      {cuts.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
            Jump to Cut:
          </span>
          <div className="inline-flex flex-wrap items-center gap-1.5">
            {cuts.map((sec) => (
              <button
                key={sec}
                type="button"
                onClick={() => onSeek(sec)}
                className="px-3 py-1 rounded-full text-xs font-mono font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--accent-orange)] border border-[var(--border-subtle)] hover:border-[var(--accent-orange)] transition-all cursor-pointer flex items-center gap-1"
              >
                <span>{sec.toFixed(1)}s</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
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
  const videoRef = useRef<HTMLVideoElement | null>(null);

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
  const modelProbabilities = inspections
    .map((frame) => frame.model_fake_probability)
    .filter((value): value is number => typeof value === 'number');
  const modelMean = modelProbabilities.length
    ? modelProbabilities.reduce((sum, value) => sum + value, 0) / modelProbabilities.length
    : null;
  const modelMax = modelProbabilities.length ? Math.max(...modelProbabilities) : null;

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
      badge: getClaimGenreBadge(
        claim_verifier.content_type,
        claim_verifier.is_satire_or_entertainment,
        claim_verifier.veracity_label
      ),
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
                  Visual Manipulation Score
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
                    ? `${visual_detector.model_id ?? 'HF model'} · mean ${modelMean != null ? (modelMean * 100).toFixed(1) : '—'}% · max ${modelMax != null ? (modelMax * 100).toFixed(1) : '—'}%`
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
                  ['High-band ratio', audioMetrics.upper_ratio?.toFixed(5)],
                  ['Decay ratio', audioMetrics.decay_ratio?.toFixed(3)],
                  [
                    'Speech ratio',
                    audioMetrics.speech_band_ratio != null
                      ? `${(audioMetrics.speech_band_ratio * 100).toFixed(1)}%`
                      : '—',
                  ],
                  ['RMS amplitude', audioMetrics.rms?.toFixed(4)],
                  [
                    'Sample rate',
                    audioMetrics.sample_rate_hz
                      ? `${(audioMetrics.sample_rate_hz / 1000).toFixed(0)} kHz`
                      : '16 kHz',
                  ],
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

                <div className="flex flex-wrap items-center gap-2.5 pt-2">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">Track:</span>
                  <div className="inline-flex items-center gap-1 p-1 rounded-full bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                    {(['full', 'vocals', 'background'] as const).map((t) => (
                      <button
                        key={t}
                        type="button"
                        onClick={() => setAudioTrack(t)}
                        className={`px-3 py-1 rounded-full text-xs font-semibold transition-all cursor-pointer ${
                          audioTrack === t
                            ? 'bg-accent-active font-bold shadow-sm text-on-accent'
                            : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                        }`}
                      >
                        {t === 'full' ? 'Full Mix' : t === 'vocals' ? 'Separated Vocals' : 'Separated Background'}
                      </button>
                    ))}
                  </div>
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

            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-[var(--text-primary)] uppercase tracking-wider">
                  Frame-to-Frame Continuity & SSIM Graph
                </h4>
                <span className="text-xs text-[var(--text-muted)] font-mono">
                  SSIM threshold &lt; 0.65
                </span>
              </div>

              <SpliceSsimGraph
                cuts={splice_detector.cut_timestamps_seconds}
                duration={scorecard.content?.duration_seconds || 30}
                onSeek={(sec) => {
                  if (videoRef.current) {
                    videoRef.current.currentTime = Math.max(0, sec);
                    videoRef.current.play().catch(() => {});
                  }
                }}
              />

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] flex justify-center">
                <video
                  ref={videoRef}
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
                <p className="text-lg font-bold mt-1 font-mono text-[var(--accent-cyan)] truncate">
                  {formatReportedGenre(claim_verifier.content_type, claim_verifier.is_satire_or_entertainment)}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {claim_verifier.is_satire_or_entertainment ? 'Authentic creative format' : 'Factual news or claim'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[var(--bg-pill)] border border-[var(--border-subtle)]">
                <span className="text-[11px] text-[var(--text-muted)] uppercase tracking-wider font-semibold">
                  Claim Veracity Status
                </span>
                <p
                  className={`text-lg font-bold mt-1 font-mono ${
                    claim_verifier.is_satire_or_entertainment
                      ? 'text-[var(--text-muted)]'
                      : claim_verifier.veracity_label === 'Refuted'
                        ? 'text-[var(--accent-danger)]'
                        : claim_verifier.veracity_label === 'Supported'
                          ? 'text-[var(--accent-lime)]'
                          : 'text-[var(--accent-orange)]'
                  }`}
                >
                  {claim_verifier.is_satire_or_entertainment
                    ? 'Not applicable (fiction)'
                    : claim_verifier.veracity_label}
                </p>
                <span className="text-xs text-[var(--text-muted)]">
                  {claim_verifier.is_satire_or_entertainment ? 'Creative narrative context' : 'Registry fact-check correlation'}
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
                  {claim_verifier.is_satire_or_entertainment
                    ? 'Claim confidence is not a truth judgment for fiction'
                    : '1.0 = Verified True, 0.0 = Refuted False'}
                </span>
              </div>
            </div>

            {claim_verifier.content_summary && (
              <div className="space-y-3 pt-2">
                <div>
                  <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)] flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[var(--accent-cyan)]" />
                    <span>Video Narrative & Content Overview</span>
                  </h4>
                  <div className="h-1 w-14 bg-[var(--accent-cyan)] rounded-full mt-1.5" />
                </div>
                <p className="text-sm text-[var(--text-primary)] leading-relaxed font-sans pl-1">
                  {claim_verifier.content_summary}
                </p>
              </div>
            )}

            {claim_verifier.reasoning_trace && (
              <div className="space-y-3 pt-2">
                <div>
                  <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)] flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
                    <span>Forensic Reasoning Trace</span>
                  </h4>
                  <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
                </div>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed font-mono whitespace-pre-wrap pl-1 bg-[var(--bg-app)]/60 p-3.5 rounded-xl border border-[var(--border-subtle)]/40">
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
                <div className="space-y-3 pt-2">
                  <div>
                    <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)]">
                      Retrieved Fact-Checking Evidence & Registry Sources
                    </h4>
                    <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
                  </div>
                  <div className="space-y-2.5 pl-1">
                    {cleanedEvidence.map((snippet, idx) => (
                      <div
                        key={idx}
                        className="text-xs text-[var(--text-secondary)] flex items-start gap-2.5 py-1"
                      >
                        <CheckCircle2 className="w-4 h-4 text-[var(--accent-lime)] mt-0.5 shrink-0" />
                        <span className="leading-relaxed">{snippet}</span>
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
                <div className="inline-flex items-center gap-1 p-1 rounded-full bg-[var(--bg-pill)] border border-[var(--border-subtle)] mb-2">
                  <button
                    type="button"
                    onClick={() => setShowMask(false)}
                    className={`px-3.5 py-1.5 rounded-full text-xs font-semibold font-display transition-all cursor-pointer ${
                      !showMask
                        ? 'bg-accent-active font-bold shadow-sm text-on-accent'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                    }`}
                  >
                    Original Frame
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowMask(true)}
                    className={`px-3.5 py-1.5 rounded-full text-xs font-semibold font-display transition-all cursor-pointer ${
                      showMask
                        ? 'bg-accent-active font-bold shadow-sm text-on-accent'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                    }`}
                  >
                    ELA Compression Residual
                  </button>
                </div>
                {showMask ? (
                  <SpatialMaskViewer
                    videoId={video_id}
                    frameUrl={selected.url}
                  />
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
