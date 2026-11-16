import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Loader2,
  Clock,
  Sparkles,
  Layers,
  Cpu,
  Film,
  X,
} from 'lucide-react';
import type { JobProgress } from '../../types/credo';
import { PlatformBadge } from '../common/PlatformBadge';

interface PipelineTrackerProps {
  sourceUrl: string;
  progress: JobProgress;
  onCancel?: () => void;
  developerMode?: boolean;
  startedAt?: number;
}

export const PipelineTracker: React.FC<PipelineTrackerProps> = ({
  sourceUrl,
  progress,
  onCancel,
  developerMode = false,
  startedAt,
}) => {
  const [elapsedSeconds, setElapsedSeconds] = useState(() => {
    return startedAt ? Math.max(0, Math.floor((Date.now() - startedAt) / 1000)) : 0;
  });

  useEffect(() => {
    const updateElapsed = () => {
      if (startedAt) {
        setElapsedSeconds(Math.max(0, Math.floor((Date.now() - startedAt) / 1000)));
      } else {
        setElapsedSeconds((s) => s + 1);
      }
    };
    updateElapsed();
    const timer = setInterval(updateElapsed, 1000);
    return () => clearInterval(timer);
  }, [startedAt]);

  const formatTimer = (sec: number) => {
    const m = Math.floor(sec / 60)
      .toString()
      .padStart(2, '0');
    const s = (sec % 60).toString().padStart(2, '0');
    return `${m}:${s}`;
  };

  const stages = [
    {
      level: 0,
      title: developerMode ? 'Level 0: Multimodal Ingestion' : 'Ingestion & Video Stream Extraction',
      subtitle: developerMode
        ? 'Stream demuxing, metadata extraction & Content Lake persistence'
        : 'Downloading source stream, separating audio tracks and keyframes',
      icon: Film,
    },
    {
      level: 1,
      title: developerMode ? 'Level 1: Intelligent Preprocessing' : 'Audio Conditioning & Frame Decomposition',
      subtitle: developerMode
        ? '16kHz Demucs vocal isolation, STFT mel-spectrogram & ASR transcription'
        : 'Isolating clean vocals, generating spectrograms, and transcribing speech',
      icon: Sparkles,
    },
    {
      level: 2,
      title: developerMode ? 'Level 2: Parallel Quad Detectors' : 'Deep Forensic Anomaly Inspection',
      subtitle: developerMode
        ? 'Parallel execution: 2D Laplacian ELA, Neural Vocoder, SSIM Splice, Claim RAG'
        : 'Scanning for face swaps, cloned synthetic voices, hidden cuts, and claim veracity',
      icon: Cpu,
    },
    {
      level: 3,
      title: developerMode ? 'Level 3: Bayesian Meta-Learning' : 'Verdict Synthesis & Credibility Score',
      subtitle: developerMode
        ? 'XGBoost posterior credibility fusion & feature attribution vectors'
        : 'Synthesizing all detector signals into an explainable Trust Score Card',
      icon: Layers,
    },
  ];

  const radius = 86;
  const strokeWidth = 10;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (Math.max(5, Math.min(100, progress.percent)) / 100) * circumference;

  return (
    <div className="w-full min-h-[65vh] flex flex-col justify-center py-6 select-none animate-fade-in">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-16 items-center w-full">
        <div className="lg:col-span-5 flex flex-col items-center justify-center text-center space-y-6">
          <div className="relative flex items-center justify-center">
            <svg className="w-64 h-64 sm:w-72 sm:h-72 transform -rotate-90">
              <circle
                cx="50%"
                cy="50%"
                r={radius}
                className="stroke-[var(--border-subtle)]"
                strokeWidth={strokeWidth}
                fill="transparent"
              />
              <circle
                cx="50%"
                cy="50%"
                r={radius}
                stroke="var(--accent-lime)"
                strokeWidth={strokeWidth}
                fill="transparent"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                strokeLinecap="round"
                className="transition-all duration-500 ease-out"
              />
            </svg>

            <div className="absolute flex items-center justify-center">
              <span className="text-5xl sm:text-6xl font-extrabold font-display tracking-tight text-[var(--text-primary)]">
                {progress.percent}%
              </span>
            </div>
          </div>

          <div className="space-y-2 max-w-sm">
            <div className="flex items-center justify-center gap-2 text-xs text-[var(--text-secondary)]">
              <PlatformBadge urlOrPath={sourceUrl} size="sm" />
              <span className="font-mono truncate max-w-[240px] text-[var(--text-primary)] font-medium">
                {sourceUrl}
              </span>
            </div>

            <div className="flex items-center justify-center gap-2 text-xs font-mono text-[var(--text-muted)]">
              <Clock className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
              <span>{formatTimer(elapsedSeconds)} elapsed</span>
            </div>

            <p className="text-xs text-[var(--text-muted)] italic pt-1 leading-relaxed">
              "{progress.message || 'Executing verification pipeline...'}"
            </p>

            {onCancel && (
              <div className="pt-3">
                <button
                  type="button"
                  onClick={onCancel}
                  title="Cancel this scan"
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11px] font-bold uppercase tracking-wider bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer shadow-sm"
                >
                  <X className="w-3.5 h-3.5 stroke-[2.5]" />
                  <span>Cancel Scan</span>
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="lg:col-span-7 space-y-4">
          <div className="pb-2">
            <h3 className="text-sm font-bold font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Verification Pipeline Sequence
            </h3>
          </div>

          <div className="space-y-3">
            {stages.map((st) => {
              const isDone = progress.level > st.level;
              const isCurrent = progress.level === st.level;
              const Icon = st.icon;

              return (
                <div
                  key={st.level}
                  className={`flex items-start gap-4 p-4 rounded-2xl transition-all duration-200 ${
                    isCurrent
                      ? 'bg-[var(--bg-card)] border border-[var(--border-hover)] shadow-lg'
                      : isDone
                      ? 'bg-[var(--bg-app)] border border-[var(--border-subtle)] opacity-90'
                      : 'bg-transparent border border-transparent opacity-35'
                  }`}
                >
                  <div className="mt-0.5 shrink-0">
                    {isDone ? (
                      <CheckCircle2 className="w-5 h-5 text-[var(--accent-lime)] stroke-[2.5]" />
                    ) : isCurrent ? (
                      <Loader2 className="w-5 h-5 text-[var(--accent-lime)] animate-spin stroke-[2.5]" />
                    ) : (
                      <Icon className="w-5 h-5 text-[var(--text-muted)] stroke-[1.8]" />
                    )}
                  </div>

                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <h4
                        className={`text-sm font-bold font-display ${
                          isCurrent
                            ? 'text-[var(--text-primary)]'
                            : isDone
                            ? 'text-[var(--text-primary)]'
                            : 'text-[var(--text-muted)]'
                        }`}
                      >
                        {st.title}
                      </h4>
                      <span className="text-[11px] font-mono text-[var(--text-muted)] shrink-0">
                        {isDone ? 'Completed' : isCurrent ? 'Active' : 'Pending'}
                      </span>
                    </div>
                    <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">
                      {st.subtitle}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
