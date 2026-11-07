import React, { useEffect, useRef, useState } from 'react';
import { ShieldAlert, ShieldCheck, AlertTriangle } from 'lucide-react';
import type { CredibilityVerdict, TrustScoreCard } from '../../types/credo';

interface ReportRevealProps {
  scorecard: TrustScoreCard;
  stage: 'verdict' | 'score';
}

const VERDICTS: Record<
  CredibilityVerdict,
  { word: string; line: string; icon: typeof ShieldCheck; color: string; bg: string }
> = {
  CREDIBLE: {
    word: 'CREDIBLE',
    line: 'Likely authentic — no synthetic manipulation found.',
    icon: ShieldCheck,
    color: 'var(--accent-lime)',
    bg: 'var(--accent-lime-bg)',
  },
  SUSPICIOUS: {
    word: 'SUSPICIOUS',
    line: 'Anomalies found — review the evidence before sharing.',
    icon: AlertTriangle,
    color: 'var(--accent-orange)',
    bg: 'var(--accent-orange-bg)',
  },
  HIGH_RISK_MANIPULATED: {
    word: 'MANIPULATED',
    line: 'Synthetic or deepfaked media detected.',
    icon: ShieldAlert,
    color: 'var(--accent-danger)',
    bg: 'var(--accent-danger-bg)',
  },
};

const RADIUS = 82;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;
const COUNT_MS = 1300;

export const ReportReveal: React.FC<ReportRevealProps> = ({ scorecard, stage }) => {
  const target = Math.round(scorecard.credibility_score * 100);
  const [displayed, setDisplayed] = useState(0);
  const frameRef = useRef<number | null>(null);

  useEffect(() => {
    if (stage !== 'score') return;

    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / COUNT_MS);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplayed(Math.round(target * eased));
      if (progress < 1) frameRef.current = requestAnimationFrame(tick);
    };

    frameRef.current = requestAnimationFrame(tick);
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    };
  }, [stage, target]);

  const meta = VERDICTS[scorecard.verdict] ?? VERDICTS.SUSPICIOUS;
  const VerdictIcon = meta.icon;

  if (stage === 'verdict') {
    return (
      <div className="flex flex-col items-center text-center gap-4 animate-fade-up">
        <span className="text-[10px] font-mono uppercase tracking-[0.35em] text-[var(--text-muted)]">
          Credo Verdict
        </span>
        <div
          className="inline-flex items-center gap-3 px-6 py-3.5 rounded-2xl"
          style={{ backgroundColor: meta.bg }}
        >
          <VerdictIcon className="w-8 h-8 shrink-0" style={{ color: meta.color }} />
          <h2
            className="text-3xl sm:text-4xl font-extrabold font-display tracking-tight leading-none"
            style={{ color: meta.color }}
          >
            {meta.word}
          </h2>
        </div>
        <p className="text-xs text-[var(--text-muted)] max-w-sm leading-relaxed">{meta.line}</p>
      </div>
    );
  }

  const offset = CIRCUMFERENCE - (displayed / 100) * CIRCUMFERENCE;

  return (
    <div key="score" className="flex flex-col items-center text-center gap-5 animate-fade-up">
      <div className="relative flex items-center justify-center">
        <svg className="w-52 h-52 -rotate-90">
          <circle
            cx="104"
            cy="104"
            r={RADIUS}
            fill="transparent"
            stroke="var(--border-subtle)"
            strokeWidth="8"
          />
          <circle
            cx="104"
            cy="104"
            r={RADIUS}
            fill="transparent"
            stroke={meta.color}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={CIRCUMFERENCE}
            strokeDashoffset={offset}
          />
        </svg>
        <div className="absolute flex flex-col items-center">
          <span className="text-6xl font-extrabold font-display text-[var(--text-primary)] tabular-nums leading-none">
            {displayed}
            <span className="text-2xl align-top">%</span>
          </span>
          <span className="text-[10px] font-mono uppercase tracking-[0.3em] text-[var(--text-muted)] mt-2">
            Credibility
          </span>
        </div>
      </div>
      <p className="text-[11px] font-mono text-[var(--text-muted)]">
        Assembling forensic evidence…
      </p>
    </div>
  );
};
