import React from 'react';
import { Eye, ArrowUp, ArrowDown, Activity } from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';

interface VisualRealismCardProps {
  scorecard: TrustScoreCard | null;
  developerMode: boolean;
}

export const VisualRealismCard: React.FC<VisualRealismCardProps> = ({
  scorecard,
  developerMode,
}) => {
  const hasData = scorecard !== null;
  const visualDetector = scorecard?.detector_breakdown?.visual_detector;
  const visualScore = visualDetector?.visual_fake_score ?? 0;
  const naturalRate = Math.max(0, Math.min(100, Math.round((1 - visualScore) * 100 * 10) / 10));
  const anomalyRate = Math.max(0, Math.min(100, Math.round(visualScore * 100 * 10) / 10));
  const forgeryType = visualDetector?.forgery_type || (hasData ? 'Natural Capture' : 'None');
  const isAnomalous = visualScore > 0.45;
  const modelActive = (visualDetector?.mode ?? 'heuristic') === 'hybrid_model';

  const limeY1 = Math.max(20, Math.min(80, 80 - (naturalRate * 0.5)));
  const limeY2 = Math.max(15, Math.min(85, limeY1 - 25));
  const limeY3 = Math.max(25, Math.min(90, limeY1 + 10));

  const orangeY1 = Math.max(15, Math.min(85, 85 - (anomalyRate * 0.6)));
  const orangeY2 = Math.max(10, Math.min(90, orangeY1 - (isAnomalous ? 35 : 10)));
  const orangeY3 = Math.max(20, Math.min(85, orangeY1 + 15));

  const limePath = `M 0 ${limeY1} Q 60 ${limeY2}, 120 ${limeY1} T 240 ${limeY3} T 300 ${limeY2}`;
  const orangePath = `M 0 ${orangeY1} Q 50 ${orangeY2}, 140 ${orangeY1} T 230 ${orangeY3} T 300 ${orangeY1}`;

  return (
    <div className="flex flex-col justify-between flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Eye className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            {developerMode ? 'GAN & ELA Spectrum' : 'Visual Realism'}
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {developerMode ? 'SPECTRAL' : 'VISUAL'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-5">
        <div>
          <div className="flex items-center gap-1.5 text-xs text-[var(--accent-lime)] font-semibold mb-1">
            <ArrowUp className="w-3.5 h-3.5 fill-current" />
            <span className="text-3xl font-extrabold text-[var(--text-primary)] font-display">
              {hasData ? `${naturalRate}%` : '--'}
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            {hasData ? (developerMode ? 'Organic Pixel Density' : 'Natural Footage') : 'Awaiting Video'}
          </p>
        </div>

        <div>
          <div className="flex items-center gap-1.5 text-xs text-[var(--accent-orange)] font-semibold mb-1">
            <ArrowDown className="w-3.5 h-3.5 fill-current" />
            <span className="text-3xl font-extrabold text-[var(--text-primary)] font-display">
              {hasData ? `${anomalyRate}%` : '--'}
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            {hasData ? (developerMode ? `Laplacian Error (${forgeryType})` : 'AI Artifacts') : 'No Anomalies'}
          </p>
        </div>
      </div>

      <div className="relative h-28 w-full mt-6">
        <svg
          viewBox="0 0 300 100"
          preserveAspectRatio="none"
          className="w-full h-full overflow-visible"
        >
          <line x1="0" y1="25" x2="300" y2="25" stroke="var(--border-subtle)" strokeDasharray="3 3" />
          <line x1="0" y1="50" x2="300" y2="50" stroke="var(--border-subtle)" strokeDasharray="3 3" />
          <line x1="0" y1="75" x2="300" y2="75" stroke="var(--border-subtle)" strokeDasharray="3 3" />

          {!hasData ? (
            <line
              x1="0"
              y1="50"
              x2="300"
              y2="50"
              stroke="var(--border-subtle)"
              strokeWidth="2"
              strokeDasharray="6 6"
              className="opacity-50"
            />
          ) : (
            <>
              <path
                d={orangePath}
                fill="none"
                stroke="var(--accent-orange)"
                strokeWidth={isAnomalous ? '3' : '1.5'}
                strokeOpacity={isAnomalous ? '1' : '0.4'}
                strokeLinecap="round"
                className="transition-all duration-300"
              />

              <path
                d={limePath}
                fill="none"
                stroke="var(--accent-lime)"
                strokeWidth="2.5"
                strokeLinecap="round"
                className="transition-all duration-300"
              />
            </>
          )}
        </svg>

        <div className="absolute top-2 right-2 flex items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
          <Activity className={`w-3 h-3 ${hasData ? 'text-[var(--accent-lime)]' : 'text-[var(--text-muted)]'}`} />
          <span>
            {hasData
              ? `Radial FFT: ${forgeryType} · ${modelActive ? 'HF model' : 'heuristic only'}`
              : 'Standby'}
          </span>
        </div>
      </div>
    </div>
  );
};
