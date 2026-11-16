import React, { useMemo, useState } from 'react';
import { Eye, ArrowUp, ArrowDown, Activity } from 'lucide-react';
import type { TrustScoreCard } from '../../types/credo';
import { WidgetFrame } from './WidgetFrame';

interface VisualRealismCardProps {
  scorecard: TrustScoreCard | null;
  developerMode: boolean;
}

export const VisualRealismCard: React.FC<VisualRealismCardProps> = ({
  scorecard,
  developerMode,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const hasData = scorecard !== null;
  const visualDetector = scorecard?.detector_breakdown?.visual_detector;
  const visualScore = visualDetector?.visual_fake_score ?? 0;
  const naturalRate = Math.max(0, Math.min(100, Math.round((1 - visualScore) * 100 * 10) / 10));
  const anomalyRate = Math.max(0, Math.min(100, Math.round(visualScore * 100 * 10) / 10));
  const forgeryType = visualDetector?.forgery_type || (hasData ? 'Natural Capture' : 'None');
  const isAnomalous = visualScore > 0.45;
  const modelActive = (visualDetector?.mode ?? 'heuristic') === 'hybrid_model';

  const inspections = useMemo(
    () => visualDetector?.frame_inspections ?? [],
    [visualDetector?.frame_inspections]
  );

  const { points, linePath, areaPath, flaggedDots } = useMemo(() => {
    if (inspections.length === 0) {
      const y1 = Math.max(20, Math.min(80, 80 - naturalRate * 0.5));
      const y2 = Math.max(15, Math.min(85, y1 - 25));
      const y3 = Math.max(25, Math.min(90, y1 + 10));
      return {
        points: [],
        linePath: `M 0 ${y1} Q 60 ${y2}, 120 ${y1} T 240 ${y3} T 300 ${y2}`,
        areaPath: '',
        flaggedDots: [],
      };
    }

    const n = inspections.length;
    const pts = inspections.map((insp, i) => {
      const x = (i / Math.max(1, n - 1)) * 300;
      const y = Math.max(10, Math.min(90, 90 - (1 - insp.fake_probability) * 75));
      const anomY = Math.max(10, Math.min(90, 90 - insp.fake_probability * 75));
      return { x, y, anomY, insp };
    });

    const pathD = pts.reduce(
      (acc, p, i) => (i === 0 ? `M ${p.x.toFixed(1)} ${p.y.toFixed(1)}` : `${acc} L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`),
      ''
    );

    const areaD = `${pathD} L 300 95 L 0 95 Z`;

    const flagged = pts.filter((p) => p.insp.fake_probability >= 0.5);

    return { points: pts, linePath: pathD, areaPath: areaD, flaggedDots: flagged };
  }, [inspections, naturalRate]);

  const activeHover = hoveredIdx !== null && points[hoveredIdx] ? points[hoveredIdx] : null;

  return (
    <WidgetFrame
      icon={<Eye />}
      title={developerMode ? 'GAN & ELA Spectrum' : 'Visual Realism'}
      meta={developerMode ? 'SPECTRAL' : 'VISUAL'}
    >
      <div className="flex flex-col justify-between flex-1">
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
              {hasData ? (developerMode ? `Laplacian Error (${forgeryType})` : 'Visual Anomalies') : 'No Anomalies'}
            </p>
          </div>
        </div>

        <div className="mt-6">
          <div className="relative h-28 w-full">
            <svg
              viewBox="0 0 300 100"
              preserveAspectRatio="none"
              className="w-full h-full overflow-visible"
              onMouseLeave={() => setHoveredIdx(null)}
            >
              <defs>
                <linearGradient id="visualGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--accent-lime)" stopOpacity="0.30" />
                  <stop offset="100%" stopColor="var(--accent-lime)" stopOpacity="0.0" />
                </linearGradient>
                <linearGradient id="visualLineGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="var(--accent-lime)" />
                  <stop offset="100%" stopColor={isAnomalous ? 'var(--accent-orange)' : 'var(--accent-lime)'} />
                </linearGradient>
              </defs>

              {!hasData ? (
                <line
                  x1="0"
                  y1="50"
                  x2="300"
                  y2="50"
                  stroke="var(--text-muted)"
                  strokeWidth="2"
                  strokeDasharray="6 6"
                  className="opacity-35"
                />
              ) : (
                <>
                  {areaPath && (
                    <path d={areaPath} fill="url(#visualGrad)" className="transition-all duration-300" />
                  )}

                  <path
                    d={linePath}
                    fill="none"
                    stroke="url(#visualLineGrad)"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="transition-all duration-300"
                  />

                  {points.map((pt, idx) => (
                    <rect
                      key={idx}
                      x={Math.max(0, pt.x - 5)}
                      y="0"
                      width="10"
                      height="100"
                      fill="transparent"
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredIdx(idx)}
                    />
                  ))}

                  {activeHover && (
                    <line
                      x1={activeHover.x}
                      y1="0"
                      x2={activeHover.x}
                      y2="95"
                      stroke="var(--text-muted)"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                    />
                  )}
                </>
              )}
            </svg>

            <div className="absolute inset-0 pointer-events-none">
              {flaggedDots.map((pt, i) => (
                <span
                  key={`${pt.insp.index}-${i}`}
                  className="absolute w-2 h-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[var(--accent-orange)] animate-pulse"
                  style={{
                    left: `${(pt.x / 300) * 100}%`,
                    top: `${pt.y}%`,
                  }}
                />
              ))}
              {activeHover && (
                <span
                  className="absolute w-2.5 h-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full"
                  style={{
                    left: `${(activeHover.x / 300) * 100}%`,
                    top: `${activeHover.y}%`,
                    backgroundColor:
                      activeHover.insp.fake_probability >= 0.5
                        ? 'var(--accent-orange)'
                        : 'var(--accent-lime)',
                  }}
                />
              )}
            </div>

            {activeHover && (
              <div
                className="absolute top-1 pointer-events-none transform -translate-x-1/2 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[11px] font-mono text-[var(--text-primary)] shadow-xl whitespace-nowrap z-30 animate-fade-in"
                style={{
                  left: `${Math.max(12, Math.min(88, (activeHover.x / 300) * 100))}%`,
                }}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    activeHover.insp.fake_probability >= 0.5
                      ? 'bg-[var(--accent-orange)] animate-pulse'
                      : 'bg-[var(--accent-lime)]'
                  }`}
                />
                <span className="font-bold text-[var(--text-primary)]">
                  #{activeHover.insp.index}
                </span>
                {activeHover.insp.timestamp_s != null && (
                  <span className="text-[var(--text-muted)] font-sans">
                    {activeHover.insp.timestamp_s.toFixed(1)}s
                  </span>
                )}
                <span className="text-[var(--text-muted)] opacity-40">·</span>
                <span
                  className={`font-semibold ${
                    activeHover.insp.fake_probability >= 0.5
                      ? 'text-[var(--accent-orange)]'
                      : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {(activeHover.insp.fake_probability * 100).toFixed(0)}% fake
                </span>
              </div>
            )}
          </div>

          <div className="mt-3 flex items-center justify-end gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
            <Activity className={`w-3 h-3 ${hasData ? 'text-[var(--accent-lime)]' : 'text-[var(--text-muted)]'}`} />
            <span>
              {hasData
                ? `Radial FFT: ${forgeryType} · ${inspections.length > 0 ? `${inspections.length} frames plotted` : modelActive ? 'HF model' : 'heuristic'}`
                : 'Standby'}
            </span>
          </div>
        </div>
      </div>
    </WidgetFrame>
  );
};
