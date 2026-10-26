import React from 'react';
import { Layers } from 'lucide-react';

interface ShapWaterfallProps {
  attributions: Record<string, number>;
}

export const ShapWaterfall: React.FC<ShapWaterfallProps> = ({ attributions }) => {
  const entries = Object.entries(attributions || {});

  if (entries.length === 0) {
    return null;
  }

  const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v)), 0.1);

  const formatFeatureName = (key: string) => {
    switch (key) {
      case 'audio_voice_cloning':
        return 'Audio & Voice Synthesis';
      case 'visual_artifacts':
        return 'Visual FFT & Pixel Artifacts';
      case 'temporal_cut_or_desync':
        return 'Temporal Splice & A/V Desync';
      case 'claim_context_mismatch':
        return 'Claim & Historical Mismatch';
      default:
        return key.replace(/_/g, ' ');
    }
  };

  return (
    <div className="bento-card p-6 space-y-4 select-none">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-[var(--border-subtle)]">
        <div>
          <h3 className="text-sm font-semibold text-[var(--text-primary)] tracking-tight flex items-center gap-2">
            <Layers className="w-4 h-4 text-[var(--accent-lime)]" />
            Explainable Meta-Learning (SHAP Feature Contributions)
          </h3>
          <p className="text-xs text-[var(--text-muted)] mt-0.5">
            Positive impacts push toward manipulated; negative values corroborate authenticity.
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-[var(--accent-lime)]" />
            <span className="text-[var(--text-muted)]">Authentic (-SHAP)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-[var(--accent-orange)]" />
            <span className="text-[var(--text-muted)]">Manipulated (+SHAP)</span>
          </div>
        </div>
      </div>

      <div className="space-y-3.5 pt-2">
        {entries.map(([key, val]) => {
          const isPositive = val > 0;
          const absPct = Math.min(100, Math.round((Math.abs(val) / maxAbs) * 50));

          return (
            <div key={key} className="space-y-1">
              <div className="flex justify-between text-xs font-medium">
                <span className="text-[var(--text-primary)]">{formatFeatureName(key)}</span>
                <span
                  className={`font-mono text-[11px] font-bold ${
                    isPositive ? 'text-[var(--accent-orange)]' : 'text-[var(--accent-lime)]'
                  }`}
                >
                  {isPositive ? `+${val.toFixed(3)}` : val.toFixed(3)}
                </span>
              </div>

              <div className="h-2 w-full rounded-full bg-[var(--bg-pill)] flex relative overflow-hidden">
                <div className="absolute inset-y-0 left-1/2 w-[1px] bg-[var(--border-subtle)] z-10" />

                <div className="w-1/2 flex justify-end">
                  {!isPositive && (
                    <div
                      className="h-full rounded-l-full bg-[var(--accent-lime)] transition-all duration-300"
                      style={{ width: `${absPct * 2}%` }}
                    />
                  )}
                </div>

                <div className="w-1/2 flex justify-start">
                  {isPositive && (
                    <div
                      className="h-full rounded-r-full bg-[var(--accent-orange)] transition-all duration-300"
                      style={{ width: `${absPct * 2}%` }}
                    />
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
