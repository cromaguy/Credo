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
    <div className="flex flex-col flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <Layers className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            SHAP Feature Contributions
          </h3>
        </div>

        <div className="flex items-center gap-3 text-[10px] font-mono">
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

      <div className="space-y-4">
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
