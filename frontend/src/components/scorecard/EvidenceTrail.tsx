import React from 'react';
import { ShieldAlert, Eye, Volume2, Scissors, MessageSquare, CheckCircle } from 'lucide-react';
import type { EvidenceItem } from '../../types/credo';

interface EvidenceTrailProps {
  evidence: EvidenceItem[];
}

export const EvidenceTrail: React.FC<EvidenceTrailProps> = ({ evidence }) => {
  const getModalityIcon = (mod: string) => {
    switch (mod.toLowerCase()) {
      case 'visual':
        return <Eye className="w-4 h-4 text-[var(--accent-orange)]" />;
      case 'audio':
        return <Volume2 className="w-4 h-4 text-[var(--accent-lime)]" />;
      case 'temporal_splice':
        return <Scissors className="w-4 h-4 text-[var(--accent-danger)]" />;
      case 'text_claim':
        return <MessageSquare className="w-4 h-4 text-[var(--text-secondary)]" />;
      default:
        return <ShieldAlert className="w-4 h-4 text-[var(--accent-orange)]" />;
    }
  };

  const getModalityBadge = (mod: string) => {
    switch (mod.toLowerCase()) {
      case 'visual':
        return 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]';
      case 'audio':
        return 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]';
      case 'temporal_splice':
        return 'bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]';
      case 'text_claim':
        return 'bg-[var(--bg-pill)] text-[var(--text-secondary)]';
      default:
        return 'bg-[var(--bg-pill)] text-[var(--text-muted)]';
    }
  };

  return (
    <div className="flex flex-col flex-1 select-none">
      <div className="flex items-center justify-between gap-3 mb-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <ShieldAlert className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
          <h3 className="text-base font-bold font-display tracking-tight text-[var(--text-primary)] truncate">
            Forensic Evidence Trail
          </h3>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {evidence.length} {evidence.length === 1 ? 'ANOMALY' : 'ANOMALIES'}
        </span>
      </div>

      {evidence.length === 0 ? (
        <div className="p-6 rounded-2xl bg-[var(--bg-pill)] text-center flex flex-col items-center justify-center gap-2">
          <CheckCircle className="w-6 h-6 text-[var(--accent-lime)]" />
          <p className="text-sm text-[var(--text-primary)] font-semibold">No significant forensic anomalies detected.</p>
          <p className="text-xs text-[var(--text-muted)]">
            Pixel-level grids, vocoder rolloff, audio-video synchronization, and claim context match expected authentic baselines.
          </p>
        </div>
      ) : (
        <div className="space-y-3.5 max-h-72 overflow-y-auto pr-1">
          {evidence.map((item, idx) => (
            <div
              key={idx}
              className="p-3.5 rounded-2xl bg-[var(--bg-pill)] flex items-start gap-3 transition-colors"
            >
              <div className="mt-0.5 shrink-0">{getModalityIcon(item.modality)}</div>
              <div className="flex-1 space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold uppercase tracking-wider ${getModalityBadge(
                      item.modality
                    )}`}
                  >
                    {item.modality.replace('_', ' ')}
                  </span>
                  {item.timestamp_start_s !== undefined && item.timestamp_start_s !== null && (
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">
                      {item.timestamp_start_s.toFixed(1)}s
                      {item.timestamp_end_s != null ? ` – ${item.timestamp_end_s.toFixed(1)}s` : ''}
                    </span>
                  )}
                </div>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{item.description}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
