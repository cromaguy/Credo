import React from 'react';
import { Loader2, Maximize2, X } from 'lucide-react';
import type { JobProgress } from '../../types/credo';

interface ScanDockProps {
  sourceUrl: string;
  progress: JobProgress;
  developerMode: boolean;
  onRestore: () => void;
  onCancel: () => void;
}

export const ScanDock: React.FC<ScanDockProps> = ({
  sourceUrl,
  progress,
  developerMode,
  onRestore,
  onCancel,
}) => {
  const percent = Math.max(0, Math.min(100, Math.round(progress.percent || 0)));

  return (
    <div className="fixed bottom-6 right-6 z-[55] w-72 animate-dock-in select-none">
      <div className="rounded-2xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl shadow-2xl overflow-hidden">
        <button
          onClick={onRestore}
          title="Return to the running scan"
          className="w-full text-left px-4 pt-3.5 pb-3 hover:bg-[var(--bg-pill)] transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-2.5">
            <Loader2 className="w-4 h-4 text-[var(--accent-lime)] animate-spin shrink-0" />
            <span className="text-xs font-bold font-display text-[var(--text-primary)] truncate">
              Scan running · {percent}%
            </span>
            <Maximize2 className="w-3.5 h-3.5 text-[var(--text-muted)] ml-auto shrink-0" />
          </div>
          <p className="text-[11px] text-[var(--text-secondary)] mt-1 truncate">
            {progress.message}
          </p>
          <p className="text-[10px] font-mono text-[var(--text-muted)] mt-0.5 truncate">
            {sourceUrl}
          </p>
        </button>

        <div className="h-1 bg-[var(--bg-pill)]">
          <div
            className="h-full bg-[var(--accent-lime)] transition-all duration-500 ease-out"
            style={{ width: `${percent}%` }}
          />
        </div>

        <div className="flex items-center justify-between gap-2 px-4 py-2">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] truncate">
            {developerMode ? progress.stage : 'Verifying'}
          </span>
          <button
            onClick={onCancel}
            title="Cancel this scan"
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer shrink-0"
          >
            <X className="w-3 h-3 stroke-[2.5]" />
            <span>Cancel</span>
          </button>
        </div>
      </div>
    </div>
  );
};
