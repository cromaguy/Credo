import React from 'react';
import { RefreshCw } from 'lucide-react';

interface SubheaderProps {
  title?: string;
  devTitle?: string;
  onRefresh?: () => void;
  developerMode: boolean;
}

export const Subheader: React.FC<SubheaderProps> = ({
  title = 'VERIFICATION',
  devTitle = 'FORENSIC AUDIT',
  onRefresh,
  developerMode,
}) => {
  return (
    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 py-2 select-none">
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight font-display uppercase text-[var(--text-primary)]">
          {developerMode ? devTitle : title}
        </h1>
      </div>

      {onRefresh && (
        <button
          onClick={onRefresh}
          title="Reset to new verification"
          aria-label="Reset"
          className="w-9 h-9 rounded-full flex items-center justify-center bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer self-end sm:self-auto"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );
};
