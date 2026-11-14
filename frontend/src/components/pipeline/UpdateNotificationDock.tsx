import React from 'react';
import { ArrowDownCircle, ChevronRight, Sparkles, X } from 'lucide-react';

interface UpdateItemSummary {
  id: string;
  name: string;
  category_label?: string;
  current_version?: string | null;
  latest_version?: string | null;
}

interface UpdateNotificationDockProps {
  updatesCount: number;
  items: UpdateItemSummary[];
  hasActiveScan?: boolean;
  onOpenUpdates: () => void;
  onDismiss: () => void;
}

export const UpdateNotificationDock: React.FC<UpdateNotificationDockProps> = ({
  updatesCount,
  items,
  hasActiveScan = false,
  onOpenUpdates,
  onDismiss,
}) => {
  if (updatesCount <= 0) return null;

  const namesSummary = items
    .slice(0, 3)
    .map((it) => it.name.split(' ')[0])
    .join(', ');
  const remainder = updatesCount > 3 ? ` +${updatesCount - 3} more` : '';

  return (
    <div
      className={`fixed ${
        hasActiveScan ? 'bottom-36' : 'bottom-6'
      } right-6 z-[54] w-80 animate-dock-in select-none transition-all duration-300`}
    >
      <div className="rounded-2xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl shadow-2xl border border-[var(--border-subtle)] overflow-hidden">
        <div className="p-4">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <ArrowDownCircle className="w-5 h-5 text-[var(--accent-lime)] shrink-0" />
              <div className="min-w-0">
                <span className="text-xs font-bold font-display text-[var(--text-primary)] block truncate">
                  {updatesCount === 1 ? '1 Component Update' : `${updatesCount} Component Updates`}
                </span>
                <p className="text-[11px] text-[var(--text-secondary)] mt-0.5 truncate">
                  {namesSummary}
                  {remainder}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss update notification"
              title="Dismiss"
              className="w-7 h-7 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5 stroke-[2]" />
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 px-4 py-2.5 bg-[var(--bg-app)]/50">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1">
            <Sparkles className="w-2.5 h-2.5 text-[var(--accent-lime)]" />
            <span>Ready to apply</span>
          </span>
          <button
            type="button"
            onClick={onOpenUpdates}
            className="flex items-center gap-1 px-3 py-1 rounded-full text-[10px] font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-opacity cursor-pointer shrink-0"
          >
            <span>View Updates</span>
            <ChevronRight className="w-3 h-3 stroke-[2.5]" />
          </button>
        </div>
      </div>
    </div>
  );
};
