import React, { useEffect, useRef } from 'react';
import {
  ArrowDownCircle,
  CheckCircle2,
  ChevronRight,
  RotateCw,
  Sparkles,
  X,
  AlertCircle,
} from 'lucide-react';
import type { BatchProgress } from '../../types/credo';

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
  batchProgress?: BatchProgress | null;
  hasActiveScan?: boolean;
  isSettingsOpen?: boolean;
  isUpdatesTabActive?: boolean;
  onOpenUpdates: () => void;
  onDismiss: () => void;
}

export const UpdateNotificationDock: React.FC<UpdateNotificationDockProps> = ({
  updatesCount,
  items,
  batchProgress,
  hasActiveScan = false,
  isSettingsOpen = false,
  isUpdatesTabActive = false,
  onOpenUpdates,
  onDismiss,
}) => {
  const dismissTimerRef = useRef<number | null>(null);

  const isInProgress = batchProgress?.status === 'in_progress';
  const isCompleted = batchProgress?.status === 'completed';
  const isError = batchProgress?.status === 'error';
  const isUserInUpdatesScreen = isSettingsOpen && isUpdatesTabActive;

  // Auto-dismiss after few seconds on completion if user is outside updates screen
  useEffect(() => {
    if (isCompleted && !isUserInUpdatesScreen) {
      dismissTimerRef.current = window.setTimeout(() => {
        onDismiss();
      }, 3800);
    }

    return () => {
      if (dismissTimerRef.current) {
        window.clearTimeout(dismissTimerRef.current);
        dismissTimerRef.current = null;
      }
    };
  }, [isCompleted, isUserInUpdatesScreen, onDismiss]);

  // If there are no updates and nothing running or completed, don't show
  if (updatesCount <= 0 && !isInProgress && !isCompleted && !isError) {
    return null;
  }

  const namesSummary = items
    .slice(0, 3)
    .map((it) => it.name.split(' ')[0])
    .join(', ');
  const remainder = updatesCount > 3 ? ` +${updatesCount - 3} more` : '';

  return (
    <div
      className={`fixed ${
        hasActiveScan ? 'bottom-36' : 'bottom-6'
      } right-6 z-[54] w-84 animate-dock-in select-none transition-all duration-300`}
    >
      <div className="rounded-2xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl shadow-2xl border border-[var(--border-subtle)] overflow-hidden">
        <div className="p-4">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0 flex-1">
              {isInProgress ? (
                <RotateCw className="w-5 h-5 text-[var(--accent-lime)] animate-spin shrink-0" />
              ) : isCompleted ? (
                <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
              ) : isError ? (
                <AlertCircle className="w-5 h-5 text-amber-400 shrink-0" />
              ) : (
                <ArrowDownCircle className="w-5 h-5 text-[var(--accent-lime)] shrink-0" />
              )}

              <div className="min-w-0 flex-1">
                <span className="text-xs font-bold font-display text-[var(--text-primary)] block truncate">
                  {isInProgress
                    ? `Updating (${batchProgress?.current_step || 1}/${batchProgress?.total_steps || 1})`
                    : isCompleted
                      ? 'All Updates Completed'
                      : isError
                        ? 'Update Issue Detected'
                        : updatesCount === 1
                          ? '1 Component Update'
                          : `${updatesCount} Component Updates`}
                </span>

                <p className="text-[11px] text-[var(--text-secondary)] mt-0.5 truncate">
                  {isInProgress
                    ? batchProgress?.message || batchProgress?.active_name || 'Installing component...'
                    : isCompleted
                      ? 'All components are verified and up to date.'
                      : isError
                        ? `${batchProgress?.failed_items?.length || 1} component(s) need review.`
                        : `${namesSummary}${remainder}`}
                </p>

                {isInProgress && (
                  <div className="w-full bg-[var(--bg-app)]/80 h-1.5 rounded-full overflow-hidden mt-2.5">
                    <div
                      className="bg-[var(--accent-lime)] h-full transition-all duration-300 rounded-full"
                      style={{ width: `${Math.max(5, batchProgress?.overall_percent || 0)}%` }}
                    />
                  </div>
                )}

                {isCompleted && (
                  <div className="w-full bg-[var(--bg-app)]/80 h-1.5 rounded-full overflow-hidden mt-2.5">
                    <div className="bg-emerald-400 h-full w-full rounded-full transition-all duration-500" />
                  </div>
                )}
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

        <div className="flex items-center justify-between gap-2 px-4 py-2 bg-[var(--bg-app)]/50 border-t border-[var(--border-subtle)]/50">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1.5">
            {isInProgress ? (
              <span>{batchProgress?.overall_percent || 0}% overall</span>
            ) : isCompleted ? (
              <span className="text-emerald-400 font-semibold flex items-center gap-1">
                <CheckCircle2 className="w-3 h-3" />
                <span>Success</span>
              </span>
            ) : isError ? (
              <span className="text-amber-400 font-semibold">Action needed</span>
            ) : (
              <>
                <Sparkles className="w-2.5 h-2.5 text-[var(--accent-lime)]" />
                <span>Ready to apply</span>
              </>
            )}
          </span>

          <button
            type="button"
            onClick={onOpenUpdates}
            className="flex items-center gap-1 px-3 py-1 rounded-full text-[10px] font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-opacity cursor-pointer shrink-0"
          >
            <span>{isInProgress ? 'View Queue' : 'View Updates'}</span>
            <ChevronRight className="w-3 h-3 stroke-[2.5]" />
          </button>
        </div>
      </div>
    </div>
  );
};
