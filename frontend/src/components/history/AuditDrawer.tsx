import React, { useEffect, useState } from 'react';
import { X, Search, History, ArrowRight, Trash2, Loader2 } from 'lucide-react';
import type { ReportSummary } from '../../types/credo';
import { PlatformBadge } from '../common/PlatformBadge';

interface AuditDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  reports: ReportSummary[];
  onSelectReport: (videoId: string) => void;
  onDeleteReport?: (videoId: string) => Promise<void> | void;
  onClearHistory?: () => Promise<void> | void;
}

const DRAWER_EXIT_MS = 200;

export const AuditDrawer: React.FC<AuditDrawerProps> = ({
  isOpen,
  onClose,
  reports,
  onSelectReport,
  onDeleteReport,
  onClearHistory,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [isClearing, setIsClearing] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [isMounted, setIsMounted] = useState(isOpen);
  const [phase, setPhase] = useState<'in' | 'out'>('in');

  useEffect(() => {
    if (isOpen) {
      setIsMounted(true);
      setPhase('in');
      return;
    }

    setPhase('out');
    const timer = setTimeout(() => setIsMounted(false), DRAWER_EXIT_MS);
    return () => clearTimeout(timer);
  }, [isOpen]);

  if (!isMounted) return null;

  const entering = phase === 'in';

  const filtered = reports.filter((r) => {
    const q = searchQuery.toLowerCase();
    return (
      (r.video_id || '').toLowerCase().includes(q) ||
      (r.source_url || '').toLowerCase().includes(q) ||
      (r.verdict || '').toLowerCase().includes(q)
    );
  });

  const handleClearAll = async () => {
    if (!onClearHistory || isClearing) return;
    if (!window.confirm('Are you sure you want to delete all audit records and clear local cache?')) {
      return;
    }
    setIsClearing(true);
    try {
      await onClearHistory();
    } finally {
      setIsClearing(false);
    }
  };

  const handleDeleteItem = async (e: React.MouseEvent, videoId: string) => {
    e.stopPropagation();
    if (!onDeleteReport || deletingId) return;
    setDeletingId(videoId);
    try {
      await onDeleteReport(videoId);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <>
      <div
        className={`fixed inset-0 z-40 bg-black/10 select-none ${
          entering ? 'animate-scrim-in' : 'animate-scrim-out'
        }`}
        onClick={onClose}
      />

      <aside
        className={`fixed right-4 sm:right-6 top-5 bottom-5 w-80 sm:w-96 rounded-3xl bg-[var(--bg-app-acrylic)] backdrop-blur-xl shadow-2xl z-50 flex flex-col overflow-hidden select-none max-h-[calc(100vh-2.5rem)] will-change-transform ${
          entering ? 'animate-drawer-in' : 'animate-drawer-out'
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 pt-5">
          <div className="flex items-center gap-2.5">
            <History className="w-5 h-5 text-[var(--accent-lime)] stroke-[2.2]" />
            <h3 className="text-base font-bold text-[var(--text-primary)] font-display tracking-tight">
              Audit History
            </h3>
            {reports.length > 0 && (
              <span className="font-mono text-xs text-[var(--text-muted)]">
                ({reports.length})
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {reports.length > 0 && onClearHistory && (
              <button
                onClick={handleClearAll}
                disabled={isClearing}
                title="Clear all audit records"
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold bg-rose-500/15 hover:bg-rose-500/25 text-rose-400 transition-colors cursor-pointer"
              >
                {isClearing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5 stroke-[2]" />
                )}
                <span>Clear</span>
              </button>
            )}

            <button
              onClick={onClose}
              aria-label="Close history"
              className="w-8 h-8 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer ml-1"
            >
              <X className="w-4 h-4 stroke-[2]" />
            </button>
          </div>
        </div>

        <div className="px-5 pb-4 pt-3">
          <div className="relative flex items-center">
            <Search className="w-4 h-4 absolute left-3.5 text-[var(--text-muted)] stroke-[2]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by ID, URL or Verdict..."
              className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[var(--bg-surface)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5 bg-[var(--bg-surface)] rounded-t-[2rem]">
          {filtered.length === 0 ? (
            <div className="text-center py-16 text-[var(--text-muted)] text-xs space-y-1">
              <p className="font-semibold text-[var(--text-primary)]">No audit records in cache</p>
              <p className="text-[11px]">Analyzed videos will appear here automatically.</p>
            </div>
          ) : (
            filtered.map((item) => {
              const isCredible = item.verdict === 'CREDIBLE';
              const isSuspicious = item.verdict === 'SUSPICIOUS';
              const scorePct = Math.round(item.credibility_score * 100);
              const isDeletingThis = deletingId === item.video_id;

              return (
                <div
                  key={item.video_id}
                  onClick={() => {
                    onSelectReport(item.video_id);
                    onClose();
                  }}
                  className="p-3.5 rounded-2xl bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] flex items-center justify-between gap-3 cursor-pointer group transition-colors relative"
                >
                  <div className="overflow-hidden space-y-1 flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <PlatformBadge urlOrPath={item.source_url} platform={item.platform} size="sm" />
                      <span className="font-mono text-[10px] text-[var(--text-muted)] truncate">
                        {item.video_id}
                      </span>
                    </div>
                    <p className="text-xs text-[var(--text-secondary)] truncate">
                      {item.source_url}
                    </p>
                  </div>

                  <div className="text-right shrink-0 flex items-center gap-2">
                    <div>
                      <span
                        className={`text-xs font-bold font-display block ${
                          isCredible
                            ? 'text-[var(--accent-lime)]'
                            : isSuspicious
                            ? 'text-[var(--accent-orange)]'
                            : 'text-rose-500'
                        }`}
                      >
                        {scorePct}% Real
                      </span>
                      <span className="text-[10px] font-mono text-[var(--text-muted)]">
                        {new Date(item.generated_at).toLocaleDateString([], { month: 'short', day: 'numeric' })}
                      </span>
                    </div>

                    {onDeleteReport && (
                      <button
                        onClick={(e) => handleDeleteItem(e, item.video_id)}
                        disabled={isDeletingThis}
                        title="Delete audit report"
                        className="p-1.5 rounded-full text-[var(--text-muted)] hover:text-rose-400 hover:bg-rose-500/10 transition-colors cursor-pointer"
                      >
                        {isDeletingThis ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5 stroke-[1.8]" />
                        )}
                      </button>
                    )}

                    <ArrowRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] group-hover:translate-x-0.5 transition-all" />
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </>
  );
};
