import React, { useEffect, useRef, useState } from 'react';
import { X, Search, History, ArrowRight, Trash2, Loader2, Inbox, RotateCw, ChevronDown } from 'lucide-react';
import type { ReportSummary, JobProgress } from '../../types/credo';
import { PlatformBadge } from '../common/PlatformBadge';

export interface ActiveScanInfo {
  sourceUrl: string;
  progress: JobProgress;
  startedAt?: number | null;
}

interface AuditDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  reports: ReportSummary[];
  isLoading?: boolean;
  onSelectReport: (videoId: string) => void;
  onRerunReport?: (videoId: string) => Promise<void> | void;
  onDeleteReport?: (videoId: string) => Promise<void> | void;
  onClearHistory?: () => Promise<void> | void;
  /** Bumped by the shell's search action so the search field takes focus. */
  focusSearchToken?: number;
  activeScan?: ActiveScanInfo | null;
  onRestoreActiveScan?: () => void;
  onCancelActiveScan?: () => void;
}

const DRAWER_EXIT_MS = 200;
const DAY_MS = 24 * 60 * 60 * 1000;

const DATE_RANGES = [
  { id: 'now', label: 'Last hour' },
  { id: 'today', label: 'Today' },
  { id: 'week', label: 'This week' },
  { id: 'all_time', label: 'All history' },
];

const SOURCES = [
  { id: 'all', label: 'All sources' },
  { id: 'youtube', label: 'YouTube' },
  { id: 'instagram', label: 'Instagram' },
  { id: 'tiktok', label: 'TikTok' },
  { id: 'x', label: 'X / Twitter' },
  { id: 'upload', label: 'Local files' },
];

const formatAuditStamp = (iso: string): string => {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  const time = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  if (Date.now() - date.getTime() < DAY_MS) return time;
  const sameYear = date.getFullYear() === new Date().getFullYear();
  return `${date.toLocaleDateString([], {
    month: 'short',
    day: 'numeric',
    year: sameYear ? undefined : 'numeric',
  })} · ${time}`;
};

const formatAuditFull = (iso: string): string => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString();
};

export const AuditDrawer: React.FC<AuditDrawerProps> = ({
  isOpen,
  onClose,
  reports,
  isLoading = false,
  onSelectReport,
  onRerunReport,
  onDeleteReport,
  onClearHistory,
  focusSearchToken = 0,
  activeScan = null,
  onRestoreActiveScan,
  onCancelActiveScan,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [dateRange, setDateRange] = useState('all_time');
  const [sourceFilter, setSourceFilter] = useState('all');
  const [openMenu, setOpenMenu] = useState<'date' | 'source' | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const [isClearing, setIsClearing] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [rerunningId, setRerunningId] = useState<string | null>(null);
  const [activeElapsedSec, setActiveElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!activeScan?.startedAt) {
      setActiveElapsedSec(0);
      return;
    }
    const update = () => {
      setActiveElapsedSec(Math.max(0, Math.floor((Date.now() - activeScan.startedAt!) / 1000)));
    };
    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, [activeScan?.startedAt]);

  const formatElapsed = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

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

  useEffect(() => {
    if (!isOpen || !focusSearchToken) return;
    const frame = requestAnimationFrame(() => searchRef.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, [isOpen, focusSearchToken]);

  if (!isMounted) return null;

  const entering = phase === 'in';

  const matchesSource = (item: ReportSummary) => {
    if (sourceFilter === 'all') return true;
    const isLocal = !(item.source_url || '').startsWith('http');
    if (sourceFilter === 'upload') return isLocal;
    return !isLocal && item.platform === sourceFilter;
  };

  const matchesDate = (item: ReportSummary) => {
    if (dateRange === 'all_time') return true;
    const generated = new Date(item.generated_at).getTime();
    if (Number.isNaN(generated)) return false;
    if (dateRange === 'today') {
      const startOfDay = new Date();
      startOfDay.setHours(0, 0, 0, 0);
      return generated >= startOfDay.getTime();
    }
    if (dateRange === 'now') return Date.now() - generated <= 60 * 60 * 1000;
    if (dateRange === 'week') return Date.now() - generated <= 7 * DAY_MS;
    return true;
  };

  const filtered = reports.filter((r) => {
    if (!matchesSource(r) || !matchesDate(r)) return false;
    const q = searchQuery.toLowerCase();
    return (
      (r.title || '').toLowerCase().includes(q) ||
      (r.video_id || '').toLowerCase().includes(q) ||
      (r.source_url || '').toLowerCase().includes(q) ||
      (r.verdict || '').toLowerCase().includes(q)
    );
  });

  const showActiveScan = Boolean(
    activeScan &&
    (!searchQuery ||
      activeScan.sourceUrl.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (activeScan.progress.message || '').toLowerCase().includes(searchQuery.toLowerCase())) &&
    (sourceFilter === 'all' ||
      (sourceFilter === 'upload' && !activeScan.sourceUrl.startsWith('http')) ||
      activeScan.sourceUrl.toLowerCase().includes(sourceFilter))
  );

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

  const handleRerunItem = async (e: React.MouseEvent, videoId: string) => {
    e.stopPropagation();
    if (!onRerunReport || rerunningId) return;
    setRerunningId(videoId);
    try {
      await onRerunReport(videoId);
    } finally {
      setRerunningId(null);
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
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] hover:opacity-80 transition-all cursor-pointer"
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
              className="w-8 h-8 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)] transition-colors cursor-pointer ml-1"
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
              ref={searchRef}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by name, ID, URL or Verdict..."
              className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[var(--bg-surface)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
            />
          </div>

          <div className="mt-2 flex items-center gap-2">
            <div className="relative flex-1">
              <button
                onClick={() => setOpenMenu(openMenu === 'date' ? null : 'date')}
                className="w-full flex items-center justify-between gap-1.5 px-3 py-2 rounded-xl bg-[var(--bg-surface)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <span className="truncate">
                  {DATE_RANGES.find((range) => range.id === dateRange)?.label}
                </span>
                <ChevronDown className="w-3.5 h-3.5 opacity-70 shrink-0" />
              </button>

              {openMenu === 'date' && (
                <div className="absolute left-0 mt-2 w-full p-1.5 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-xl z-50 animate-menu-in">
                  {DATE_RANGES.map((range) => (
                    <button
                      key={range.id}
                      onClick={() => {
                        setDateRange(range.id);
                        setOpenMenu(null);
                      }}
                      className={`w-full px-3 py-2 text-left text-xs transition-colors rounded-xl ${
                        dateRange === range.id
                          ? 'bg-accent-active font-bold'
                          : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                      }`}
                    >
                      {range.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="relative flex-1">
              <button
                onClick={() => setOpenMenu(openMenu === 'source' ? null : 'source')}
                className="w-full flex items-center justify-between gap-1.5 px-3 py-2 rounded-xl bg-[var(--bg-surface)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <span className="truncate">
                  {SOURCES.find((source) => source.id === sourceFilter)?.label}
                </span>
                <ChevronDown className="w-3.5 h-3.5 opacity-70 shrink-0" />
              </button>

              {openMenu === 'source' && (
                <div className="absolute right-0 mt-2 w-full p-1.5 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-xl z-50 animate-menu-in">
                  {SOURCES.map((source) => (
                    <button
                      key={source.id}
                      onClick={() => {
                        setSourceFilter(source.id);
                        setOpenMenu(null);
                      }}
                      className={`w-full px-3 py-2 text-left text-xs transition-colors rounded-xl ${
                        sourceFilter === source.id
                          ? 'bg-accent-active font-bold'
                          : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                      }`}
                    >
                      {source.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5 bg-[var(--bg-surface)] rounded-t-[2rem]">
          {showActiveScan && activeScan && (
            (() => {
              const activePercent = Math.max(0, Math.min(100, Math.round(activeScan.progress.percent || 0)));
              return (
                <div
                  onClick={() => {
                    onRestoreActiveScan?.();
                    onClose();
                  }}
                  className="p-3.5 rounded-2xl bg-[var(--accent-lime-bg)] hover:opacity-95 cursor-pointer group transition-all relative overflow-hidden"
                >
                  <div className="space-y-2 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <PlatformBadge urlOrPath={activeScan.sourceUrl} size="sm" />
                        <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-[10px] font-mono font-bold uppercase tracking-wider bg-[var(--accent-lime)] text-[var(--text-on-accent)]">
                          Scanning
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <Loader2 className="w-3.5 h-3.5 text-[var(--accent-lime)] animate-spin" />
                        <span className="font-mono text-xs font-bold text-[var(--accent-lime)]">
                          {activePercent}%
                        </span>
                      </div>
                    </div>

                    <div className="space-y-0.5 min-w-0">
                      <p className="text-xs font-semibold text-[var(--text-primary)] truncate font-mono" title={activeScan.sourceUrl}>
                        {activeScan.sourceUrl}
                      </p>
                      <p className="text-[11px] text-[var(--text-secondary)] truncate">
                        {activeScan.progress.message || 'Analyzing media across detection layers...'}
                      </p>
                    </div>

                    <div className="h-1.5 w-full bg-[var(--bg-app)] rounded-full overflow-hidden">
                      <div
                        className="h-full bg-[var(--accent-lime)] rounded-full transition-all duration-300 ease-out"
                        style={{ width: `${activePercent}%` }}
                      />
                    </div>

                    <div className="flex items-center justify-between gap-2 pt-0.5">
                      <span className="text-[10px] font-mono uppercase tracking-wider font-semibold text-[var(--text-secondary)] truncate">
                        {activeScan.progress.stage || 'VERIFYING'}
                        {activeElapsedSec > 0 ? ` · ${formatElapsed(activeElapsedSec)}` : ''}
                      </span>

                      <div className="flex items-center gap-2 shrink-0">
                        {onCancelActiveScan && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              onCancelActiveScan();
                            }}
                            title="Cancel running scan"
                            className="flex items-center gap-1 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer"
                          >
                            <X className="w-3 h-3 stroke-[2.5]" />
                            <span>Cancel</span>
                          </button>
                        )}
                        <div className="flex items-center gap-1 text-[11px] font-bold text-[var(--accent-lime)] group-hover:translate-x-0.5 transition-transform">
                          <span>Open</span>
                          <ArrowRight className="w-3.5 h-3.5 stroke-[2]" />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })()
          )}

          {isLoading && filtered.length === 0 ? (
            <div className={`${showActiveScan ? 'py-10' : 'h-full'} flex flex-col items-center justify-center text-center px-6 gap-2.5`}>
              <Loader2 className="w-5 h-5 text-[var(--accent-lime)] animate-spin" />
              <p className="text-xs font-semibold text-[var(--text-primary)]">
                Loading audit history…
              </p>
              <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                Reading reports from the content lake.
              </p>
            </div>
          ) : filtered.length === 0 ? (
            <div className={`${showActiveScan ? 'py-10' : 'h-full'} flex flex-col items-center justify-center text-center px-6 gap-2.5`}>
              <div className="w-12 h-12 rounded-2xl bg-[var(--bg-pill)] flex items-center justify-center">
                <Inbox className="w-5 h-5 text-[var(--text-muted)] stroke-[1.8]" />
              </div>
              <p className="text-xs font-semibold text-[var(--text-primary)]">
                {searchQuery || dateRange !== 'all_time' || sourceFilter !== 'all'
                  ? 'No matching audits'
                  : 'No audit records in cache'}
              </p>
              <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                {searchQuery || dateRange !== 'all_time' || sourceFilter !== 'all'
                  ? 'Try a different search, date or source filter.'
                  : 'Analyzed videos will appear here automatically.'}
              </p>
            </div>
          ) : (
            filtered.map((item, index) => {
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
                  style={{ animationDelay: `${Math.min(index * 28, 250)}ms` }}
                  className="p-3.5 rounded-2xl bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] cursor-pointer group transition-colors relative animate-row-in"
                >
                  <div className="overflow-hidden space-y-1 min-w-0">
                    <div className="flex items-center gap-2 min-w-0">
                      <PlatformBadge urlOrPath={item.source_url} platform={item.platform} size="sm" />
                      <span
                        className={`text-xs font-semibold text-[var(--text-primary)] truncate flex-1 min-w-0 ${
                          item.title ? '' : 'font-mono'
                        }`}
                      >
                        {item.title || item.video_id}
                      </span>
                    </div>
                    <p className="text-[11px] text-[var(--text-secondary)] truncate">
                      {item.source_url}
                    </p>
                    {item.title && (
                      <span className="font-mono text-[10px] text-[var(--text-muted)] truncate block">
                        {item.video_id}
                      </span>
                    )}

                    <div className="flex items-center justify-between gap-2 pt-1">
                      <div className="flex items-center gap-2 min-w-0 flex-wrap">
                        <span
                          className={`text-xs font-bold font-display whitespace-nowrap ${
                            isCredible
                              ? 'text-[var(--accent-lime)]'
                              : isSuspicious
                              ? 'text-[var(--accent-orange)]'
                              : 'text-rose-500'
                          }`}
                        >
                          {scorePct}% Real
                        </span>
                        <span
                          className="text-[10px] font-mono text-[var(--text-muted)] whitespace-nowrap"
                          title={formatAuditFull(item.generated_at)}
                        >
                          {formatAuditStamp(item.generated_at)}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        {onRerunReport && (
                          <button
                            onClick={(e) => handleRerunItem(e, item.video_id)}
                            disabled={rerunningId === item.video_id}
                            title="Re-run this audit"
                            aria-label={`Re-run audit for ${item.title || item.video_id}`}
                            className="p-1.5 rounded-full text-[var(--text-muted)] hover:text-[var(--accent-lime)] hover:bg-[var(--accent-lime-bg)] transition-colors cursor-pointer"
                          >
                            {rerunningId === item.video_id ? (
                              <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            ) : (
                              <RotateCw className="w-3.5 h-3.5 stroke-[1.8]" />
                            )}
                          </button>
                        )}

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
