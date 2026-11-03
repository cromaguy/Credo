import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Bug,
  ChevronDown,
  ChevronRight,
  Download,
  Loader2,
  RefreshCw,
  Search,
  Server,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import type { LogLevel, RuntimeLogEntry } from '../../types/credo';
import { clearRuntimeLogs, fetchRuntimeLogs } from '../../utils/system';
import { clearBrowserLogs, getBrowserLogs } from '../../utils/consoleBuffer';

const LEVELS: LogLevel[] = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];

const LEVEL_RANK: Record<string, number> = {
  DEBUG: 10,
  INFO: 20,
  WARNING: 30,
  ERROR: 40,
  CRITICAL: 50,
};

/** Keeps the settings pane responsive when the buffer holds a lot of debug noise. */
const MAX_RENDERED = 250;

const levelBadge = (level: string): string => {
  if (level === 'ERROR' || level === 'CRITICAL') {
    return 'bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]';
  }
  if (level === 'WARNING') {
    return 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]';
  }
  if (level === 'INFO') {
    return 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]';
  }
  return 'bg-[var(--bg-pill)] text-[var(--text-muted)]';
};

const timeOf = (iso: string): string => {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return (
    date.toLocaleTimeString([], { hour12: false }) +
    '.' +
    String(date.getMilliseconds()).padStart(3, '0')
  );
};

const sourceOf = (entry: RuntimeLogEntry): 'backend' | 'browser' => entry.source ?? 'backend';

export const RuntimeLogsPanel: React.FC = () => {
  const [entries, setEntries] = useState<RuntimeLogEntry[]>([]);
  const [minLevel, setMinLevel] = useState<LogLevel>('DEBUG');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'backend' | 'browser'>('all');
  const [query, setQuery] = useState('');
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [lastLoadedAt, setLastLoadedAt] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchRuntimeLogs({ level: 'DEBUG', limit: 1500 });
      setEntries([
        ...(data.entries ?? []).map((entry) => ({ ...entry, source: 'backend' as const })),
        ...getBrowserLogs(),
      ]);
      setError(null);
      setLastLoadedAt(new Date().toLocaleTimeString());
    } catch (e) {
      // Keep browser logs visible even when the backend is the thing that broke.
      setEntries(getBrowserLogs());
      setError(e instanceof Error ? e.message : 'Could not read the backend log buffer.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (!autoRefresh) return;
    const timer = window.setInterval(() => void load(), 3000);
    return () => window.clearInterval(timer);
  }, [autoRefresh, load]);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return entries
      .filter((entry) => (LEVEL_RANK[entry.level] ?? 20) >= (LEVEL_RANK[minLevel] ?? 10))
      .filter((entry) => sourceFilter === 'all' || sourceOf(entry) === sourceFilter)
      .filter((entry) => {
        if (!needle) return true;
        const haystack = `${entry.logger} ${entry.message} ${entry.traceback ?? ''}`.toLowerCase();
        return haystack.includes(needle);
      })
      .sort((a, b) => b.timestamp.localeCompare(a.timestamp));
  }, [entries, minLevel, sourceFilter, query]);

  const errorCount = entries.filter((entry) => (LEVEL_RANK[entry.level] ?? 0) >= 40).length;
  const warningCount = entries.filter((entry) => entry.level === 'WARNING').length;
  const browserCount = entries.filter((entry) => sourceOf(entry) === 'browser').length;
  const backendCount = entries.length - browserCount;

  const handleClear = async () => {
    clearBrowserLogs();
    await clearRuntimeLogs();
    setExpanded({});
    await load();
  };

  const handleDownload = () => {
    const text = visible
      .slice()
      .reverse()
      .map((entry) => {
        const base = `[${entry.timestamp}] ${entry.level.padEnd(8)} ${sourceOf(entry)}/${entry.logger}: ${entry.message}`;
        return entry.traceback ? `${base}\n${entry.traceback}` : base;
      })
      .join('\n');
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `credo-runtime-${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const toggleExpanded = (key: string) => {
    setExpanded((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="space-y-3">
      <div className="p-4 rounded-2xl bg-[var(--bg-app)]">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <span className="flex items-center gap-2 text-xs font-bold text-[var(--text-primary)]">
              <Bug className="w-4 h-4 text-[var(--accent-danger)] stroke-[2.2]" />
              Runtime log buffer
            </span>
            <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-snug">
              Every backend pipeline log plus this tab&apos;s console, including DEBUG lines and
              silent failures. Debug level stays on for the credo package while the app runs.
            </p>
          </div>
          <span className="shrink-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-[var(--bg-pill)] text-[var(--text-muted)]">
            {lastLoadedAt ? `refreshed ${lastLoadedAt}` : 'not loaded'}
          </span>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            onClick={() => setAutoRefresh((prev) => !prev)}
            aria-pressed={autoRefresh}
            className={`px-3 py-1.5 rounded-full text-[10px] font-bold flex items-center gap-1.5 transition-colors cursor-pointer ${
              autoRefresh
                ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:bg-[var(--bg-pill-hover)]'
            }`}
          >
            <RefreshCw className={`w-3 h-3 ${autoRefresh && loading ? 'animate-spin' : ''}`} />
            {autoRefresh ? 'Live' : 'Paused'}
          </button>
          <button
            onClick={() => void load()}
            disabled={loading}
            className="px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] flex items-center gap-1.5 transition-colors cursor-pointer disabled:opacity-60"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={() => void handleClear()}
            className="px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--accent-danger)] flex items-center gap-1.5 transition-colors cursor-pointer"
            title="Clear backend and browser buffers"
          >
            <Trash2 className="w-3 h-3" />
            Clear
          </button>
          <button
            onClick={handleDownload}
            className="px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] flex items-center gap-1.5 transition-colors cursor-pointer"
            title="Download the visible log lines"
          >
            <Download className="w-3 h-3" />
            Export
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {[
          { label: 'Captured', value: entries.length, tone: 'text-[var(--text-primary)]' },
          { label: 'Errors', value: errorCount, tone: 'text-[var(--accent-danger)]' },
          { label: 'Warnings', value: warningCount, tone: 'text-[var(--accent-orange)]' },
          {
            label: 'Backend / browser',
            value: `${backendCount} / ${browserCount}`,
            tone: 'text-[var(--text-secondary)]',
          },
        ].map((stat) => (
          <div key={stat.label} className="p-3 rounded-2xl bg-[var(--bg-app)]">
            <span className="text-[10px] uppercase tracking-wider font-mono text-[var(--text-muted)]">
              {stat.label}
            </span>
            <span className={`block text-xl font-extrabold font-display ${stat.tone}`}>
              {stat.value}
            </span>
          </div>
        ))}
      </div>

      <div className="p-4 rounded-2xl bg-[var(--bg-app)] space-y-2.5">
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') setQuery('');
            }}
            placeholder="Filter messages, loggers or tracebacks"
            className="w-full pl-9 pr-8 py-2.5 rounded-full bg-[var(--bg-pill)] text-xs font-mono text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
          />
          {query && (
            <button
              onClick={() => setQuery('')}
              aria-label="Clear filter"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 w-5 h-5 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {LEVELS.map((level) => (
            <button
              key={level}
              onClick={() => setMinLevel(level)}
              aria-pressed={minLevel === level}
              className={`px-2.5 py-1 rounded-full text-[10px] font-mono font-bold transition-colors cursor-pointer ${
                minLevel === level
                  ? 'bg-accent-active font-bold'
                  : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:bg-[var(--bg-pill-hover)]'
              }`}
            >
              {level === 'WARNING' ? 'WARN+' : level === 'CRITICAL' ? 'ERROR+' : `${level}+`}
            </button>
          ))}
          <span className="w-px h-5 bg-[var(--border-subtle)] mx-1" />
          {(['all', 'backend', 'browser'] as const).map((source) => (
            <button
              key={source}
              onClick={() => setSourceFilter(source)}
              aria-pressed={sourceFilter === source}
              className={`px-2.5 py-1 rounded-full text-[10px] font-mono font-bold transition-colors cursor-pointer ${
                sourceFilter === source
                  ? 'bg-accent-active font-bold'
                  : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:bg-[var(--bg-pill-hover)]'
              }`}
            >
              {source}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-2xl bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] text-[11px] font-mono flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span className="break-words">{error}</span>
        </div>
      )}

      {loading && !entries.length ? (
        <div className="p-4 rounded-2xl bg-[var(--bg-app)] flex flex-col items-center text-center gap-2 py-10">
          <Loader2 className="w-6 h-6 animate-spin text-[var(--text-muted)]" />
          <span className="text-xs font-mono text-[var(--text-muted)]">
            Reading the runtime buffer…
          </span>
        </div>
      ) : visible.length === 0 ? (
        <div className="p-4 rounded-2xl bg-[var(--bg-app)] flex flex-col items-center text-center gap-2 py-10">
          <Terminal className="w-7 h-7 text-[var(--text-muted)] stroke-[1.6]" />
          <p className="text-xs font-semibold text-[var(--text-primary)]">
            {entries.length ? 'No log lines match this filter' : 'No log lines captured yet'}
          </p>
          <p className="text-[11px] text-[var(--text-muted)] leading-relaxed max-w-sm">
            {entries.length
              ? 'Raise the level filter, switch the source, or clear the search to see more.'
              : 'Run a scan and any pipeline warning, tool failure or console error appears here.'}
          </p>
        </div>
      ) : (
        <div className="space-y-1.5">
          {visible.slice(0, MAX_RENDERED).map((entry) => {
            const key = `${sourceOf(entry)}-${entry.id}`;
            const isOpenRow = Boolean(expanded[key]);
            const SourceIcon = sourceOf(entry) === 'browser' ? Terminal : Server;
            return (
              <div
                key={key}
                className="rounded-xl bg-[var(--bg-app)] p-3"
              >
                <div className="flex items-start gap-2.5">
                  <span className="pt-0.5 text-[10px] font-mono text-[var(--text-muted)] tabular-nums shrink-0">
                    {timeOf(entry.timestamp)}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[9px] font-mono font-bold shrink-0 ${levelBadge(entry.level)}`}
                  >
                    {entry.level}
                  </span>
                  <SourceIcon
                    className="w-3.5 h-3.5 mt-0.5 shrink-0 text-[var(--text-muted)]"
                    aria-label={sourceOf(entry)}
                  />
                  <span className="text-[10px] font-mono text-[var(--text-muted)] shrink-0 max-w-[10rem] truncate hidden sm:inline">
                    {entry.logger}
                  </span>
                  <span className="flex-1 min-w-0 text-[11px] font-mono text-[var(--text-secondary)] break-words whitespace-pre-wrap">
                    {entry.message}
                  </span>
                  {entry.traceback && (
                    <button
                      onClick={() => toggleExpanded(key)}
                      aria-label={isOpenRow ? 'Hide traceback' : 'Show traceback'}
                      className="shrink-0 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                    >
                      {isOpenRow ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                    </button>
                  )}
                </div>
                {entry.traceback && isOpenRow && (
                  <pre className="mt-2 p-3 rounded-xl bg-[var(--bg-surface)] text-[10px] leading-relaxed font-mono text-[var(--accent-danger)] overflow-x-auto whitespace-pre-wrap">
                    {entry.traceback}
                  </pre>
                )}
              </div>
            );
          })}

          {visible.length > MAX_RENDERED && (
            <p className="text-[10px] font-mono text-[var(--text-muted)] text-center py-1">
              Showing the newest {MAX_RENDERED} of {visible.length} matching lines. Narrow the
              filter or export to see everything.
            </p>
          )}
        </div>
      )}

      <p className="text-[11px] text-[var(--text-muted)] leading-relaxed px-1">
        The backend keeps the last 2000 records; Clear resets both the backend and browser
        buffers.
      </p>
    </div>
  );
};

export default RuntimeLogsPanel;
