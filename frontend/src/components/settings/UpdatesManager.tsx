import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  ArrowDownCircle,
  Download,
  RotateCw,
  Loader2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  ShieldCheck,
  Cpu,
  Terminal,
  Film,
  Radio,
  Sparkles,
  Box,
  Clock,
} from 'lucide-react';
import type { BatchProgress, UpdatesResponse } from '../../types/credo';
import { SettingsLoader } from './SettingsUIComponents';
import { playUpdateDownloadVoice } from '../../utils/credoVoice';

interface TaskInfo {
  id: string;
  name?: string;
  state: string;
  percent?: number;
  message?: string;
}

interface UpdatesManagerProps {
  onBatchProgressChange?: (progress: BatchProgress | null) => void;
  onUpdatesSummaryChange?: (summary: { count: number; items: any[] } | null) => void;
}

export const UpdatesManager: React.FC<UpdatesManagerProps> = ({
  onBatchProgressChange,
  onUpdatesSummaryChange,
}) => {
  const [data, setData] = useState<UpdatesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [checking, setChecking] = useState(false);
  const [updatingIds, setUpdatingIds] = useState<Set<string>>(new Set());
  const [tasksMap, setTasksMap] = useState<Record<string, TaskInfo>>({});
  const [batchProgress, setBatchProgress] = useState<BatchProgress | null>(null);
  const [filter, setFilter] = useState<'all' | 'updates' | 'missing' | 'installed'>('all');
  const [installedExpanded, setInstalledExpanded] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const fetchStatus = useCallback(async (refresh = false) => {
    try {
      if (refresh) setChecking(true);
      const url = refresh ? '/api/v1/system/updates/check' : '/api/v1/system/updates';
      const method = refresh ? 'POST' : 'GET';
      const res = await fetch(url, { method, cache: 'no-store' });
      if (res.ok) {
        const json: UpdatesResponse = await res.json();
        setData(json);
        if (json.batch_progress) {
          setBatchProgress(json.batch_progress);
          onBatchProgressChange?.(json.batch_progress);
        }
        const avail = json.summary?.updates_available || 0;
        const updating = (json.items || []).filter((it) => it.status === 'update_available');
        onUpdatesSummaryChange?.(avail > 0 ? { count: avail, items: updating } : null);
      }
    } catch {
    } finally {
      setLoading(false);
      setChecking(false);
    }
  }, [onBatchProgressChange, onUpdatesSummaryChange]);

  useEffect(() => {
    void fetchStatus(false);
  }, [fetchStatus]);

  useEffect(() => {
    if (updatingIds.size === 0 && (!batchProgress || batchProgress.status !== 'in_progress')) return;

    const interval = window.setInterval(async () => {
      try {
        const res = await fetch('/api/v1/system/updates/tasks');
        if (!res.ok) return;
        const taskData = await res.json();
        const activeCount = taskData.in_progress || 0;
        const rawTasks = (taskData.tasks || {}) as Record<string, TaskInfo>;
        setTasksMap(rawTasks);

        if (taskData.batch_progress) {
          setBatchProgress(taskData.batch_progress);
          onBatchProgressChange?.(taskData.batch_progress);
        }

        if (activeCount === 0) {
          setUpdatingIds(new Set());
          void fetchStatus(true);
          const tasksList = Object.values(rawTasks);
          const latestTask = tasksList[tasksList.length - 1];
          if (latestTask?.state === 'success') {
            setNotice(latestTask.message || 'All queued updates completed successfully.');
          } else if (latestTask?.state === 'error') {
            setNotice(latestTask.message || 'Update encountered an issue.');
          }
        }
      } catch {
      }
    }, 1200);

    return () => window.clearInterval(interval);
  }, [updatingIds, batchProgress, fetchStatus]);

  const handleApplyUpdate = async (depId: string) => {
    void playUpdateDownloadVoice();
    setUpdatingIds((prev) => new Set([...prev, depId]));
    setNotice(null);
    try {
      const res = await fetch('/api/v1/system/updates/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: depId }),
      });
      const result = await res.json();
      if (!res.ok) {
        setNotice(result.detail || `Could not queue update for ${depId}.`);
        setUpdatingIds((prev) => {
          const next = new Set(prev);
          next.delete(depId);
          return next;
        });
      } else {
        setNotice(result.message || 'Queued for installation...');
        if (result.batch_progress) {
          setBatchProgress(result.batch_progress);
          onBatchProgressChange?.(result.batch_progress);
        }
        void fetchStatus(false);
      }
    } catch (err: any) {
      setNotice(err?.message || `Failed to trigger update for ${depId}.`);
      setUpdatingIds((prev) => {
        const next = new Set(prev);
        next.delete(depId);
        return next;
      });
    }
  };

  const items = data?.items || [];
  const summary = data?.summary || {
    total: 0,
    up_to_date: 0,
    updates_available: 0,
    missing: 0,
    in_progress: 0,
  };

  const missingItems = items.filter(
    (it) => it.status === 'missing' || (updatingIds.has(it.id) && it.installed_version === null)
  );

  const updateItems = items.filter(
    (it) =>
      it.status === 'update_available' ||
      ((it.status === 'installing' || it.status === 'downloading' || it.status === 'queued') &&
        it.installed_version !== null)
  );

  const upToDateItems = items.filter(
    (it) => it.status === 'up_to_date' || it.status === 'success'
  );

  const getComponentIcon = (category: string) => {
    switch (category) {
      case 'binary':
        return <Film className="w-5 h-5 text-indigo-400 stroke-[2]" />;
      case 'stream_broker':
        return <Download className="w-5 h-5 text-sky-400 stroke-[2]" />;
      case 'speech_asr':
        return <Radio className="w-5 h-5 text-purple-400 stroke-[2]" />;
      case 'deep_learning':
        return <Cpu className="w-5 h-5 text-[var(--accent-lime)] stroke-[2]" />;
      case 'system_daemon':
        return <Box className="w-5 h-5 text-amber-400 stroke-[2]" />;
      case 'core':
        return <Sparkles className="w-5 h-5 text-[var(--accent-lime)] stroke-[2]" />;
      default:
        return <Terminal className="w-5 h-5 text-emerald-400 stroke-[2]" />;
    }
  };

  const formatCheckedTime = (isoString?: string) => {
    if (!isoString) return 'Checking now...';
    try {
      const d = new Date(isoString);
      return `Today at ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
    } catch {
      return isoString;
    }
  };

  const isAllUpToDate = summary.updates_available === 0 && summary.missing === 0;

  const headerTitle = checking
    ? 'Checking for updates...'
    : isAllUpToDate
      ? "You're up to date"
      : summary.updates_available > 0 && summary.missing > 0
        ? `${summary.updates_available} update(s) and ${summary.missing} missing component(s)`
        : summary.updates_available > 0
          ? `${summary.updates_available} update(s) available`
          : `${summary.missing} missing component(s) detected`;

  const totalActionable = summary.updates_available + summary.missing;
  const isQueueRunning = batchProgress?.status === 'in_progress';

  if (loading && !data) {
    return (
      <div className="py-10 animate-state-in">
        <SettingsLoader label="Auditing installed dependencies…" />
      </div>
    );
  }

  return (
    <div className="space-y-6 pt-5 animate-state-in">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-1">
        <div className="flex items-center gap-3.5">
          {checking || isQueueRunning ? (
            <RotateCw className="w-8 h-8 text-[var(--accent-lime)] animate-spin shrink-0" />
          ) : isAllUpToDate ? (
            <ShieldCheck className="w-8 h-8 text-[var(--accent-lime)] stroke-[2.2] shrink-0" />
          ) : (
            <ArrowDownCircle className="w-8 h-8 text-amber-400 stroke-[2.2] shrink-0" />
          )}

          <div className="space-y-0.5">
            <div className="flex items-center gap-2.5 flex-wrap">
              <h3 className="text-xl sm:text-2xl font-bold font-display text-[var(--text-primary)] tracking-tight">
                {headerTitle}
              </h3>
              <span className="text-[11px] font-mono font-semibold text-[var(--text-muted)]">
                ({summary.total} Components)
              </span>
            </div>

            <p className="text-xs text-[var(--text-secondary)]">
              Last checked: {formatCheckedTime(data?.last_checked)} · Sequential one-by-one verification
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 self-start md:self-auto shrink-0 flex-wrap">
          <button
            type="button"
            onClick={() => void fetchStatus(true)}
            disabled={checking || isQueueRunning}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
          >
            <RotateCw className={`w-3.5 h-3.5 ${checking ? 'animate-spin' : ''}`} />
            <span>{checking ? 'Checking…' : 'Check for updates'}</span>
          </button>

          {!isAllUpToDate && (
            <button
              type="button"
              onClick={() => void handleApplyUpdate('all')}
              disabled={isQueueRunning || checking}
              className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold bg-accent-active font-display uppercase tracking-wider transition-opacity hover:opacity-95 cursor-pointer disabled:opacity-60"
            >
              {isQueueRunning ? (
                <>
                  <RotateCw className="w-3.5 h-3.5 animate-spin" />
                  <span>Updating Sequentially…</span>
                </>
              ) : (
                <>
                  <ArrowDownCircle className="w-3.5 h-3.5 stroke-[2.5]" />
                  <span>
                    {summary.missing > 0 && summary.updates_available > 0
                      ? `Install & Update All (${totalActionable})`
                      : summary.missing > 0
                        ? `Install All (${summary.missing})`
                        : `Update All (${summary.updates_available})`}
                  </span>
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {isQueueRunning && (
        <div className="p-4 rounded-2xl bg-[var(--bg-pill)] border border-[var(--border-subtle)] space-y-3 animate-fade-in shadow-sm">
          <div className="flex items-center justify-between text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <RotateCw className="w-4 h-4 text-[var(--accent-lime)] animate-spin shrink-0" />
              <span className="font-bold text-[var(--text-primary)] truncate">
                Sequential installation: Step {batchProgress.current_step} of {batchProgress.total_steps}
              </span>
            </div>
            <span className="font-mono font-bold text-[var(--accent-lime)] shrink-0">
              {batchProgress.overall_percent}% Total
            </span>
          </div>

          <div className="h-2 w-full bg-[var(--bg-app)] rounded-full overflow-hidden">
            <div
              className="h-full bg-[var(--accent-lime)] rounded-full transition-all duration-300"
              style={{ width: `${Math.max(6, batchProgress.overall_percent)}%` }}
            />
          </div>

          <p className="text-[11px] font-mono text-[var(--text-secondary)] truncate">
            Active: {batchProgress.message || batchProgress.active_name || 'Installing component...'}
          </p>
        </div>
      )}

      {notice && !isQueueRunning && (
        <div className="text-[11px] font-mono text-[var(--accent-lime)] flex items-center gap-2 p-2.5 rounded-xl bg-[var(--bg-pill)]/50">
          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      <div className="flex items-center gap-2 overflow-x-auto pb-1">
        <button
          type="button"
          onClick={() => setFilter('all')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors cursor-pointer ${
            filter === 'all'
              ? 'bg-accent-active font-bold'
              : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
          }`}
        >
          All ({summary.total})
        </button>

        <button
          type="button"
          onClick={() => setFilter('updates')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors cursor-pointer ${
            filter === 'updates'
              ? 'bg-accent-active font-bold'
              : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
          }`}
        >
          Updates ({summary.updates_available})
        </button>

        <button
          type="button"
          onClick={() => setFilter('missing')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors cursor-pointer ${
            filter === 'missing'
              ? 'bg-accent-active font-bold'
              : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
          }`}
        >
          Missing ({summary.missing})
        </button>

        <button
          type="button"
          onClick={() => setFilter('installed')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors cursor-pointer ${
            filter === 'installed'
              ? 'bg-accent-active font-bold'
              : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
          }`}
        >
          Up to date ({summary.up_to_date})
        </button>
      </div>

      {(filter === 'all' || filter === 'missing') && missingItems.length > 0 && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-xs font-bold font-display uppercase tracking-wider text-amber-400">
                Missing Requirements ({missingItems.length})
              </h4>
              <div className="h-1 w-14 bg-amber-400 rounded-full mt-1.5" />
            </div>
            <span className="text-[10px] font-mono text-[var(--text-muted)]">
              Components not yet installed on this system
            </span>
          </div>

          <div className="space-y-3">
            {missingItems.map((item) => {
              const task = tasksMap[item.id];
              const isUpdating =
                updatingIds.has(item.id) ||
                item.status === 'installing' ||
                item.status === 'downloading' ||
                item.status === 'queued' ||
                task?.state === 'installing' ||
                task?.state === 'queued';

              const isQueued = task?.state === 'queued' || item.status === 'queued';
              const percent = task?.percent || 10;

              return (
                <div
                  key={item.id}
                  className="p-4 sm:p-5 rounded-2xl bg-[var(--bg-pill)]/70 hover:bg-[var(--bg-pill)]/90 transition-colors space-y-3 shadow-sm border border-[var(--border-subtle)]/50"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div className="flex items-start gap-3.5 min-w-0">
                      <div className="shrink-0 mt-0.5">
                        {getComponentIcon(item.category)}
                      </div>

                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-bold text-[var(--text-primary)] truncate">
                            {item.name}
                          </span>
                          <span className="text-[10px] font-mono font-semibold text-[var(--text-muted)]">
                            {item.origin} · {item.category_label}
                          </span>
                          {item.importance === 'critical' && (
                            <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-rose-500/10 text-rose-400">
                              Critical
                            </span>
                          )}
                        </div>

                        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                          {item.description}
                        </p>

                        <div className="flex items-center gap-3 pt-0.5 flex-wrap">
                          <span className="px-2.5 py-1 rounded-xl text-[11px] font-mono font-bold bg-amber-500/15 text-amber-400">
                            Not installed · Target: {item.latest_version}
                          </span>

                          {item.homepage && (
                            <a
                              href={item.homepage}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-[11px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
                            >
                              <span>Documentation</span>
                              <ExternalLink className="w-3 h-3" />
                            </a>
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 sm:self-center shrink-0">
                      <button
                        type="button"
                        onClick={() => void handleApplyUpdate(item.id)}
                        disabled={isUpdating}
                        className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold bg-accent-active font-display uppercase tracking-wider text-on-accent transition-opacity hover:opacity-95 cursor-pointer disabled:opacity-60 shadow-sm"
                      >
                        {isQueued ? (
                          <>
                            <Clock className="w-3.5 h-3.5" />
                            <span>Queued</span>
                          </>
                        ) : isUpdating ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            <span>Installing…</span>
                          </>
                        ) : (
                          <>
                            <Download className="w-3.5 h-3.5" />
                            <span>Install</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                  {isUpdating && (
                    <div className="pt-2 space-y-1.5 border-t border-[var(--border-subtle)]/40">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="text-[var(--accent-lime)] truncate">
                          {task?.message || item.status_message || (isQueued ? 'Queued in sequence...' : 'Installing...')}
                        </span>
                        <span className="text-[var(--text-muted)] font-bold shrink-0">
                          {isQueued ? 'Next' : `${percent}%`}
                        </span>
                      </div>
                      <div className="h-1.5 w-full bg-[var(--bg-app)] rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            isQueued ? 'bg-[var(--text-muted)]/40 w-1/4 animate-pulse' : 'bg-[var(--accent-lime)]'
                          }`}
                          style={!isQueued ? { width: `${Math.max(8, percent)}%` } : undefined}
                        />
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {(filter === 'all' || filter === 'updates') && updateItems.length > 0 && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--accent-lime)]">
                Available Updates ({updateItems.length})
              </h4>
              <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
            </div>
            <span className="text-[10px] font-mono text-[var(--text-muted)]">
              New versions ready to download and install sequentially
            </span>
          </div>

          <div className="space-y-3">
            {updateItems.map((item) => {
              const task = tasksMap[item.id];
              const isUpdating =
                updatingIds.has(item.id) ||
                item.status === 'installing' ||
                item.status === 'downloading' ||
                item.status === 'queued' ||
                task?.state === 'installing' ||
                task?.state === 'queued';

              const isQueued = task?.state === 'queued' || item.status === 'queued';
              const percent = task?.percent || 10;

              return (
                <div
                  key={item.id}
                  className="p-4 sm:p-5 rounded-2xl bg-[var(--bg-pill)]/70 hover:bg-[var(--bg-pill)]/90 transition-colors space-y-3 shadow-sm border border-[var(--border-subtle)]/50"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div className="flex items-start gap-3.5 min-w-0">
                      <div className="shrink-0 mt-0.5">
                        {getComponentIcon(item.category)}
                      </div>

                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-bold text-[var(--text-primary)] truncate">
                            {item.name}
                          </span>
                          <span className="text-[10px] font-mono font-semibold text-[var(--text-muted)]">
                            {item.origin} · {item.category_label}
                          </span>
                          {item.importance === 'critical' && (
                            <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-rose-500/10 text-rose-400">
                              Critical
                            </span>
                          )}
                        </div>

                        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                          {item.description}
                        </p>

                        <div className="flex items-center gap-3 pt-0.5 flex-wrap">
                          <div className="flex items-center gap-2 px-2.5 py-1 rounded-xl bg-[var(--bg-app)]/85 text-[11px] font-mono">
                            <span className="text-[var(--text-muted)]">
                              Current: <span className="text-[var(--text-primary)] font-bold">{item.installed_version}</span>
                            </span>
                            <span className="text-[var(--accent-lime)] font-bold">→</span>
                            <span className="text-[var(--accent-lime)] font-bold">
                              Available: {item.latest_version}
                            </span>
                          </div>

                          {item.homepage && (
                            <a
                              href={item.homepage}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-[11px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
                            >
                              <span>Documentation</span>
                              <ExternalLink className="w-3 h-3" />
                            </a>
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 sm:self-center shrink-0">
                      <button
                        type="button"
                        onClick={() => void handleApplyUpdate(item.id)}
                        disabled={isUpdating}
                        className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold bg-accent-active font-display uppercase tracking-wider text-on-accent transition-opacity hover:opacity-95 cursor-pointer disabled:opacity-60 shadow-sm"
                      >
                        {isQueued ? (
                          <>
                            <Clock className="w-3.5 h-3.5" />
                            <span>Queued</span>
                          </>
                        ) : isUpdating ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            <span>Updating…</span>
                          </>
                        ) : (
                          <>
                            <ArrowDownCircle className="w-3.5 h-3.5 text-on-accent" />
                            <span>Update</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                  {isUpdating && (
                    <div className="pt-2 space-y-1.5 border-t border-[var(--border-subtle)]/40">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="text-[var(--accent-lime)] truncate">
                          {task?.message || item.status_message || (isQueued ? 'Queued in sequence...' : 'Installing...')}
                        </span>
                        <span className="text-[var(--text-muted)] font-bold shrink-0">
                          {isQueued ? 'Next' : `${percent}%`}
                        </span>
                      </div>
                      <div className="h-1.5 w-full bg-[var(--bg-app)] rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            isQueued ? 'bg-[var(--text-muted)]/40 w-1/4 animate-pulse' : 'bg-[var(--accent-lime)]'
                          }`}
                          style={!isQueued ? { width: `${Math.max(8, percent)}%` } : undefined}
                        />
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {(filter === 'all' || filter === 'installed') && (
        <div className="space-y-3 pt-2">
          <button
            type="button"
            onClick={() => setInstalledExpanded(!installedExpanded)}
            className="w-full flex items-center justify-between p-4 rounded-2xl bg-[var(--bg-pill)]/60 hover:bg-[var(--bg-pill)] transition-colors cursor-pointer text-left shadow-sm"
          >
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="w-5 h-5 text-emerald-400 stroke-[2.2] shrink-0" />
              <div>
                <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)] font-mono block">
                  Up to date Components ({upToDateItems.length})
                </span>
                <span className="text-[11px] text-[var(--text-muted)] block mt-0.5">
                  Verified dependencies installed and matching current specifications
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2 text-[var(--text-muted)]">
              <span className="text-xs font-mono">
                {installedExpanded ? 'Hide' : 'Show all'}
              </span>
              {installedExpanded ? (
                <ChevronUp className="w-4 h-4" />
              ) : (
                <ChevronDown className="w-4 h-4" />
              )}
            </div>
          </button>

          {installedExpanded && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              {upToDateItems.map((item) => (
                <div
                  key={item.id}
                  className="p-3.5 rounded-2xl bg-[var(--bg-pill)]/50 hover:bg-[var(--bg-pill)]/80 transition-colors space-y-2 shadow-sm"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                      <span className="text-xs font-bold text-[var(--text-primary)] truncate">
                        {item.name}
                      </span>
                    </div>

                    <span className="px-2 py-0.5 rounded-md bg-[var(--bg-app)]/80 text-[11px] font-mono font-bold text-emerald-400 shrink-0">
                      v{item.installed_version}
                    </span>
                  </div>

                  <p className="text-[11px] text-[var(--text-muted)] leading-snug line-clamp-2">
                    {item.description}
                  </p>

                  <div className="flex items-center justify-between gap-2 pt-1 text-[10px] font-mono text-[var(--text-muted)]">
                    <span>{item.origin} · {item.category_label}</span>
                    <button
                      type="button"
                      onClick={() => void handleApplyUpdate(item.id)}
                      disabled={updatingIds.has(item.id) || isQueueRunning}
                      className="text-[var(--accent-lime)] hover:underline cursor-pointer disabled:opacity-50"
                    >
                      {updatingIds.has(item.id) ? 'Queued…' : 'Reinstall'}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

