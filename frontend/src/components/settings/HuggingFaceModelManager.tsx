import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Check, Cpu, Download, Loader2, Trash2 } from 'lucide-react';
import { CardPill, SettingsLoader } from './SettingsUIComponents';

interface HfInstalledModel {
  id: string;
  size: number;
}

interface HfPull {
  model: string;
  state: 'pulling' | 'success' | 'error' | 'cancelled';
  percent?: number | null;
  completed?: number;
  total?: number | null;
  message?: string | null;
}

interface HfSnapshot {
  installed: HfInstalledModel[];
  pulls: HfPull[];
  runtime_ready: boolean;
}

const PULL_POLL_MS = 2500;

const formatBytes = (bytes: number): string => {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** exponent;
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
};

interface HuggingFaceModelManagerProps {
  selectedModel: string;
  onSelectModel: (model: string) => void;
}

export const HuggingFaceModelManager: React.FC<HuggingFaceModelManagerProps> = ({
  selectedModel,
  onSelectModel,
}) => {
  const [snapshot, setSnapshot] = useState<HfSnapshot | null>(null);
  const [recommended, setRecommended] = useState<
    Array<{ id: string; name?: string; size?: string; vendor?: string }>
  >([]);
  const [customModel, setCustomModel] = useState('');
  const [loading, setLoading] = useState(true);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);

  // The model whose completion should become the active selection.
  const pendingRef = useRef<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const resp = await fetch('/api/v1/settings/hf/models', { cache: 'no-store' });
      if (!resp.ok) throw new Error('Could not read the local model cache.');
      setSnapshot(await resp.json());
    } catch {
      // Keep the last known snapshot rather than flashing empty.
    } finally {
      setLoading(false);
    }
  }, []);

  // Downloads live on the backend, so polling keeps progress visible across reloads.
  useEffect(() => {
    void refresh();
    const interval = window.setInterval(refresh, PULL_POLL_MS);
    return () => window.clearInterval(interval);
  }, [refresh]);

  useEffect(() => {
    fetch('/api/v1/settings/hf/catalog')
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        const rows: Array<{ id: string; name?: string; size?: string; vendor?: string }> =
          data?.models?.local ?? [];
        setRecommended(rows.filter((row) => row.id));
      })
      .catch(() => {});
  }, []);

  const pulls = snapshot?.pulls ?? [];

  useEffect(() => {
    const pending = pendingRef.current;
    if (!pending) return;
    const entry = pulls.find((pull) => pull.model === pending);
    if (!entry) return;
    if (entry.state === 'success') {
      pendingRef.current = null;
      onSelectModel(pending);
      void refresh();
    } else if (entry.state === 'error' || entry.state === 'cancelled') {
      pendingRef.current = null;
      void refresh();
    }
  }, [pulls, onSelectModel, refresh]);

  const startPull = async (model: string) => {
    const name = model.trim();
    if (!name) return;
    setActionError(null);
    pendingRef.current = name;
    try {
      const resp = await fetch('/api/v1/settings/hf/pull', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: name }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        pendingRef.current = null;
        setActionError(data?.detail || `Backend returned HTTP ${resp.status}`);
        return;
      }
      setCustomModel('');
      void refresh();
    } catch (err) {
      pendingRef.current = null;
      setActionError(err instanceof Error ? err.message : 'Could not start the download.');
    }
  };

  const cancelPull = async (model: string) => {
    try {
      await fetch('/api/v1/settings/hf/pulls/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      });
      void refresh();
    } catch {
      setActionError('Could not cancel that download.');
    }
  };

  const deleteModel = async (model: string) => {
    setDeleting(model);
    setActionError(null);
    try {
      const resp = await fetch(
        `/api/v1/settings/hf/models?model=${encodeURIComponent(model)}`,
        { method: 'DELETE' }
      );
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setActionError(data?.detail || `Could not remove ${model}.`);
        return;
      }
      setPendingDelete(null);
      await refresh();
    } catch {
      setActionError(`Could not remove ${model}.`);
    } finally {
      setDeleting(null);
    }
  };

  if (loading && !snapshot) {
    return <SettingsLoader label="Reading local models…" compact />;
  }

  const installed = snapshot?.installed ?? [];
  const activePulls = pulls.filter((pull) => pull.state === 'pulling');
  const installedIds = new Set(installed.map((row) => row.id));
  const isSelectedInstalled = installedIds.has(selectedModel);
  const downloadables = recommended.filter(
    (row) => !installedIds.has(row.id) && !activePulls.some((pull) => pull.model === row.id)
  );

  return (
    <div className="space-y-4">
      <div className="space-y-3 pb-1">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />
              <h3 className="text-sm font-bold text-[var(--text-primary)]">
                Hugging Face Local Transformers
              </h3>
            </div>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-snug">
              On-device neural inference stack and model cache managed via huggingface_hub.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={loading}
              aria-label="Refresh model cache"
              title="Refresh model cache"
              className="w-7 h-7 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
            >
              <Loader2 className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : 'hidden'}`} />
              {!loading && <Cpu className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex items-center gap-2">
            <CardPill
              text={snapshot?.runtime_ready ? 'Runtime ready' : 'Inference stack missing'}
              tone={snapshot?.runtime_ready ? 'ok' : 'warn'}
            />
            <CardPill
              text={isSelectedInstalled ? 'Model downloaded' : 'Model not cached'}
              tone={isSelectedInstalled ? 'ok' : 'neutral'}
            />
          </div>
          <span className="text-[11px] font-mono text-[var(--text-muted)]">
            Active: <span className="text-[var(--text-primary)] font-bold">{selectedModel || '—'}</span>
          </span>
        </div>
      </div>

      {snapshot && !snapshot.runtime_ready && (
        <div className="flex items-start gap-2 p-3 rounded-2xl bg-[var(--accent-orange-bg)] text-[11px] text-[var(--accent-orange)] leading-relaxed">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>
            Downloads work, but scans need the local inference stack. Install
            <span className="font-mono"> transformers</span> and
            <span className="font-mono"> torch</span> to run these models on-device.
          </span>
        </div>
      )}

      <div className="space-y-2">
        <span className="text-[11px] font-semibold text-[var(--text-secondary)] block">
          Downloaded models
        </span>

        {installed.length === 0 ? (
          <div className="p-4 rounded-2xl bg-[var(--bg-app)] text-[11px] text-[var(--text-muted)] leading-relaxed">
            Nothing downloaded yet — pick a recommended model or enter any Hugging Face
            repository id below.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {installed.map((model) => {
              const isSelected = selectedModel === model.id;
              return (
                <div key={model.id} className="relative group">
                  <button
                    type="button"
                    onClick={() => onSelectModel(model.id)}
                    aria-pressed={isSelected}
                    className={`w-full p-3 rounded-2xl text-left transition-all cursor-pointer flex flex-col justify-between min-h-[92px] ${
                      isSelected
                        ? 'bg-accent-active font-bold'
                        : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                    }`}
                  >
                    <span className="flex items-start justify-between w-full">
                      <Cpu className="w-4 h-4 stroke-[2]" />
                      {isSelected && <Check className="w-3.5 h-3.5 stroke-[2.5]" />}
                    </span>
                    <div>
                      <span className="block mt-2 pr-6 text-xs font-mono font-bold truncate">
                        {model.id}
                      </span>
                      <span className="text-[10px] opacity-70 block mt-0.5 truncate">
                        {formatBytes(model.size)}
                      </span>
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => setPendingDelete(model.id)}
                    aria-label={`Remove ${model.id} from disk`}
                    title={`Remove ${model.id} from disk`}
                    disabled={deleting === model.id}
                    className="absolute bottom-2 right-2 w-6 h-6 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-danger)] hover:bg-[var(--bg-pill)] opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-all cursor-pointer disabled:opacity-50"
                  >
                    {deleting === model.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>
              );
            })}
          </div>
        )}

        {pendingDelete && (
          <div className="flex items-center gap-2 p-3 rounded-2xl bg-[var(--accent-danger)]/10 text-[11px] text-[var(--accent-danger)]">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="flex-1 min-w-0 truncate font-mono">{pendingDelete}</span>
            <span className="text-[var(--text-secondary)] shrink-0">Remove from disk?</span>
            <button
              type="button"
              onClick={() => deleteModel(pendingDelete)}
              disabled={deleting !== null}
              className="px-2.5 py-1 rounded-full bg-[var(--accent-danger)] text-white font-bold disabled:opacity-60 cursor-pointer shrink-0"
            >
              {deleting === pendingDelete ? 'Removing…' : 'Remove'}
            </button>
            <button
              type="button"
              onClick={() => setPendingDelete(null)}
              className="px-2.5 py-1 rounded-full bg-[var(--bg-pill)] text-[var(--text-primary)] font-semibold cursor-pointer shrink-0"
            >
              Cancel
            </button>
          </div>
        )}
      </div>

      <div className="space-y-2 pt-1">
        <span className="text-[11px] font-semibold text-[var(--text-secondary)] block">
          Recommended on-device models
        </span>
        {downloadables.length === 0 ? (
          <p className="text-[11px] text-[var(--text-muted)]">
            {recommended.length === 0
              ? 'Model catalog unavailable — enter a repository id below.'
              : 'Every recommended model is already downloaded.'}
          </p>
        ) : (
          <div className="flex flex-wrap gap-1.5">
            {downloadables.map((row) => (
              <button
                key={row.id}
                type="button"
                onClick={() => startPull(row.id)}
                title={`${row.id}${row.vendor ? ` · ${row.vendor}` : ''}`}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-mono bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <Download className="w-3 h-3" />
                {row.name || row.id}
                {row.size && <span className="opacity-60">· {row.size}</span>}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="flex gap-2">
        <input
          type="text"
          value={customModel}
          onChange={(e) => setCustomModel(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') void startPull(customModel);
          }}
          placeholder="Or any repo id, e.g. Qwen/Qwen2.5-1.5B-Instruct"
          className="flex-1 px-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
        />
        <button
          type="button"
          onClick={() => startPull(customModel)}
          disabled={!customModel.trim()}
          className="px-4 py-2.5 rounded-2xl text-xs font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer shrink-0"
        >
          Download
        </button>
      </div>

      {pulls.length > 0 && (
        <div className="space-y-2 pt-1">
          <span className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider font-mono block">
            Downloads
          </span>
          {pulls.slice(0, 5).map((pull) => {
            const isActive = pull.state === 'pulling';
            const isError = pull.state === 'error';
            const isDone = pull.state === 'success';
            return (
              <div key={pull.model} className="p-3.5 rounded-2xl bg-[var(--bg-app)] space-y-2">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2 min-w-0">
                    {isActive && (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-lime)] shrink-0" />
                    )}
                    {isDone && <Check className="w-3.5 h-3.5 text-[var(--accent-lime)] shrink-0" />}
                    {isError && (
                      <AlertTriangle className="w-3.5 h-3.5 text-[var(--accent-danger)] shrink-0" />
                    )}
                    {pull.state === 'cancelled' && (
                      <AlertTriangle className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
                    )}
                    <span className="text-xs font-mono text-[var(--text-primary)] truncate">
                      {pull.model}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`text-[10px] font-mono uppercase tracking-wider ${
                        isDone
                          ? 'text-[var(--accent-lime)]'
                          : isError
                            ? 'text-[var(--accent-danger)]'
                            : 'text-[var(--text-muted)]'
                      }`}
                    >
                      {pull.state}
                    </span>
                    {isActive && (
                      <button
                        type="button"
                        onClick={() => cancelPull(pull.model)}
                        className="text-[10px] text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer"
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                </div>

                {isActive && (
                  <>
                    <div className="h-1.5 w-full rounded-full bg-[var(--bg-pill)] overflow-hidden">
                      <div
                        className="h-full bg-[var(--accent-lime)] transition-all duration-300"
                        style={{ width: `${pull.percent ?? 0}%` }}
                      />
                    </div>
                    <div className="flex items-center justify-between text-[10px] font-mono text-[var(--text-muted)]">
                      <span className="truncate">{pull.message || 'downloading'}</span>
                      <span className="shrink-0 pl-2">
                        {(pull.total ?? 0) > 0
                          ? `${formatBytes(pull.completed ?? 0)} / ${formatBytes(pull.total ?? 0)}`
                          : formatBytes(pull.completed ?? 0)}
                        {pull.percent !== null && pull.percent !== undefined
                          ? ` · ${pull.percent}%`
                          : ''}
                      </span>
                    </div>
                  </>
                )}

                {!isActive && pull.message && (
                  <p className="text-[10px] text-[var(--text-secondary)] leading-snug">
                    {pull.message}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}

      {actionError && (
        <div className="p-3 rounded-2xl bg-[var(--accent-danger)]/10 text-[11px] text-[var(--accent-danger)] flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span className="leading-relaxed">{actionError}</span>
        </div>
      )}
    </div>
  );
};
