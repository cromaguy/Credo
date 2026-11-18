import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Check, Cpu, Download, Loader2, Search, Sparkles, Trash2, X } from 'lucide-react';
import type { OllamaCatalog, OllamaPull, OllamaStatus } from '../../types/credo';
import { AUTO_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, isAutoModel, isModelInstalled } from '../../utils/ollama';
import { SettingsInlineLoader } from './SettingsUIComponents';

interface OllamaModelManagerProps {
  /** Ollama daemon address to probe and download into. */
  baseUrl: string;
  /** Currently configured model name inside the parent's LLM config. */
  selectedModel: string;
  /** Called when the user picks a model, or after a download finishes. */
  onSelectModel: (model: string) => void;
  /** Lets the parent (onboarding, status badge) react to engine health. */
  onStatusChange?: (status: OllamaStatus | null) => void;
  /** Hides the download controls so a caller can reuse just the picker. */
  showDownloader?: boolean;
}

const PULL_POLL_MS = 2500;

const formatBytes = (bytes: number): string => {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** exponent;
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
};

export const OllamaModelManager: React.FC<OllamaModelManagerProps> = ({
  baseUrl,
  selectedModel,
  onSelectModel,
  onStatusChange,
  showDownloader = true,
}) => {
  const [status, setStatus] = useState<OllamaStatus | null>(null);
  const [isChecking, setIsChecking] = useState(true);
  const [pulls, setPulls] = useState<OllamaPull[]>([]);
  const [query, setQuery] = useState('');
  const [catalog, setCatalog] = useState<string[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [customModel, setCustomModel] = useState('');
  const [actionError, setActionError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const [deletingModel, setDeletingModel] = useState<string | null>(null);

  // Held in a ref so an inline parent callback cannot retrigger the status fetch on every render.
  const onStatusChangeRef = useRef(onStatusChange);
  useEffect(() => {
    onStatusChangeRef.current = onStatusChange;
  }, [onStatusChange]);

  // The model whose completion should refresh the list and become the selection.
  const pendingRef = useRef<string | null>(null);

  const refreshStatus = useCallback(async () => {
    setIsChecking(true);
    try {
      const query_ = encodeURIComponent(baseUrl || DEFAULT_OLLAMA_URL);
      const resp = await fetch(`/api/v1/settings/ollama/status?base_url=${query_}`, {
        cache: 'no-store',
      });
      const data: OllamaStatus = await resp.json();
      setStatus(data);
      onStatusChangeRef.current?.(data);
    } catch {
      const unreachable: OllamaStatus = {
        status: 'error',
        running: false,
        base_url: baseUrl,
        version: null,
        models: [],
        model_count: 0,
        message: 'Could not reach the Credo backend to probe Ollama. Is the backend running?',
      };
      setStatus(unreachable);
      onStatusChangeRef.current?.(unreachable);
    } finally {
      setIsChecking(false);
    }
  }, [baseUrl]);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  const fetchPulls = useCallback(async () => {
    try {
      const resp = await fetch('/api/v1/settings/ollama/pulls', { cache: 'no-store' });
      const data = await resp.json();
      setPulls(data.pulls || []);
    } catch {
      // Keep the last known download state rather than flashing empty.
    }
  }, []);

  // Downloads live on the backend, so polling keeps their status visible across
  // navigation and reloads — including pulls started from another tab.
  useEffect(() => {
    fetchPulls();
    const interval = setInterval(fetchPulls, PULL_POLL_MS);
    return () => clearInterval(interval);
  }, [fetchPulls]);

  // When a download we started finishes, refresh the model list and select it.
  useEffect(() => {
    const pending = pendingRef.current;
    if (!pending) return;
    const entry = pulls.find((p) => p.model === pending);
    if (!entry) return;
    if (entry.state === 'success') {
      pendingRef.current = null;
      refreshStatus();
      onSelectModel(pending);
    } else if (entry.state === 'error' || entry.state === 'cancelled') {
      pendingRef.current = null;
      refreshStatus();
    }
  }, [pulls, refreshStatus, onSelectModel]);

  // Search the real Ollama library, debounced so typing does not spam the backend.
  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setCatalog([]);
      setCatalogError(null);
      setIsSearching(false);
      return;
    }

    let cancelled = false;
    const handle = setTimeout(async () => {
      setIsSearching(true);
      try {
        const resp = await fetch(
          `/api/v1/settings/ollama/catalog?q=${encodeURIComponent(trimmed)}&limit=40`,
          { cache: 'no-store' }
        );
        const data: OllamaCatalog = await resp.json();
        if (cancelled) return;
        setCatalog(data.models || []);
        setCatalogError(data.status === 'ok' ? null : data.message);
      } catch {
        if (!cancelled) setCatalogError('Could not reach the Ollama model catalog.');
      } finally {
        if (!cancelled) setIsSearching(false);
      }
    }, 350);

    return () => {
      cancelled = true;
      clearTimeout(handle);
    };
  }, [query]);

  const startDownload = async (modelName: string) => {
    const name = modelName.trim();
    if (!name) return;

    setActionError(null);
    pendingRef.current = name;
    try {
      const resp = await fetch('/api/v1/settings/ollama/pull', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: name, base_url: baseUrl || DEFAULT_OLLAMA_URL }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        pendingRef.current = null;
        setActionError(data?.detail || `Backend returned HTTP ${resp.status}`);
        return;
      }
      setCustomModel('');
      fetchPulls();
    } catch (err) {
      pendingRef.current = null;
      setActionError(err instanceof Error ? err.message : 'Could not start the download.');
    }
  };

  const cancelDownload = async (modelName: string) => {
    try {
      await fetch(`/api/v1/settings/ollama/pulls/${encodeURIComponent(modelName)}/cancel`, {
        method: 'POST',
      });
      fetchPulls();
    } catch {
      setActionError('Could not cancel that download.');
    }
  };

  const deleteModel = async (modelName: string) => {
    setDeletingModel(modelName);
    setActionError(null);
    try {
      const target = encodeURIComponent(baseUrl || DEFAULT_OLLAMA_URL);
      const resp = await fetch(
        `/api/v1/settings/ollama/models/${encodeURIComponent(modelName)}?base_url=${target}`,
        { method: 'DELETE' }
      );
      const data: { status: string; message?: string } = await resp.json();
      if (data.status !== 'ok') {
        setActionError(data.message || `Could not remove ${modelName}.`);
        return;
      }
      setPendingDelete(null);
      await refreshStatus();
    } catch {
      setActionError(`Could not remove ${modelName}.`);
    } finally {
      setDeletingModel(null);
    }
  };

  const installed = status?.models ?? [];
  const isValidOllamaName =
    selectedModel &&
    !isAutoModel(selectedModel) &&
    !selectedModel.includes('/') &&
    !selectedModel.toLowerCase().includes('whisper');
  const modelOptions =
    isValidOllamaName && !installed.includes(selectedModel)
      ? [selectedModel, ...installed]
      : installed;
  const isRunning = Boolean(status?.running);
  const activePulls = pulls.filter((p) => p.state === 'pulling');

  return (
    <div className="space-y-3">
      {isChecking && !status && (
        <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] animate-state-in">
          <SettingsInlineLoader label="Checking Ollama…" />
        </div>
      )}

      <div className="space-y-3">
        <div>
          <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)]">
            Installed Models ({installed.length})
          </h4>
          <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
          <div className="relative group">
            <button
              type="button"
              onClick={() => onSelectModel(AUTO_OLLAMA_MODEL)}
              disabled={!isRunning || installed.length === 0}
              aria-pressed={isAutoModel(selectedModel)}
              className={`w-full p-3 rounded-2xl text-left transition-all cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed flex flex-col justify-between min-h-[92px] ${
                isAutoModel(selectedModel)
                  ? 'bg-accent-active font-bold'
                  : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
              }`}
            >
              <span className="flex items-start justify-between w-full">
                <Sparkles className="w-4 h-4 stroke-[2]" />
                {isAutoModel(selectedModel) && <Check className="w-3.5 h-3.5 stroke-[2.5]" />}
              </span>
              <div>
                <span className="text-xs font-mono font-bold block mt-2 pr-6 truncate">
                  auto
                </span>
                <span className="text-[10px] opacity-70 block mt-0.5 truncate">
                  Auto (Hardware Optimized)
                </span>
              </div>
            </button>
          </div>

          {modelOptions.map((modelName) => {
            const isSelected = selectedModel === modelName;
            const isInstalled = installed.includes(modelName);
            return (
              <div key={modelName} className="relative group">
                <button
                  type="button"
                  onClick={() => onSelectModel(modelName)}
                  disabled={!isRunning}
                  aria-pressed={isSelected}
                  className={`w-full p-3 rounded-2xl text-left transition-all cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed flex flex-col justify-between min-h-[92px] ${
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
                    <span className="text-xs font-mono font-bold block mt-2 pr-6 truncate">
                      {modelName}
                    </span>
                    <span className="text-[10px] opacity-70 block mt-0.5 truncate">
                      {isInstalled ? 'Ready on device' : 'Configured remotely'}
                    </span>
                  </div>
                </button>

                {isInstalled && isRunning && (
                  <button
                    type="button"
                    onClick={() => setPendingDelete(modelName)}
                    aria-label={`Remove ${modelName} from disk`}
                    title={`Remove ${modelName} from disk`}
                    disabled={deletingModel === modelName}
                    className="absolute bottom-2 right-2 w-6 h-6 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-danger)] hover:bg-[var(--bg-pill)] opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-all cursor-pointer disabled:opacity-50"
                  >
                    {deletingModel === modelName ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                )}
              </div>
            );
          })}
        </div>

        {pendingDelete && (
          <div className="flex items-center gap-2 p-3 rounded-2xl bg-[var(--accent-danger)]/10 text-[11px] text-[var(--accent-danger)]">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="flex-1 min-w-0 truncate font-mono">{pendingDelete}</span>
            <span className="text-[var(--text-secondary)] shrink-0">Remove from disk?</span>
            <button
              onClick={() => deleteModel(pendingDelete)}
              disabled={deletingModel !== null}
              className="px-2.5 py-1 rounded-full bg-[var(--accent-danger)] text-white font-bold disabled:opacity-60 cursor-pointer shrink-0"
            >
              {deletingModel === pendingDelete ? 'Removing…' : 'Remove'}
            </button>
            <button
              onClick={() => setPendingDelete(null)}
              className="px-2.5 py-1 rounded-full bg-[var(--bg-pill)] text-[var(--text-primary)] font-semibold cursor-pointer shrink-0"
            >
              Cancel
            </button>
          </div>
        )}
      </div>

      {showDownloader && (
        <>
          <div className="pt-1">
            <div className="mb-1.5">
              <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)] flex items-center gap-1.5">
                <Search className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
                <span>Browse the Ollama Library</span>
              </h4>
              <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
            </div>
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-4 top-1/2 -translate-y-1/2 text-[var(--accent-lime)] stroke-[2.2]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. llama, qwen, mistral, gemma"
                disabled={!isRunning}
                className="w-full pl-10 pr-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] border border-[var(--border-subtle)] focus:outline-none focus:border-[var(--accent-lime)] disabled:opacity-60 transition-all shadow-sm"
              />
              {isSearching && (
                <Loader2 className="w-3.5 h-3.5 absolute right-4 top-1/2 -translate-y-1/2 animate-spin text-[var(--text-muted)]" />
              )}
            </div>

            {catalogError && (
              <p className="mt-2 text-[10px] text-[var(--accent-orange)] leading-snug">
                {catalogError}
              </p>
            )}

            {catalog.length > 0 && (
              <div className="mt-2 max-h-56 overflow-y-auto space-y-1">
                {catalog.map((name) => {
                  const alreadyInstalled = isModelInstalled(name, installed);
                  const isPulling = activePulls.some((p) => p.model === name);
                  return (
                    <button
                      key={name}
                      onClick={() => startDownload(name)}
                      disabled={alreadyInstalled || isPulling || !isRunning}
                      className="w-full flex items-center justify-between gap-3 px-3.5 py-2.5 rounded-xl bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] transition-colors disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer text-left"
                    >
                      <span className="text-xs font-mono text-[var(--text-primary)] truncate">
                        {name}
                      </span>
                      {alreadyInstalled ? (
                        <span className="text-[10px] font-mono text-[var(--accent-lime)] flex items-center gap-1 shrink-0">
                          <Check className="w-3 h-3" />
                          Installed
                        </span>
                      ) : isPulling ? (
                        <Loader2 className="w-3 h-3 animate-spin text-[var(--accent-lime)] shrink-0" />
                      ) : (
                        <Download className="w-3 h-3 text-[var(--text-muted)] shrink-0" />
                      )}
                    </button>
                  );
                })}
              </div>
            )}

            {!isSearching && query.trim() && !catalogError && catalog.length === 0 && (
              <p className="mt-2.5 text-sm text-[var(--text-secondary)]">
                No library models match “{query.trim()}”.
              </p>
            )}
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={customModel}
              onChange={(e) => setCustomModel(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') startDownload(customModel);
              }}
              placeholder="Or a specific tag, e.g. llama3.2:3b"
              disabled={!isRunning}
              className="flex-1 px-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] focus:outline-none disabled:opacity-60"
            />
            <button
              onClick={() => startDownload(customModel)}
              disabled={!customModel.trim() || !isRunning}
              className="px-4 py-2.5 rounded-2xl text-xs font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer shrink-0"
            >
              Download
            </button>
          </div>
        </>
      )}

      {actionError && (
        <div className="p-3 rounded-2xl bg-[var(--accent-danger)]/10 text-[11px] text-[var(--accent-danger)] flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span className="leading-relaxed">{actionError}</span>
        </div>
      )}

      {pulls.length > 0 && (
        <div className="space-y-2 pt-1">
          <div>
            <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)]">
              Downloads
            </h4>
            <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
          </div>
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
                    {isDone && (
                      <Check className="w-3.5 h-3.5 text-[var(--accent-lime)] shrink-0" />
                    )}
                    {isError && (
                      <AlertTriangle className="w-3.5 h-3.5 text-[var(--accent-danger)] shrink-0" />
                    )}
                    {pull.state === 'cancelled' && (
                      <X className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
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
                        onClick={() => cancelDownload(pull.model)}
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
                      <span className="truncate">{pull.status || 'downloading'}</span>
                      <span className="shrink-0 pl-2">
                        {(pull.total ?? 0) > 0
                          ? `${formatBytes(pull.completed ?? 0)} / ${formatBytes(pull.total ?? 0)}`
                          : ''}
                        {pull.percent !== null && pull.percent !== undefined
                          ? ` · ${pull.percent}%`
                          : ''}
                      </span>
                    </div>
                  </>
                )}

                {pull.message && (
                  <p className="text-[10px] text-[var(--text-secondary)] leading-snug">
                    {pull.message}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
