import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Download,
  KeyRound,
  Loader2,
  Lock,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  ThumbsUp,
  Trash2,
  X,
} from 'lucide-react';
import { CardPill, SettingsLoader } from './SettingsUIComponents';
import { DropdownSelect } from '../common/DropdownSelect';
import { HuggingFaceLogo } from '../common/Logos';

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
  has_token?: boolean;
}

interface HfHubModel {
  id: string;
  name: string;
  author: string;
  downloads: number;
  likes: number;
  pipeline_tag: string;
  tags: string[];
  gated: boolean;
  is_downloaded: boolean;
  pull_state?: string;
}

const PULL_POLL_MS = 2500;

const formatBytes = (bytes: number): string => {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** exponent;
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
};

const formatCount = (count: number): string => {
  if (!count || count <= 0) return '0';
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return count.toString();
};

const CATEGORIES = [
  { id: 'all', label: 'All Models' },
  { id: 'llm', label: 'Text Generation (LLMs)' },
  { id: 'speech', label: 'Speech & Audio' },
  { id: 'vision', label: 'Vision & Deepfake' },
  { id: 'embeddings', label: 'Embeddings' },
];

const SORTS = [
  { id: 'downloads', label: 'Most Downloads' },
  { id: 'likes', label: 'Most Liked' },
  { id: 'trending', label: 'Trending' },
];

interface HuggingFaceModelManagerProps {
  selectedModel: string;
  onSelectModel: (model: string) => void;
  onOpenKeys?: () => void;
  hideHeader?: boolean;
}

export const HuggingFaceModelManager: React.FC<HuggingFaceModelManagerProps> = ({
  selectedModel,
  onSelectModel,
  onOpenKeys,
  hideHeader = false,
}) => {
  const [snapshot, setSnapshot] = useState<HfSnapshot | null>(null);
  const [customModel, setCustomModel] = useState('');
  const [loading, setLoading] = useState(true);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);

  const [hubModels, setHubModels] = useState<HfHubModel[]>([]);
  const [isSearchingHub, setIsSearchingHub] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [selectedSort, setSelectedSort] = useState('downloads');

  const pendingRef = useRef<string | null>(null);

  const refreshSnapshot = useCallback(async () => {
    try {
      const resp = await fetch('/api/v1/settings/hf/models', { cache: 'no-store' });
      if (!resp.ok) throw new Error('Could not read the local model cache.');
      const data = await resp.json();
      setSnapshot(data);
    } catch {
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshSnapshot();
    const interval = window.setInterval(refreshSnapshot, PULL_POLL_MS);
    return () => window.clearInterval(interval);
  }, [refreshSnapshot]);

  const fetchHubModels = useCallback(async (query: string, cat: string, sort: string) => {
    setIsSearchingHub(true);
    try {
      const params = new URLSearchParams({
        q: query.trim(),
        category: cat,
        sort: sort,
        limit: '24',
      });
      const resp = await fetch(`/api/v1/settings/hf/browse?${params.toString()}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      setHubModels(data.models || []);
    } catch {
    } finally {
      setIsSearchingHub(false);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetchHubModels(searchQuery, selectedCategory, selectedSort);
    }, 300);
    return () => window.clearTimeout(timer);
  }, [searchQuery, selectedCategory, selectedSort, fetchHubModels]);

  const pulls = snapshot?.pulls ?? [];

  useEffect(() => {
    const pending = pendingRef.current;
    if (!pending) return;
    const entry = pulls.find((pull) => pull.model === pending);
    if (!entry) return;
    if (entry.state === 'success') {
      pendingRef.current = null;
      onSelectModel(pending);
      void refreshSnapshot();
    } else if (entry.state === 'error' || entry.state === 'cancelled') {
      pendingRef.current = null;
      void refreshSnapshot();
    }
  }, [pulls, onSelectModel, refreshSnapshot]);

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
      void refreshSnapshot();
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
      void refreshSnapshot();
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
      await refreshSnapshot();
    } catch {
      setActionError(`Could not remove ${model}.`);
    } finally {
      setDeleting(null);
    }
  };

  if (loading && !snapshot) {
    return (
      <div className="animate-state-in">
        <SettingsLoader label="Connecting to Hugging Face stack…" compact />
      </div>
    );
  }

  const installed = snapshot?.installed ?? [];
  const installedIds = new Set(installed.map((row) => row.id));
  const isSelectedInstalled = installedIds.has(selectedModel);

  return (
    <div className="space-y-6 animate-state-in">
      {!hideHeader && (
        <div className="space-y-3 pb-1">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <HuggingFaceLogo className="w-9 h-9 shrink-0 drop-shadow-sm" />
              <div>
                <h2 className="text-xl font-extrabold font-display tracking-tight text-[var(--text-primary)]">
                  Hugging Face
                </h2>
                <p className="text-xs text-[var(--text-muted)] mt-0.5 leading-snug">
                  On-device Transformer models, Hub live search, and authenticated gated downloads.
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => void refreshSnapshot()}
                disabled={loading}
                aria-label="Refresh model status"
                title="Refresh model status"
                className="w-8 h-8 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2.5 pt-1">
            <div className="flex flex-wrap items-center gap-2">
              <CardPill
                text={snapshot?.runtime_ready ? 'Runtime ready' : 'Inference stack missing'}
                tone={snapshot?.runtime_ready ? 'ok' : 'warn'}
              />
              <CardPill
                text={snapshot?.has_token ? 'HF Token configured' : 'No HF Token (Gated restricted)'}
                tone={snapshot?.has_token ? 'ok' : 'neutral'}
              />
              <CardPill
                text={isSelectedInstalled ? 'Active model cached' : 'Active model not cached'}
                tone={isSelectedInstalled ? 'ok' : 'neutral'}
              />
            </div>
            <span className="text-[11px] font-mono text-[var(--text-muted)]">
              Active: <span className="text-[var(--text-primary)] font-bold">{selectedModel || '—'}</span>
            </span>
          </div>

          {!snapshot?.has_token && (
            <div className="flex items-center justify-between gap-3 p-3 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] text-xs">
              <div className="flex items-center gap-2 min-w-0">
                <KeyRound className="w-4 h-4 text-[var(--accent-lime)] shrink-0" />
                <span className="text-[var(--text-secondary)] truncate">
                  Want to download gated models like Llama 3.1 or Gemma 2? Add your Hugging Face Token in API Keys.
                </span>
              </div>
              {onOpenKeys && (
                <button
                  type="button"
                  onClick={onOpenKeys}
                  className="px-3 py-1 rounded-full text-[10px] font-bold font-mono uppercase bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors shrink-0 cursor-pointer"
                >
                  Configure Token ↗
                </button>
              )}
            </div>
          )}
        </div>
      )}

      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)]">
              Downloaded On-Device Models ({installed.length})
            </h4>
            <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
          </div>
        </div>

        {installed.length === 0 ? (
          <div className="p-5 rounded-2xl bg-[var(--bg-app)] text-sm text-[var(--text-secondary)] leading-relaxed">
            <span className="block font-semibold text-[var(--text-primary)]">
              No models cached locally.
            </span>
            <span className="block mt-1 text-xs text-[var(--text-muted)]">
              Browse the Hub below or enter any Hugging Face repo ID to download.
            </span>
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
                    className={`w-full p-3.5 rounded-2xl text-left transition-all cursor-pointer flex flex-col justify-between min-h-[96px] border ${
                      isSelected
                        ? 'bg-[var(--accent-lime-bg)] border-[var(--accent-lime)] text-[var(--accent-lime)] font-bold'
                        : 'bg-[var(--bg-app)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                    }`}
                  >
                    <div className="flex items-start justify-between w-full">
                      <span className="text-[10px] font-mono uppercase tracking-wider opacity-60">Cached</span>
                      {isSelected && <Check className="w-4 h-4 stroke-[2.5]" />}
                    </div>
                    <div>
                      <span className="block mt-2 pr-6 text-xs font-mono font-bold truncate text-[var(--text-primary)]">
                        {model.id}
                      </span>
                      <span className="text-[10px] font-mono text-[var(--text-muted)] block mt-0.5">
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
                    className="absolute bottom-2.5 right-2.5 w-7 h-7 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--accent-danger)] hover:bg-[var(--bg-pill)] opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-all cursor-pointer disabled:opacity-50"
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
          <div className="flex items-center gap-2 p-3.5 rounded-2xl bg-[var(--accent-danger)]/10 text-xs text-[var(--accent-danger)]">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="flex-1 min-w-0 truncate font-mono">{pendingDelete}</span>
            <span className="text-[var(--text-secondary)] shrink-0">Remove from cache?</span>
            <button
              type="button"
              onClick={() => deleteModel(pendingDelete)}
              disabled={deleting !== null}
              className="px-3 py-1 rounded-full bg-[var(--accent-danger)] text-white font-bold cursor-pointer shrink-0 disabled:opacity-60"
            >
              {deleting === pendingDelete ? 'Removing…' : 'Remove'}
            </button>
            <button
              type="button"
              onClick={() => setPendingDelete(null)}
              className="px-3 py-1 rounded-full bg-[var(--bg-pill)] text-[var(--text-primary)] font-semibold cursor-pointer shrink-0"
            >
              Cancel
            </button>
          </div>
        )}
      </div>

      {pulls.length > 0 && (
        <div className="space-y-3 pt-1">
          <div>
            <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)]">
              Active & Recent Downloads
            </h4>
            <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
          </div>
          {pulls.slice(0, 5).map((pull) => {
            const isActive = pull.state === 'pulling';
            const isError = pull.state === 'error';
            const isDone = pull.state === 'success';
            return (
              <div key={pull.model} className="p-3.5 rounded-2xl bg-[var(--bg-app)] space-y-2 border border-[var(--border-subtle)]">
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
                    <span className="text-xs font-mono font-bold text-[var(--text-primary)] truncate">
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
                        className="text-[10px] font-mono font-bold uppercase text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer"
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
                      <span className="truncate">{pull.message || 'Downloading…'}</span>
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
                  <p className="text-[11px] text-[var(--text-secondary)] leading-snug">
                    {pull.message}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}

      <div className="space-y-3.5 pt-2">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
          <div>
            <h3 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)] flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
              <span>Browse Hugging Face Hub</span>
            </h3>
            <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5 mb-1.5" />
            <p className="text-[11px] text-[var(--text-muted)]">
              Real-time model discovery and direct downloads into your local cache.
            </p>
          </div>

          <div className="flex items-center gap-1.5 self-start sm:self-auto">
            <SlidersHorizontal className="w-3 h-3 text-[var(--text-muted)]" />
            <DropdownSelect
              value={selectedSort}
              options={SORTS}
              onChange={setSelectedSort}
              className="w-44"
              buttonClassName="bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] font-mono text-[var(--text-primary)]"
            />
          </div>
        </div>

        <div className="relative">
          <Search className="w-4 h-4 text-[var(--text-muted)] absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search Hugging Face models by name or org, e.g. Qwen2.5, Whisper, Llama, ViT..."
            className="w-full pl-10 pr-9 py-2.5 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] text-xs font-mono text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent-lime)]"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery('')}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap gap-1.5">
          {CATEGORIES.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => setSelectedCategory(c.id)}
              className={`px-3 py-1.5 rounded-full text-[10px] font-mono transition-colors cursor-pointer ${
                selectedCategory === c.id
                  ? 'bg-[var(--accent-lime)] text-on-accent font-bold'
                  : 'bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)]'
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>

        {isSearchingHub && hubModels.length === 0 ? (
          <div className="flex items-center justify-center p-9 gap-3 animate-state-in">
            <Loader2 className="w-6 h-6 shrink-0 animate-spin text-[var(--accent-lime)]" />
            <span className="text-sm sm:text-[15px] font-semibold text-[var(--text-secondary)]">
              Searching Hugging Face Hub…
            </span>
          </div>
        ) : hubModels.length === 0 ? (
          <div className="p-8 rounded-2xl bg-[var(--bg-app)] text-center animate-state-in">
            <p className="text-sm sm:text-base font-semibold text-[var(--text-primary)]">
              No models found matching that search.
            </p>
            <p className="text-xs text-[var(--text-muted)] mt-1">
              Try another keyword or category.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 animate-state-in">
            {hubModels.map((m) => {
              const isInstalled = installedIds.has(m.id) || m.is_downloaded;
              const isSelected = selectedModel === m.id;
              const isPulling = pulls.some((p) => p.model === m.id && p.state === 'pulling');

              return (
                <div
                  key={m.id}
                  className="p-3.5 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] hover:border-[var(--border-strong)] transition-all flex flex-col justify-between space-y-3"
                >
                  <div className="space-y-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-[10px] font-mono font-semibold px-2 py-0.5 rounded-md bg-[var(--bg-surface)] text-[var(--text-muted)] truncate">
                        {m.pipeline_tag}
                      </span>
                      {m.gated && (
                        <span className="inline-flex items-center gap-1 text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-500 shrink-0">
                          <Lock className="w-2.5 h-2.5" />
                          <span>Gated</span>
                        </span>
                      )}
                    </div>

                    <div>
                      <span className="text-xs font-mono font-bold text-[var(--text-primary)] block truncate" title={m.id}>
                        {m.id}
                      </span>
                      {m.author && (
                        <span className="text-[10px] text-[var(--text-muted)] block truncate">
                          by {m.author}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="pt-1 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5 text-[10px] font-mono text-[var(--text-muted)]">
                      <span className="flex items-center gap-1" title={`${m.downloads} downloads`}>
                        <Download className="w-2.5 h-2.5" />
                        <span>{formatCount(m.downloads)}</span>
                      </span>
                      <span className="flex items-center gap-1" title={`${m.likes} likes`}>
                        <ThumbsUp className="w-2.5 h-2.5" />
                        <span>{formatCount(m.likes)}</span>
                      </span>
                    </div>

                    {isInstalled ? (
                      <div className="flex items-center gap-1.5">
                        <span className="text-[10px] font-mono font-semibold text-[var(--accent-lime)] flex items-center gap-1">
                          <Check className="w-3 h-3 stroke-[2.5]" />
                          <span>Cached</span>
                        </span>
                        {!isSelected && (
                          <button
                            type="button"
                            onClick={() => onSelectModel(m.id)}
                            className="px-2 py-1 rounded-lg text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] cursor-pointer"
                          >
                            Select
                          </button>
                        )}
                      </div>
                    ) : isPulling ? (
                      <span className="inline-flex items-center gap-1 text-[10px] font-mono text-[var(--accent-lime)] font-bold">
                        <Loader2 className="w-3 h-3 animate-spin" />
                        <span>Pulling…</span>
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => startPull(m.id)}
                        className="flex items-center gap-1.5 px-3 py-1 rounded-xl text-[10px] font-bold bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-opacity cursor-pointer shrink-0"
                      >
                        <Download className="w-3 h-3 stroke-[2.5]" />
                        <span>Download</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        <div className="pt-2">
          <label className="text-[10px] font-mono font-bold uppercase tracking-wider text-[var(--text-muted)] block mb-1.5">
            Manual Repository ID Download
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={customModel}
              onChange={(e) => setCustomModel(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void startPull(customModel);
              }}
              placeholder="Or enter any custom repo id, e.g. meta-llama/Llama-3.2-1B"
              className="flex-1 px-3.5 py-2.5 rounded-xl bg-[var(--bg-app)] border border-[var(--border-subtle)] text-xs font-mono text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent-lime)]"
            />
            <button
              type="button"
              onClick={() => startPull(customModel)}
              disabled={!customModel.trim()}
              className="px-4 py-2.5 rounded-xl text-xs font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer shrink-0"
            >
              Download
            </button>
          </div>
        </div>
      </div>

      {actionError && (
        <div className="p-3.5 rounded-2xl bg-[var(--accent-danger)]/10 text-xs text-[var(--accent-danger)] flex items-start gap-2 border border-[var(--accent-danger)]/20">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span className="leading-relaxed">{actionError}</span>
        </div>
      )}
    </div>
  );
};
