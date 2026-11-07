import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RefreshCw,
  Trash2,
} from 'lucide-react';

interface SecretEntry {
  name: string;
  label: string;
  used_by: string;
  docs_url: string;
  configured: boolean;
  source: 'environment' | 'settings' | 'none';
  preview: string | null;
}

interface SecretsResponse {
  keys: SecretEntry[];
  storage: string;
}

const STATUS_TEXT: Record<SecretEntry['source'], string> = {
  settings: 'Saved in dashboard',
  environment: 'From environment',
  none: 'Not configured',
};

const STATUS_CLASS: Record<SecretEntry['source'], string> = {
  settings: 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]',
  environment: 'bg-[var(--bg-pill)] text-[var(--text-secondary)]',
  none: 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]',
};

/**
 * Provider credentials for the optional cloud APIs. Values are write-only: the
 * backend reports whether a key is configured and where it came from, never the key
 * itself, so nothing here can display or copy a stored secret.
 *
 * `compact` drops the heading and per-key copy so onboarding can lay the fields out
 * as a two-column grid of bare inputs.
 */
export const ApiKeysPanel: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const [keys, setKeys] = useState<SecretEntry[]>([]);
  const [storage, setStorage] = useState('');
  const [loading, setLoading] = useState(true);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [visible, setVisible] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState<Record<string, boolean>>({});
  const [feedback, setFeedback] = useState<{ ok: boolean; text: string } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const resp = await fetch('/api/v1/settings/secrets', { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as SecretsResponse;
      setKeys(data.keys ?? []);
      setStorage(data.storage ?? '');
    } catch {
      setFeedback({ ok: false, text: 'Could not read credential status from the backend.' });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const applyResult = (data: { keys?: SecretEntry[]; message?: string }) => {
    if (data.keys) setKeys(data.keys);
    setFeedback({ ok: true, text: data.message || 'Saved.' });
    window.setTimeout(() => setFeedback(null), 3200);
  };

  const save = async (name: string) => {
    const value = (drafts[name] ?? '').trim();
    if (!value) {
      setFeedback({ ok: false, text: 'Paste a key first, or use Forget to remove a saved one.' });
      return;
    }
    setBusy((prev) => ({ ...prev, [name]: true }));
    try {
      const resp = await fetch(`/api/v1/settings/secrets/${encodeURIComponent(name)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ value }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setFeedback({ ok: false, text: data.detail || `Could not save the key (HTTP ${resp.status}).` });
        return;
      }
      setDrafts((prev) => ({ ...prev, [name]: '' }));
      applyResult(data);
    } catch {
      setFeedback({ ok: false, text: 'Backend offline — the key was not saved.' });
    } finally {
      setBusy((prev) => ({ ...prev, [name]: false }));
    }
  };

  const forget = async (name: string) => {
    setBusy((prev) => ({ ...prev, [name]: true }));
    try {
      const resp = await fetch(`/api/v1/settings/secrets/${encodeURIComponent(name)}`, {
        method: 'DELETE',
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setFeedback({ ok: false, text: data.detail || `Could not forget the key (HTTP ${resp.status}).` });
        return;
      }
      applyResult(data);
    } catch {
      setFeedback({ ok: false, text: 'Backend offline — nothing was changed.' });
    } finally {
      setBusy((prev) => ({ ...prev, [name]: false }));
    }
  };

  if (compact) {
    return (
      <div className="space-y-2.5">
        {feedback && (
          <span
            className={`flex items-center gap-1.5 text-[11px] font-semibold ${
              feedback.ok ? 'text-[var(--accent-lime)]' : 'text-[var(--accent-danger)]'
            }`}
          >
            {feedback.ok ? (
              <Check className="w-3.5 h-3.5 stroke-[2.5]" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 stroke-[2.5]" />
            )}
            {feedback.text}
          </span>
        )}

        {loading && keys.length === 0 ? (
          <span className="flex items-center gap-2 text-[11px] font-mono text-[var(--text-muted)]">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Reading credential status…
          </span>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {keys.map((entry) => {
              const shown = visible[entry.name] ?? false;
              const working = busy[entry.name] ?? false;
              return (
                <div key={entry.name} className="p-3.5 rounded-2xl bg-[var(--bg-app)]">
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <label
                      htmlFor={`onboarding-key-${entry.name}`}
                      className="text-[11px] font-bold text-[var(--text-primary)] truncate"
                    >
                      {entry.label}
                    </label>
                    <span
                      className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold whitespace-nowrap ${STATUS_CLASS[entry.source]}`}
                    >
                      {STATUS_TEXT[entry.source]}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="relative flex-1">
                      <input
                        id={`onboarding-key-${entry.name}`}
                        type={shown ? 'text' : 'password'}
                        value={drafts[entry.name] ?? ''}
                        onChange={(e) =>
                          setDrafts((prev) => ({ ...prev, [entry.name]: e.target.value }))
                        }
                        placeholder={entry.configured ? 'Replace saved key' : 'Paste key'}
                        autoComplete="off"
                        spellCheck={false}
                        className="w-full px-3.5 py-2.5 pr-9 rounded-xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => setVisible((prev) => ({ ...prev, [entry.name]: !shown }))}
                        aria-label={`Toggle ${entry.label} key visibility`}
                        className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                      >
                        {shown ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() => void save(entry.name)}
                      disabled={working}
                      aria-label={`Save ${entry.label}`}
                      title={`Save ${entry.label}`}
                      className="w-9 h-9 shrink-0 rounded-xl flex items-center justify-center bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer disabled:opacity-60"
                    >
                      {working ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Check className="w-4 h-4 stroke-[2.5]" />
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="p-4 rounded-2xl bg-[var(--bg-app)]">
        <span className="flex items-center gap-2 text-xs font-bold text-[var(--text-primary)]">
          <KeyRound className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />
          Provider credentials
        </span>
        <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-snug">
          Saved keys are written to <span className="font-mono">{storage || 'data/settings/secrets.json'}</span>{' '}
          with owner-only permissions and are never sent back to the browser. A saved key
          overrides <span className="font-mono">.env</span>; Forget restores the .env value.
          Every provider here is optional — local Ollama and the offline engine need no key.
        </p>
        <div className="flex items-center gap-2 mt-3">
          <button
            onClick={() => void load()}
            disabled={loading}
            className="px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors flex items-center gap-1.5 cursor-pointer disabled:opacity-60"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          {feedback && (
            <span
              className={`flex items-center gap-1.5 text-[11px] font-semibold ${
                feedback.ok ? 'text-[var(--accent-lime)]' : 'text-[var(--accent-danger)]'
              }`}
            >
              {feedback.ok ? (
                <Check className="w-3.5 h-3.5 stroke-[2.5]" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 stroke-[2.5]" />
              )}
              {feedback.text}
            </span>
          )}
        </div>
      </div>

      {loading && keys.length === 0 ? (
        <div className="flex items-center gap-2 text-[11px] font-mono text-[var(--text-muted)] p-4">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          Reading credential status…
        </div>
      ) : (
        keys.map((entry) => {
          const shown = visible[entry.name] ?? false;
          const working = busy[entry.name] ?? false;
          return (
            <div key={entry.name} className="p-4 rounded-2xl bg-[var(--bg-app)] space-y-3">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <span className="text-xs font-bold text-[var(--text-primary)] block">
                    {entry.label}
                  </span>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5 leading-snug">
                    {entry.used_by}
                  </p>
                </div>
                <span
                  className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold whitespace-nowrap ${STATUS_CLASS[entry.source]}`}
                >
                  {STATUS_TEXT[entry.source]}
                  {entry.preview ? ` · ${entry.preview}` : ''}
                </span>
              </div>

              <div className="relative">
                <input
                  type={shown ? 'text' : 'password'}
                  value={drafts[entry.name] ?? ''}
                  onChange={(e) =>
                    setDrafts((prev) => ({ ...prev, [entry.name]: e.target.value }))
                  }
                  placeholder={entry.configured ? 'Paste a new key to replace the saved one' : 'Paste your API key'}
                  autoComplete="off"
                  spellCheck={false}
                  className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none pr-10"
                />
                <button
                  type="button"
                  onClick={() => setVisible((prev) => ({ ...prev, [entry.name]: !shown }))}
                  aria-label={`Toggle ${entry.label} key visibility`}
                  className="absolute right-3.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  {shown ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => void save(entry.name)}
                  disabled={working}
                  className="px-4 py-2 rounded-full text-[11px] font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer disabled:opacity-60 flex items-center gap-1.5"
                >
                  {working ? <Loader2 className="w-3 h-3 animate-spin" /> : <Check className="w-3 h-3 stroke-[2.5]" />}
                  Save key
                </button>
                <button
                  onClick={() => void forget(entry.name)}
                  disabled={working || entry.source !== 'settings'}
                  title={
                    entry.source === 'settings'
                      ? 'Remove the dashboard copy'
                      : 'No dashboard copy to remove'
                  }
                  className="px-3 py-2 rounded-full text-[11px] font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--accent-danger)] transition-colors cursor-pointer disabled:opacity-40 flex items-center gap-1.5"
                >
                  <Trash2 className="w-3 h-3" />
                  Forget
                </button>
                <a
                  href={entry.docs_url}
                  target="_blank"
                  rel="noreferrer"
                  className="ml-auto text-[10px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
                >
                  Get a key ↗
                </a>
              </div>
            </div>
          );
        })
      )}
    </div>
  );
};
