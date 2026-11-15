import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Clock,
  Check,
  Loader2,
  Play,
  RotateCw,
  ServerCrash,
  Terminal,
} from 'lucide-react';
import {
  fetchSupervisorStatus,
  restartBackend,
  restartOllama,
  startBackend,
  startOllama,
  type SupervisorStatus,
} from '../../utils/system';
import { playBackendStartedVoice, playBackendRestartedVoice } from '../../utils/credoVoice';

interface EngineRecoveryPanelProps {
  /** Reports the probed backend state upwards so the shell can react. */
  onStatusChange?: (backendOnline: boolean, ollamaOnline: boolean) => void;
  /** Ollama address to pass to the backend fallback route. */
  ollamaBaseUrl?: string;
  /**
   * Which background the panel sits on: `surface` inside a card or modal, `page`
   * straight on the app background. The panel inverts its own fill so it never
   * disappears into whatever is behind it.
   */
  variant?: 'surface' | 'page';
}

type Busy = null | 'backend-start' | 'backend-restart' | 'ollama-start' | 'ollama-restart';

const POLL_MS = 5000;

/**
 * Start/restart controls for the two processes that run outside the browser.
 *
 * The panel probes the supervisor directly instead of going through the backend,
 * because it has to stay usable precisely when the backend is down.
 */
export const EngineRecoveryPanel: React.FC<EngineRecoveryPanelProps> = ({
  onStatusChange,
  ollamaBaseUrl,
  variant = 'surface',
}) => {
  const [status, setStatus] = useState<SupervisorStatus | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const [showLog, setShowLog] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    let timer: number | null = null;
    if (busy !== null) {
      setElapsedSeconds(0);
      timer = window.setInterval(() => {
        setElapsedSeconds((s) => s + 1);
      }, 1000);
    } else {
      setElapsedSeconds(0);
    }
    return () => {
      if (timer) clearInterval(timer);
    };
  }, [busy]);

  const onStatusChangeRef = useRef(onStatusChange);
  useEffect(() => {
    onStatusChangeRef.current = onStatusChange;
  }, [onStatusChange]);

  const refresh = useCallback(async () => {
    try {
      const next = await fetchSupervisorStatus();
      setStatus(next);
      onStatusChangeRef.current?.(next.backend.reachable, next.ollama.running);
    } catch {
    }
  }, []);

  useEffect(() => {
    refresh();
    const interval = setInterval(refresh, POLL_MS);
    return () => clearInterval(interval);
  }, [refresh]);

  const run = async (kind: Exclude<Busy, null>) => {
    setBusy(kind);
    setNote(null);
    try {
      const result =
        kind === 'backend-start'
          ? await startBackend()
          : kind === 'backend-restart'
            ? await restartBackend()
            : kind === 'ollama-restart'
              ? await restartOllama(ollamaBaseUrl)
              : await startOllama(ollamaBaseUrl);
      setNote({ ok: result.ok, text: result.message });
      if (result.ok) {
        if (kind === 'backend-restart') {
          void playBackendRestartedVoice();
        } else if (kind === 'backend-start') {
          void playBackendStartedVoice();
        }
      }
      await refresh();
    } finally {
      setBusy(null);
    }
  };

  const backendOnline = status?.backend.reachable ?? null;
  const ollamaOnline = status?.ollama.running ?? null;
  const anyBusy = busy !== null;

  const backendRestarting = busy === 'backend-restart' || status?.backend.operation === 'restarting';
  const backendStarting = busy === 'backend-start' || status?.backend.operation === 'starting';
  const ollamaRestarting = busy === 'ollama-restart' || status?.ollama.operation === 'restarting';
  const ollamaStarting = busy === 'ollama-start' || status?.ollama.operation === 'starting';

  const stateChip = (online: boolean | null, isRestarting: boolean, isStarting: boolean) => {
    if (isRestarting) {
      return { label: 'Restarting...', cls: 'text-[var(--accent-orange)]', Icon: Loader2, spin: true };
    }
    if (isStarting) {
      return { label: 'Starting...', cls: 'text-[var(--accent-orange)]', Icon: Loader2, spin: true };
    }
    if (online === null) {
      return { label: 'Checking', cls: 'text-[var(--text-muted)]', Icon: Loader2, spin: true };
    }
    return online
      ? { label: 'Running', cls: 'text-[var(--accent-lime)]', Icon: Check, spin: false }
      : { label: 'Offline', cls: 'text-[var(--accent-danger)]', Icon: AlertTriangle, spin: false };
  };

  const backendChip = stateChip(backendOnline, backendRestarting, backendStarting);
  const ollamaChip = stateChip(ollamaOnline, ollamaRestarting, ollamaStarting);
  const panelBg =
    variant === 'page' ? 'bg-[var(--bg-surface)]' : 'bg-[var(--bg-app)]';
  const rowBg =
    variant === 'page' ? 'bg-[var(--bg-app)]' : 'bg-[var(--bg-surface)]';

  return (
    <div className="space-y-3">
      <div className={`p-4 rounded-2xl ${panelBg} space-y-3`}>
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="text-xs font-bold text-[var(--text-primary)] flex items-center gap-2">
              <ServerCrash className="w-4 h-4 text-[var(--accent-orange)]" />
              Local services
            </span>
            <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-relaxed">
              Credo runs as two local processes. If either stopped, start it again from here —
              no terminal needed.
            </p>
          </div>
          <button
            onClick={refresh}
            disabled={anyBusy}
            aria-label="Re-check local services"
            className="shrink-0 flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] transition-colors disabled:opacity-60 cursor-pointer"
          >
            <RotateCw className="w-3 h-3" />
            <span>Re-check</span>
          </button>
        </div>

        <div className="space-y-2">
          <div className={`flex items-center justify-between gap-3 px-3.5 py-2.5 rounded-xl ${rowBg}`}>
            <div className="min-w-0">
              <span className="text-xs font-bold text-[var(--text-primary)] block">
                Credo backend
              </span>
              <span className="text-[10px] font-mono text-[var(--text-muted)] truncate block">
                {status?.backend.command ?? 'port 8000'}
              </span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <span
                className={`text-[10px] font-mono uppercase tracking-wider flex items-center gap-1 ${backendChip.cls}`}
              >
                <backendChip.Icon
                  className={`w-3 h-3 ${backendChip.spin ? 'animate-spin' : ''}`}
                />
                {backendChip.label}
              </span>
              <button
                onClick={() => run(backendOnline ? 'backend-restart' : 'backend-start')}
                disabled={anyBusy}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-opacity disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
              >
                {anyBusy && busy?.startsWith('backend') ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : backendOnline ? (
                  <RotateCw className="w-3 h-3" />
                ) : (
                  <Play className="w-3 h-3" />
                )}
                <span>
                  {backendRestarting
                    ? 'Restarting...'
                    : backendStarting
                      ? 'Starting...'
                      : backendOnline
                        ? 'Restart'
                        : 'Start'}
                </span>
              </button>
            </div>
          </div>

          <div className={`flex items-center justify-between gap-3 px-3.5 py-2.5 rounded-xl ${rowBg}`}>
            <div className="min-w-0">
              <span className="text-xs font-bold text-[var(--text-primary)] block">Ollama</span>
              <span className="text-[10px] font-mono text-[var(--text-muted)] truncate block">
                {status?.ollama.base_url ?? ollamaBaseUrl ?? 'http://localhost:11434'}
              </span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <span
                className={`text-[10px] font-mono uppercase tracking-wider flex items-center gap-1 ${ollamaChip.cls}`}
              >
                <ollamaChip.Icon className={`w-3 h-3 ${ollamaChip.spin ? 'animate-spin' : ''}`} />
                {ollamaChip.label}
              </span>
              <button
                onClick={() => run(ollamaOnline ? 'ollama-restart' : 'ollama-start')}
                disabled={anyBusy}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
              >
                {anyBusy && busy?.startsWith('ollama') ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : ollamaOnline ? (
                  <RotateCw className="w-3 h-3" />
                ) : (
                  <Play className="w-3 h-3" />
                )}
                <span>
                  {ollamaRestarting
                    ? 'Restarting...'
                    : ollamaStarting
                      ? 'Starting...'
                      : ollamaOnline
                        ? 'Restart'
                        : 'Start'}
                </span>
              </button>
            </div>
          </div>
        </div>

        {(backendRestarting || backendStarting || ollamaRestarting || ollamaStarting) && (
          <div className={`p-3.5 rounded-xl ${rowBg} border border-[var(--border-subtle)] space-y-2 animate-fade-in`}>
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-2 font-bold text-[var(--text-primary)]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-lime)]" />
                {backendRestarting
                  ? 'Restarting Credo Backend'
                  : backendStarting
                    ? 'Starting Credo Backend'
                    : ollamaRestarting
                      ? 'Restarting Ollama Daemon'
                      : 'Starting Ollama Daemon'}
              </span>
              <span className="flex items-center gap-1 font-mono text-[10px] text-[var(--text-muted)]">
                <Clock className="w-3 h-3 text-[var(--accent-lime)]" />
                <span>{elapsedSeconds}s elapsed</span>
              </span>
            </div>

            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              {backendRestarting
                ? elapsedSeconds < 3
                  ? 'Step 1/3: Terminating in-flight workers and releasing port 8000...'
                  : elapsedSeconds < 7
                    ? 'Step 2/3: Launching Python uvicorn server with UTF-8 encoding...'
                    : 'Step 3/3: Probing http://127.0.0.1:8000/health for readiness...'
                : backendStarting
                  ? elapsedSeconds < 4
                    ? 'Step 1/2: Spawning backend process...'
                    : 'Step 2/2: Waiting for http://127.0.0.1:8000/health to respond...'
                : ollamaRestarting
                  ? elapsedSeconds < 3
                    ? 'Step 1/3: Terminating active Ollama processes and freeing port 11434...'
                    : elapsedSeconds < 6
                      ? 'Step 2/3: Spawning background "ollama serve" daemon...'
                      : 'Step 3/3: Probing http://localhost:11434/api/version...'
                  : 'Step 1/2: Launching Ollama daemon...'}
            </p>

            <div className="w-full bg-[var(--bg-surface)] h-1.5 rounded-full overflow-hidden">
              <div
                className="h-full bg-[var(--accent-lime)] rounded-full transition-all duration-300"
                style={{
                  width: `${Math.min(95, Math.max(15, elapsedSeconds * 12))}%`,
                }}
              />
            </div>
          </div>
        )}

        {note && (
          <div
            className={`p-3 rounded-xl text-[11px] flex items-start gap-2 leading-relaxed ${
              note.ok
                ? 'bg-[var(--accent-lime)]/10 text-[var(--text-secondary)]'
                : 'bg-[var(--accent-danger)]/10 text-[var(--accent-danger)]'
            }`}
          >
            {note.ok ? (
              <Check className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[var(--accent-lime)]" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            )}
            <span>{note.text}</span>
          </div>
        )}

        {status?.log ? (
          <div>
            <button
              onClick={() => setShowLog((prev) => !prev)}
              className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <Terminal className="w-3 h-3" />
              {showLog ? 'Hide process log' : 'Show process log'}
            </button>
            {showLog && (
              <pre className={`mt-2 max-h-40 overflow-auto p-3 rounded-xl ${rowBg} text-[10px] font-mono text-[var(--text-secondary)] whitespace-pre-wrap break-words`}>
                {status.log}
              </pre>
            )}
          </div>
        ) : null}
      </div>
    </div>
  );
};
