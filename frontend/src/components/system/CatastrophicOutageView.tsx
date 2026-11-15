import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CredoLogo } from '../common/CredoLogo';
import {
  Settings,
  RefreshCw,
  ServerCrash,
  Terminal,
  ShieldAlert,
  Wrench,
  RotateCw,
  Cpu,
  Loader2,
  Check,
  X,
  ChevronRight,
} from 'lucide-react';
import {
  fetchSupervisorStatus,
  startBackend,
  restartBackend,
  restartOllama,
  type SupervisorStatus,
} from '../../utils/system';
import { playRecoveryModeVoice, playBackendRestartedVoice } from '../../utils/credoVoice';

export type OutageErrorType =
  | 'backend_offline'
  | 'ollama_offline'
  | 'pipeline_stall'
  | 'generic';

interface CatastrophicOutageViewProps {
  title?: string;
  reason?: string;
  errorCode?: string;
  errorType?: OutageErrorType;
  ollamaBaseUrl?: string;
  onOpenSettings: () => void;
  onRetry?: () => void | Promise<void>;
  onSuccess?: () => void;
}

interface LogEntry {
  id: string;
  time: string;
  text: string;
  level: 'info' | 'warn' | 'success' | 'error';
}

const MAX_PROBES_BEFORE_AUTO_REMEDY = 4;
const PROBE_INTERVAL_MS = 3000;

export const CatastrophicOutageView: React.FC<CatastrophicOutageViewProps> = ({
  title = "We'll be back shortly.",
  reason = 'The Credo API verification backend service is currently offline or unreachable on port 8000.',
  errorCode = 'ERR_BACKEND_OFFLINE',
  errorType = 'backend_offline',
  ollamaBaseUrl,
  onOpenSettings,
  onRetry,
  onSuccess,
}) => {
  const [attemptCount, setAttemptCount] = useState(1);
  const [isRetrying, setIsRetrying] = useState(false);
  const [isRemedying, setIsRemedying] = useState(false);
  const [isRecoveryModalOpen, setIsRecoveryModalOpen] = useState(false);
  const [remedyElapsed, setRemedyElapsed] = useState(0);
  const [remedyStage, setRemedyStage] = useState<
    'probing' | 'diagnosing' | 'restarting' | 'verifying' | 'resolved' | 'exhausted'
  >('probing');
  const [autoFixTriggered, setAutoFixTriggered] = useState(false);
  const [logs, setLogs] = useState<LogEntry[]>(() => [
    {
      id: '0',
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      text: `Critical failure detected: ${errorCode} - Service unreachable on target socket.`,
      level: 'error',
    },
  ]);

  const isRemedyingRef = useRef(isRemedying);
  isRemedyingRef.current = isRemedying;

  const addLog = useCallback((text: string, level: LogEntry['level'] = 'info') => {
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    setLogs((prev) => [...prev.slice(-10), { id: `${Date.now()}-${Math.random()}`, time, text, level }]);
  }, []);

  useEffect(() => {
    void playRecoveryModeVoice();
  }, []);

  useEffect(() => {
    let timer: number | null = null;
    if (isRemedying) {
      setRemedyElapsed(0);
      timer = window.setInterval(() => {
        setRemedyElapsed((s) => s + 1);
      }, 1000);
    }
    return () => {
      if (timer) clearInterval(timer);
    };
  }, [isRemedying]);

  const executeRemedy = useCallback(
    async (isAutomated = false) => {
      if (isRemedyingRef.current) return;
      setIsRemedying(true);

      if (isAutomated) {
        addLog(
          `Connection failed ${MAX_PROBES_BEFORE_AUTO_REMEDY} times. Auto-initiating remediation for ${errorType}...`,
          'warn'
        );
      } else {
        addLog(`Applying targeted remediation for ${errorType}...`, 'warn');
      }

      try {
        if (errorType === 'backend_offline') {
          setRemedyStage('diagnosing');
          addLog('Step 1/3: Checking process supervisor status...', 'info');

          let supervisor: SupervisorStatus | null = null;
          try {
            supervisor = await fetchSupervisorStatus();
          } catch {
            addLog('Supervisor status endpoint unavailable. Operating in standalone mode.', 'info');
          }

          setRemedyStage('restarting');
          if (supervisor && !supervisor.backend.reachable && supervisor.backend.pid === null) {
            addLog('Step 2/3: Backend daemon is stopped. Starting process...', 'info');
            const res = await startBackend();
            addLog(res.message, res.ok ? 'info' : 'warn');
          } else {
            addLog('Step 2/3: Applying last resort measure: restarting Credo backend server...', 'warn');
            const res = await restartBackend();
            addLog(res.message, res.ok ? 'info' : 'warn');
          }

          setRemedyStage('verifying');
          addLog('Step 3/3: Waiting for health check on http://127.0.0.1:8000/health...', 'info');

          let restored = false;
          for (let i = 0; i < 8; i++) {
            await new Promise((r) => setTimeout(r, 1500));
            try {
              const resp = await fetch('/health', { cache: 'no-store' });
              if (resp.ok) {
                restored = true;
                break;
              }
            } catch {
            }
          }

          if (restored) {
            setRemedyStage('resolved');
            void playBackendRestartedVoice();
            addLog('Success: Credo backend is online and responding!', 'success');
            onSuccess?.();
            if (onRetry) await onRetry();
          } else {
            setRemedyStage('exhausted');
            addLog(
              'Backend restart dispatched, but health check is not yet responding. Check Settings → Processes.',
              'error'
            );
          }
        } else if (errorType === 'ollama_offline') {
          setRemedyStage('restarting');
          addLog('Remediation: Restarting Ollama inference daemon...', 'warn');
          const res = await restartOllama(ollamaBaseUrl);
          addLog(res.message, res.ok ? 'info' : 'warn');

          setRemedyStage('verifying');
          addLog('Verifying local LLM connectivity...', 'info');
          if (onRetry) await onRetry();
          setRemedyStage('probing');
        } else {
          setRemedyStage('diagnosing');
          addLog('Refreshing connection socket...', 'info');
          if (onRetry) await onRetry();
          setRemedyStage('probing');
        }
      } catch (err: any) {
        setRemedyStage('exhausted');
        addLog(`Remediation exception: ${err?.message || 'Unknown error occurred'}`, 'error');
      } finally {
        setIsRemedying(false);
      }
    },
    [addLog, errorType, ollamaBaseUrl, onRetry, onSuccess]
  );

  const handleManualRetry = async () => {
    if (!onRetry || isRetrying || isRemedying) return;
    setIsRetrying(true);
    addLog('Manual ping requested for http://127.0.0.1:8000/health...', 'info');
    try {
      await onRetry();
    } finally {
      setTimeout(() => setIsRetrying(false), 600);
    }
  };

  useEffect(() => {
    const probeTimer = setInterval(async () => {
      if (isRemedyingRef.current || remedyStage === 'resolved') return;

      try {
        if (onRetry) await onRetry();
      } catch {
      }

      setAttemptCount((prev) => {
        const next = prev + 1;
        if (next >= MAX_PROBES_BEFORE_AUTO_REMEDY && !autoFixTriggered) {
          setAutoFixTriggered(true);
          executeRemedy(true);
        } else if (next < MAX_PROBES_BEFORE_AUTO_REMEDY) {
          addLog(`Probe ${next}/${MAX_PROBES_BEFORE_AUTO_REMEDY}: Port 8000 unreachable.`, 'info');
        }
        return next;
      });
    }, PROBE_INTERVAL_MS);

    return () => clearInterval(probeTimer);
  }, [autoFixTriggered, executeRemedy, onRetry, remedyStage, addLog]);

  const remedyActionLabel =
    errorType === 'backend_offline'
      ? 'Restart Backend (Last Resort)'
      : errorType === 'ollama_offline'
      ? 'Restart Ollama Service'
      : 'Auto-Remediate';

  return (
    <>
      {/* BSOD Main Screen - Restored to original spacious sizes */}
      <div className="fixed inset-0 z-[45] bg-[var(--bg-app)] text-[var(--text-primary)] flex flex-col justify-between p-6 sm:p-12 md:p-16 select-none overflow-y-auto animate-fade-in font-sans">
        {/* Top Header */}
        <div className="flex items-center justify-between w-full max-w-5xl mx-auto">
          <CredoLogo size="lg" />

          {/* System Outage Chip: No borders, no transparency, proper colors */}
          <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono font-semibold bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]">
            <span className="w-1.5 h-1.5 rounded-full bg-current shrink-0" />
            <ShieldAlert className="w-3.5 h-3.5" />
            <span>System Outage</span>
          </span>
        </div>

        {/* Main BSOD Content */}
        <div className="w-full max-w-4xl mx-auto my-auto space-y-6 py-6">
          <div className="space-y-4">
            <div className="text-5xl sm:text-6xl font-mono font-bold text-[var(--accent-danger)] tracking-tighter">
              :(
            </div>
            <h1 className="text-3xl sm:text-5xl lg:text-6xl font-black font-display tracking-tight text-[var(--text-primary)]">
              {title}
            </h1>
            <p className="text-base sm:text-lg text-[var(--text-secondary)] max-w-2xl leading-relaxed">
              Credo encountered a critical communication failure with its Python verification backend.
              The forensic engine cannot ingest media or compute veracity scores until the service is restored.
            </p>
          </div>

          {/* Simple Reason Block: Clean, prominent, and clickable to open recovery popup */}
          <div className="pt-2 space-y-3">
            <button
              type="button"
              onClick={() => setIsRecoveryModalOpen(true)}
              className="w-full max-w-2xl text-left p-4 rounded-2xl bg-[var(--bg-surface)] hover:bg-[var(--bg-pill)] transition-all cursor-pointer group flex items-start justify-between gap-3 shadow-sm"
              title="Click to view diagnostics and automated recovery options"
            >
              <div className="space-y-1 min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)] font-semibold">
                    Stop Code & Reason
                  </span>
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]">
                    {errorCode}
                  </span>
                </div>
                <p className="text-sm font-mono font-semibold text-[var(--text-primary)] leading-snug">
                  {reason}
                </p>
                <div className="flex items-center gap-2 pt-1 text-xs text-[var(--accent-lime)] font-semibold">
                  <span>Click for diagnostics & recovery</span>
                  <ChevronRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
                </div>
              </div>
            </button>

            {/* Quick Actions Row */}
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={() => setIsRecoveryModalOpen(true)}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--accent-lime)] text-[var(--text-on-accent)] font-display font-bold text-xs sm:text-sm shadow-md hover:opacity-95 active:scale-95 transition-all cursor-pointer"
              >
                <Wrench className="w-4 h-4" />
                <span>System Recovery</span>
              </button>

              <button
                type="button"
                onClick={handleManualRetry}
                disabled={isRetrying || isRemedying}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-full bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-xs font-semibold text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isRetrying ? 'animate-spin' : ''}`} />
                <span>Retry Connection</span>
              </button>

              <span className="text-xs text-[var(--text-muted)] flex items-center gap-1.5">
                <RefreshCw className={`w-3 h-3 text-[var(--accent-lime)] ${isRetrying ? 'animate-spin' : ''}`} />
                Auto-checking every 3s
              </span>
            </div>
          </div>
        </div>

        {/* Bottom Footer Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 w-full max-w-5xl mx-auto pt-6 border-t border-[var(--border-subtle)]">
          <div className="flex items-center gap-2 text-xs font-mono text-[var(--text-muted)]">
            <Terminal className="w-3.5 h-3.5" />
            <span>Credo Platform · Emergency Recovery Mode</span>
          </div>

          <button
            type="button"
            onClick={onOpenSettings}
            className="flex items-center gap-2.5 px-5 py-3 rounded-2xl bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] font-display font-bold text-xs sm:text-sm shadow-sm transition-all cursor-pointer"
            title="Open Settings → Processes"
          >
            <Settings className="w-4 h-4 text-[var(--accent-lime)]" />
            <span>Manage Processes (Settings → Processes)</span>
          </button>
        </div>
      </div>

      {/* Recovery Card Modal Popup */}
      {isRecoveryModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-black/60 backdrop-blur-md select-none animate-modal-overlay-in font-sans"
          onClick={() => setIsRecoveryModalOpen(false)}
        >
          <div
            className="w-full max-w-2xl rounded-3xl bg-[var(--bg-surface)] shadow-2xl overflow-hidden flex flex-col p-5 sm:p-6 space-y-4 animate-modal-panel-in"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="flex items-center justify-between pb-1">
              <div className="flex items-center gap-2.5">
                <ServerCrash className="w-5 h-5 text-[var(--accent-danger)] stroke-[2]" />
                <h3 className="text-sm sm:text-base font-bold font-display text-[var(--text-primary)]">
                  Engine Diagnostics & Auto-Recovery
                </h3>
              </div>
              <button
                onClick={() => setIsRecoveryModalOpen(false)}
                aria-label="Close recovery popup"
                className="w-8 h-8 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                <X className="w-4 h-4 stroke-[2]" />
              </button>
            </div>

            {/* Diagnostic Details Block */}
            <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)] font-medium">Endpoint</span>
                <span className="font-mono text-[var(--accent-lime)] font-semibold">http://127.0.0.1:8000/health</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)] font-medium">Error Code</span>
                <span className="font-mono text-[var(--accent-danger)] font-bold">{errorCode}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)] font-medium">Failure Category</span>
                <span className="font-mono text-[var(--text-primary)] font-semibold">{errorType}</span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed pt-1">
                {reason}
              </p>
            </div>

            {/* Staged Recovery Measure Stepper */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[10px] uppercase font-mono tracking-wider text-[var(--text-muted)] font-bold">
                <span>Remediation Protocol:</span>
                {isRemedying && (
                  <span className="text-[var(--accent-orange)] flex items-center gap-1 font-mono font-bold">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    Executing · {remedyElapsed}s
                  </span>
                )}
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div
                  className={`p-2.5 rounded-2xl flex flex-col items-center text-center transition-colors ${
                    remedyStage === 'probing'
                      ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)] font-bold'
                      : 'bg-[var(--bg-app)] text-[var(--text-secondary)]'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs">
                    <RefreshCw className={`w-3.5 h-3.5 ${remedyStage === 'probing' ? 'animate-spin' : ''}`} />
                    <span>1. Probe</span>
                  </div>
                  <span className="text-[10px] font-mono mt-0.5 opacity-80">
                    {attemptCount < MAX_PROBES_BEFORE_AUTO_REMEDY
                      ? `${attemptCount}/${MAX_PROBES_BEFORE_AUTO_REMEDY} retries`
                      : 'Complete'}
                  </span>
                </div>

                <div
                  className={`p-2.5 rounded-2xl flex flex-col items-center text-center transition-colors ${
                    remedyStage === 'diagnosing'
                      ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)] font-bold'
                      : 'bg-[var(--bg-app)] text-[var(--text-secondary)]'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs">
                    <Cpu className="w-3.5 h-3.5" />
                    <span>2. Diagnose</span>
                  </div>
                  <span className="text-[10px] font-mono mt-0.5 opacity-80">Supervisor</span>
                </div>

                <div
                  className={`p-2.5 rounded-2xl flex flex-col items-center text-center transition-colors ${
                    remedyStage === 'restarting'
                      ? 'bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] font-bold'
                      : remedyStage === 'resolved'
                      ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)] font-bold'
                      : 'bg-[var(--bg-app)] text-[var(--text-secondary)]'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs">
                    {remedyStage === 'resolved' ? (
                      <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                    ) : (
                      <RotateCw className={`w-3.5 h-3.5 ${remedyStage === 'restarting' ? 'animate-spin' : ''}`} />
                    )}
                    <span>3. Restart</span>
                  </div>
                  <span className="text-[10px] font-mono mt-0.5 opacity-80">Last resort</span>
                </div>
              </div>
            </div>

            {/* Live Remediation Console */}
            <div className="rounded-2xl bg-[var(--bg-app)] p-3 max-h-28 overflow-y-auto space-y-1.5 text-[11px] font-mono select-text">
              {logs.map((log) => (
                <div key={log.id} className="flex items-start gap-2 leading-relaxed">
                  <span className="text-[var(--text-muted)] text-[10px] shrink-0">{log.time}</span>
                  <span
                    className={`px-1.5 py-0.2 rounded-full text-[9px] font-bold shrink-0 ${
                      log.level === 'error'
                        ? 'bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]'
                        : log.level === 'warn'
                        ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
                        : log.level === 'success'
                        ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                        : 'bg-[var(--bg-pill)] text-[var(--text-secondary)]'
                    }`}
                  >
                    {log.level.toUpperCase()}
                  </span>
                  <span className="text-[var(--text-secondary)] break-words">
                    {log.text}
                  </span>
                </div>
              ))}
            </div>

            {/* Action Buttons in Modal */}
            <div className="pt-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)]">
                <RefreshCw
                  className={`w-3 h-3 text-[var(--accent-lime)] ${
                    isRetrying || (!isRemedying && remedyStage !== 'resolved') ? 'animate-spin' : ''
                  }`}
                />
                <span>
                  {isRemedying
                    ? `Executing ${remedyStage}...`
                    : `Auto-probing every 3s · Check #${attemptCount}`}
                </span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleManualRetry}
                  disabled={isRetrying || isRemedying}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-xs font-semibold text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-50"
                  title="Ping backend endpoint immediately"
                >
                  <RefreshCw className={`w-3 h-3 ${isRetrying ? 'animate-spin' : ''}`} />
                  <span>Retry Ping</span>
                </button>

                <button
                  type="button"
                  onClick={() => executeRemedy(false)}
                  disabled={isRemedying}
                  className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[var(--accent-lime)] text-[var(--text-on-accent)] text-xs font-bold shadow hover:opacity-90 active:scale-95 transition-all cursor-pointer disabled:opacity-50"
                  title="Apply remediation plan directly"
                >
                  {isRemedying ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Wrench className="w-3.5 h-3.5" />
                  )}
                  <span>{remedyActionLabel}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
