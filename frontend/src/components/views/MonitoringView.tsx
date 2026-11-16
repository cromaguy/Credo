import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  HardDrive,
  Cpu,
  FileCheck,
  Trash2,
  RefreshCw,
  Loader2,
  Terminal,
  Wrench,
  ChevronRight,
  Bot,
  KeyRound,
} from 'lucide-react';

interface MonitoringViewProps {
  onClearHistory: () => Promise<void> | void;
  onOpenToolsSettings?: () => void;
}

interface SystemStatus {
  status: string;
  reports_cached: number;
  content_lake_folders: number;
  content_lake_size_mb: number;
  ffmpeg_available: boolean;
  active_jobs: number;
  retention?: {
    enabled: boolean;
    retention_hours: number;
    running: boolean;
    last_run_at: string | null;
    last_videos_pruned: number;
    last_freed_mb: number;
    last_errors: number;
  };
}

interface ToolRun {
  status?: string;
  runs?: number;
  failures?: number;
  last_ok?: boolean | null;
  last_run_at?: string | null;
  last_error?: string | null;
}

interface ToolsTelemetry {
  ffmpeg: {
    status?: string;
    version?: string | null;
    path?: string | null;
    configured_path?: string | null;
    last_run?: ToolRun | null;
    ffprobe_last_run?: ToolRun | null;
  };
  ytdlp: {
    status?: string;
    version?: string | null;
    max_duration_seconds?: number;
    max_download_size_mb?: number;
    last_run?: ToolRun | null;
  };
  whisper: { status?: string; last_run?: ToolRun | null };
  cv_forensics: { status?: string; last_run?: ToolRun | null };
}

interface EngineInfo {
  active_provider?: string;
  has_openai_key?: boolean;
  has_anthropic_key?: boolean;
}

interface HardwareTelemetry {
  profile?: {
    tier?: string;
    summary?: string;
    memory?: { total_gb?: number; available_gb?: number; used_gb?: number; percent?: number };
    cpu?: { cores?: number; threads?: number; arch?: string; processor?: string };
    gpu?: { devices?: Array<{ name?: string; total_vram_gb?: number }>; mps_available?: boolean; has_gpu?: boolean };
  };
  recommendations?: {
    whisper?: { device?: string; model_size?: string; compute_type?: string };
    llm?: { recommended_family?: string; note?: string };
  };
}

interface AsrSettings {
  enabled?: boolean;
  provider?: string;
  model?: string;
  duration_mode?: string;
  max_duration_seconds?: number;
  language?: string;
}

interface TranslationSettings {
  enabled?: boolean;
  provider?: string;
  source_language?: string;
  target_language?: string;
}

const formatUsage = (mb: number): string => (mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`);

const providerLabel = (provider?: string): string => {
  switch (provider) {
    case 'offline':
      return 'Offline Heuristics';
    case 'ollama':
      return 'Ollama (local)';
    case 'openai':
      return 'OpenAI';
    case 'anthropic':
      return 'Anthropic';
    case 'custom_openai':
      return 'Custom OpenAI-compatible';
    case 'indictrans2':
    case 'indictrans2-local':
      return 'IndicTrans2 (on-device)';
    case 'google-translate':
      return 'Google Cloud Translation';
    default:
      return provider || 'Not set';
  }
};

const toolState = (run?: ToolRun | null): { label: string; tone: 'ok' | 'warn' | 'neutral' } => {
  if (!run) return { label: 'No runs yet', tone: 'neutral' };
  if (run.last_ok === false || run.status === 'failing') {
    return { label: `${run.failures ?? 0} failure(s)`, tone: 'warn' };
  }
  if (run.last_ok === true || run.status === 'working') {
    return { label: `${run.runs ?? 0} run(s) · ok`, tone: 'ok' };
  }
  return { label: `${run.runs ?? 0} run(s)`, tone: 'neutral' };
};

const toneClass = (tone: 'ok' | 'warn' | 'neutral'): string =>
  tone === 'ok'
    ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
    : tone === 'warn'
      ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
      : 'bg-[var(--bg-pill)] text-[var(--text-muted)]';

const StatusPill: React.FC<{ text: string; tone: 'ok' | 'warn' | 'neutral' }> = ({ text, tone }) => (
  <span
    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-mono font-semibold shrink-0 ${toneClass(tone)}`}
  >
    <span className="w-1.5 h-1.5 rounded-full bg-current shrink-0" />
    <span className="truncate">{text}</span>
  </span>
);

export const MonitoringView: React.FC<MonitoringViewProps> = ({
  onClearHistory,
  onOpenToolsSettings,
}) => {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [tools, setTools] = useState<ToolsTelemetry | null>(null);
  const [engine, setEngine] = useState<EngineInfo | null>(null);
  const [hardware, setHardware] = useState<HardwareTelemetry | null>(null);
  const [asr, setAsr] = useState<AsrSettings | null>(null);
  const [translation, setTranslation] = useState<TranslationSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const fetchStatus = useCallback(async () => {
    try {
      const resp = await fetch(`/api/v1/system/status?_t=${Date.now()}`, { cache: 'no-store' });
      setStatus(resp.ok ? await resp.json() : null);
    } catch {
      setStatus(null);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchTelemetry = useCallback(async () => {
    try {
      const [toolsResp, llmResp, hwResp, asrResp, translationResp] = await Promise.all([
        fetch('/api/v1/system/tools', { cache: 'no-store' }),
        fetch('/api/v1/settings/llm', { cache: 'no-store' }),
        fetch('/api/v1/system/hardware', { cache: 'no-store' }),
        fetch('/api/v1/settings/transcription', { cache: 'no-store' }),
        fetch('/api/v1/settings/translation', { cache: 'no-store' }),
      ]);
      if (toolsResp.ok) setTools(await toolsResp.json());
      if (llmResp.ok) setEngine(await llmResp.json());
      if (hwResp.ok) setHardware(await hwResp.json());
      if (asrResp.ok) setAsr(await asrResp.json());
      if (translationResp.ok) setTranslation(await translationResp.json());
    } catch {}
  }, []);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    await Promise.all([fetchStatus(), fetchTelemetry()]);
  }, [fetchStatus, fetchTelemetry]);

  useEffect(() => {
    void refreshAll();
    const interval = setInterval(fetchStatus, 8000);
    return () => clearInterval(interval);
  }, [refreshAll, fetchStatus]);

  const handlePurge = async () => {
    if (clearing) return;
    setClearing(true);
    setMessage(null);
    try {
      await onClearHistory();
      await refreshAll();
      setMessage('Cache and content lake purged successfully.');
      setTimeout(() => setMessage(null), 3500);
    } catch (e: any) {
      setMessage(`Failed to purge cache: ${e?.message ?? 'unknown error'}`);
    } finally {
      setClearing(false);
    }
  };

  const retention = status?.retention;
  const ytdlpCaps = tools?.ytdlp
    ? `Caps: ${
        tools.ytdlp.max_duration_seconds ? `${Math.round(tools.ytdlp.max_duration_seconds / 60)} min` : 'unlimited'
      } · ${
        tools.ytdlp.max_download_size_mb ? formatUsage(tools.ytdlp.max_download_size_mb) : 'unlimited'
      }`
    : null;

  const toolRows: Array<{ id: string; label: string; run?: ToolRun | null }> = [
    { id: 'ffmpeg', label: 'FFmpeg', run: tools?.ffmpeg.last_run },
    { id: 'ffprobe', label: 'FFprobe', run: tools?.ffmpeg.ffprobe_last_run },
    { id: 'ytdlp', label: 'yt-dlp', run: tools?.ytdlp.last_run },
    { id: 'whisper', label: 'faster-whisper', run: tools?.whisper.last_run },
    { id: 'cv', label: 'CV & signal libraries', run: tools?.cv_forensics.last_run },
  ];

  return (
    <div className="space-y-8 select-none animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-4 py-2">
        <h2 className="text-2xl sm:text-3xl font-extrabold font-display uppercase tracking-tight text-[var(--text-primary)]">
          System Health
        </h2>

        <div className="flex items-center gap-2">
          <button
            onClick={() => void refreshAll()}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>

          <button
            onClick={handlePurge}
            disabled={clearing}
            className="flex items-center gap-1.5 px-4 py-2 rounded-full text-xs font-bold bg-[var(--accent-danger-bg)] hover:opacity-80 text-[var(--accent-danger)] transition-colors cursor-pointer disabled:opacity-60"
          >
            {clearing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
            <span>Purge Lake & Cache</span>
          </button>
        </div>
      </div>

      {message && (
        <div className="p-3.5 rounded-2xl bg-emerald-500/10 text-emerald-400 text-xs font-semibold text-center animate-fade-in">
          {message}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-2xl bg-[var(--bg-card)] flex flex-col">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Core Engine
            </span>
            <Activity className="w-4 h-4 text-[var(--accent-lime)]" />
          </div>
          <span className="text-2xl font-extrabold font-display text-[var(--text-primary)] mt-4">
            {loading ? (
              <Loader2 className="w-5 h-5 animate-spin text-[var(--text-muted)]" />
            ) : status ? (
              'ONLINE'
            ) : (
              'OFFLINE'
            )}
          </span>
          <span className="text-xs text-[var(--text-muted)] mt-1">FastAPI backend · 127.0.0.1:8000</span>
          <span className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)] mt-4">
            <span
              className={`w-2 h-2 rounded-full ${
                status ? 'bg-[var(--accent-lime)] animate-pulse' : 'bg-rose-500'
              }`}
            />
            <span>Active jobs: {status?.active_jobs ?? 0}</span>
          </span>
        </div>

        <div className="p-5 rounded-2xl bg-[var(--bg-card)] flex flex-col">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Content Lake Disk
            </span>
            <HardDrive className="w-4 h-4 text-[var(--accent-orange)]" />
          </div>
          <span className="text-2xl font-extrabold font-display text-[var(--text-primary)] mt-4">
            {loading ? (
              <Loader2 className="w-5 h-5 animate-spin text-[var(--text-muted)]" />
            ) : (
              formatUsage(status?.content_lake_size_mb ?? 0)
            )}
          </span>
          <span className="text-xs text-[var(--text-muted)] mt-1">
            {status?.content_lake_folders ?? 0} video directories cached
          </span>
          <span className="text-[10px] font-mono text-[var(--text-muted)] mt-4 leading-relaxed">
            <span className="block truncate">./data/content_lake</span>
            <span className="block truncate">
              {retention?.enabled
                ? `Pruned after ${retention.retention_hours} h · last sweep ${retention.last_videos_pruned} folder(s), ${retention.last_freed_mb} MB`
                : 'Media retention disabled'}
            </span>
          </span>
        </div>

        <div className="p-5 rounded-2xl bg-[var(--bg-card)] flex flex-col">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Audit Reports
            </span>
            <FileCheck className="w-4 h-4 text-[var(--accent-lime)]" />
          </div>
          <span className="text-2xl font-extrabold font-display text-[var(--text-primary)] mt-4">
            {loading ? (
              <Loader2 className="w-5 h-5 animate-spin text-[var(--text-muted)]" />
            ) : (
              (status?.reports_cached ?? 0)
            )}
          </span>
          <span className="text-xs text-[var(--text-muted)] mt-1">JSON + Markdown scorecards on disk</span>
          <span className="text-[10px] font-mono text-[var(--text-muted)] mt-4 truncate">./reports</span>
        </div>

        <div className="p-5 rounded-2xl bg-[var(--bg-card)] flex flex-col">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Toolchain
            </span>
            <Cpu className="w-4 h-4 text-[var(--text-secondary)]" />
          </div>
          <span className="text-2xl font-extrabold font-display text-[var(--text-primary)] mt-4">
            {status?.ffmpeg_available ? 'FFMPEG' : 'MISSING'}
          </span>
          <span className="text-xs text-[var(--text-muted)] mt-1">
            {status?.ffmpeg_available
              ? tools?.ffmpeg.version
                ? `FFmpeg ${tools.ffmpeg.version}`
                : 'FFmpeg available'
              : 'FFmpeg not found — scans cannot start'}
          </span>
          <span className="text-[10px] font-mono text-[var(--text-muted)] mt-4 leading-relaxed">
            <span className="block truncate">
              {tools?.ytdlp.version ? `yt-dlp v${tools.ytdlp.version}` : 'yt-dlp not installed'}
            </span>
            {ytdlpCaps && <span className="block truncate">{ytdlpCaps}</span>}
          </span>
          {onOpenToolsSettings && (
            <button
              onClick={onOpenToolsSettings}
              className="mt-3 self-start text-[11px] font-mono text-[var(--accent-lime)] hover:underline flex items-center gap-1 cursor-pointer"
            >
              <span>Configure tools</span>
              <ChevronRight className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Cpu className="w-4 h-4 text-[var(--accent-lime)]" />
            Hardware & Runtime
          </h3>
          <StatusPill
            text={hardware?.profile?.tier ? `${hardware.profile.tier.toUpperCase()} TIER` : 'Detecting'}
            tone={hardware?.profile?.tier ? 'ok' : 'neutral'}
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-x-8 gap-y-5">
          <div className="space-y-1.5">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Host
            </span>
            <p className="text-sm font-bold text-[var(--text-primary)]">
              {hardware?.profile?.summary ?? 'Hardware profile unavailable'}
            </p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              {hardware?.profile
                ? `${hardware.profile.memory?.available_gb ?? 0} GB free of ${hardware.profile.memory?.total_gb ?? 0} GB · ${hardware.profile.cpu?.arch ?? 'unknown arch'}`
                : 'Start the backend to read CPU, memory and GPU telemetry.'}
            </p>
          </div>

          <div className="space-y-1.5">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Model Routing
            </span>
            <p className="text-sm font-bold text-[var(--text-primary)]">
              {hardware?.recommendations?.whisper
                ? `Whisper ${hardware.recommendations.whisper.model_size} · ${hardware.recommendations.whisper.device}`
                : 'Auto resolution'}
            </p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              {hardware?.recommendations?.llm?.recommended_family
                ? `LLM tier ${hardware.recommendations.llm.recommended_family} · ${hardware.recommendations.whisper?.compute_type ?? 'int8'} compute`
                : 'Recommendations appear once the hardware probe completes.'}
            </p>
          </div>

          <div className="space-y-1.5">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Speech & Translation
            </span>
            <p className="text-sm font-bold text-[var(--text-primary)]">
              {asr?.enabled === false
                ? 'Speech recognition off'
                : `ASR ${asr?.model ?? 'auto'} · ${asr?.duration_mode ?? 'capped'}`}
            </p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              {translation?.enabled
                ? `${providerLabel(translation.provider)} → ${(translation.target_language ?? 'en').toUpperCase()}`
                : 'Translation disabled'}
            </p>
          </div>
        </div>

        <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
          Indic speech is translated on-device by IndicTrans2 INT8; non-Indic speech and the
          automatic fallback use Google Cloud Translation. A failed translation leaves the source
          transcript intact and is recorded as a passthrough, never as invented English. Speech
          windows default to {asr?.max_duration_seconds ?? 120} seconds.
        </p>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-4">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Bot className="w-4 h-4 text-[var(--accent-lime)]" />
            Claim Verification Engine
          </h3>

          <div className="flex flex-wrap items-center gap-3">
            <span className="text-lg font-extrabold font-display text-[var(--text-primary)]">
              {providerLabel(engine?.active_provider)}
            </span>
            <StatusPill
              text={engine?.active_provider === 'offline' ? 'No model needed' : 'Model-backed'}
              tone={engine?.active_provider === 'offline' ? 'neutral' : 'ok'}
            />
          </div>

          <div className="space-y-3 text-xs text-[var(--text-secondary)]">
            <div className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-2">
                <KeyRound className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                OpenAI key
              </span>
              <StatusPill
                text={engine?.has_openai_key ? 'Configured' : 'Missing'}
                tone={engine?.has_openai_key ? 'ok' : 'neutral'}
              />
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-2">
                <KeyRound className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                Anthropic key
              </span>
              <StatusPill
                text={engine?.has_anthropic_key ? 'Configured' : 'Missing'}
                tone={engine?.has_anthropic_key ? 'ok' : 'neutral'}
              />
            </div>
          </div>

          <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
            Local Ollama and the offline rule engine need no key. With a cloud provider selected,
            prompts include the measured detector numbers and the transcript.
          </p>
        </section>

        <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-4">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Terminal className="w-4 h-4 text-[var(--accent-lime)]" />
            Tool Health
          </h3>

          <div className="space-y-3.5">
            {toolRows.map((row) => {
              const state = toolState(row.run);
              return (
                <div key={row.id} className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <span className="block text-xs font-semibold text-[var(--text-primary)]">
                      {row.label}
                    </span>
                    <span className="block text-[10px] font-mono text-[var(--text-muted)] break-words">
                      {row.run?.last_error
                        ? row.run.last_error
                        : row.run?.last_run_at
                          ? `Last used ${new Date(row.run.last_run_at).toLocaleString()}`
                          : 'No scan has used this tool yet.'}
                    </span>
                  </div>
                  <StatusPill text={state.label} tone={state.tone} />
                </div>
              );
            })}
          </div>

          <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
            A tool that imported successfully but failed its last run is shown as failing — Credo
            stops the scan instead of substituting media.
          </p>
        </section>
      </div>

      <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Terminal className="w-4 h-4 text-[var(--accent-lime)]" />
            Pipeline Stages
          </h3>
          <div className="flex items-center gap-3">
            <span className="text-xs font-mono text-[var(--text-muted)]">
              Active jobs: {status?.active_jobs ?? 0}
            </span>
            {onOpenToolsSettings && (
              <button
                onClick={onOpenToolsSettings}
                className="text-xs font-mono text-[var(--accent-lime)] hover:underline flex items-center gap-1 cursor-pointer"
              >
                <Wrench className="w-3 h-3" />
                <span>Tool settings</span>
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-x-6 gap-y-5">
          <div className="space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 0 Ingestion</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">yt-dlp + ffprobe</p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              Duration and size caps enforced before download; optional YouTube Data API provenance
            </p>
          </div>

          <div className="space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">
              Level 1 Preprocessing
            </span>
            <p className="text-sm font-bold text-[var(--text-primary)]">Frames, audio, transcript</p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              16 kHz speech plus native-rate audio, STFT + 128-band mel, VTT / faster-whisper /
              OpenAI ASR, then IndicTrans2 or Google translation to English
            </p>
          </div>

          <div className="space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">
              Level 2 Detectors
            </span>
            <p className="text-sm font-bold text-[var(--text-primary)]">Visual · Audio · Splice + claims</p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              Thread-pooled visual, audio and splice detectors, then an LLM or offline rule check
              of the spoken claims against the measured numbers
            </p>
          </div>

          <div className="space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 3 Fusion</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">Meta-learner + rule guard</p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              XGBoost (Random Forest fallback) with a gated rule combiner, non-compensatory clamp
              and SHAP feature attribution
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
