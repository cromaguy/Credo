import React, { useState, useEffect } from 'react';
import {
  Activity,
  HardDrive,
  Cpu,
  FileCheck,
  CheckCircle,
  Trash2,
  RefreshCw,
  Loader2,
  Terminal,
  Wrench,
  ChevronRight,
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

export const MonitoringView: React.FC<MonitoringViewProps> = ({
  onClearHistory,
  onOpenToolsSettings,
}) => {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const fetchStatus = async () => {
    try {
      const resp = await fetch(`/api/v1/system/status?_t=${Date.now()}`, { cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        setStatus(data);
      }
    } catch {
      setStatus(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(fetchStatus, 8000);
    return () => clearInterval(interval);
  }, []);

  const handlePurge = async () => {
    if (clearing) return;
    setClearing(true);
    setMessage(null);
    try {
      await onClearHistory();
      await fetchStatus();
      setMessage('Cache and Content Lake purged successfully.');
      setTimeout(() => setMessage(null), 3500);
    } catch (e: any) {
      setMessage(`Failed to purge cache: ${e?.message}`);
    } finally {
      setClearing(false);
    }
  };

  return (
    <div className="space-y-6 select-none animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl sm:text-2xl font-extrabold font-display uppercase tracking-tight text-[var(--text-primary)]">
            System & Forensic Engine Telemetry
          </h2>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => fetchStatus()}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Refresh</span>
          </button>

          <button
            onClick={handlePurge}
            disabled={clearing}
            className="flex items-center gap-1.5 px-4 py-2 rounded-full text-xs font-bold bg-rose-500/15 hover:bg-rose-500/25 text-rose-400 transition-colors cursor-pointer"
          >
            {clearing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
            <span>Purge Lake & Cache</span>
          </button>
        </div>
      </div>

      {message && (
        <div className="p-3.5 rounded-2xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-semibold text-center animate-fade-in">
          {message}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <div className="bento-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Core Engine
            </span>
            <Activity className="w-4 h-4 text-[var(--accent-lime)]" />
          </div>
          <div className="my-4">
            <span className="text-3xl font-extrabold font-display text-[var(--text-primary)]">
              {loading ? (
                <Loader2 className="w-6 h-6 animate-spin text-[var(--text-muted)]" />
              ) : status ? (
                'ONLINE'
              ) : (
                'OFFLINE'
              )}
            </span>
            <p className="text-xs text-[var(--text-muted)] mt-1">FastAPI Backend • Port 8000</p>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--accent-lime)]">
            <span className="w-2 h-2 rounded-full bg-[var(--accent-lime)] animate-pulse" />
            <span>Quad Forensics Active</span>
          </div>
        </div>

        <div className="bento-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Content Lake Disk
            </span>
            <HardDrive className="w-4 h-4 text-[var(--accent-orange)]" />
          </div>
          <div className="my-4">
            <span className="text-3xl font-extrabold font-display text-[var(--text-primary)]">
              {loading ? (
                <Loader2 className="w-6 h-6 animate-spin text-[var(--text-muted)]" />
              ) : (
                `${status?.content_lake_size_mb ?? 0} MB`
              )}
            </span>
            <p className="text-xs text-[var(--text-muted)] mt-1">
              {status?.content_lake_folders ?? 0} video directories cached
            </p>
          </div>
          <div className="space-y-1 text-[10px] font-mono text-[var(--text-muted)] min-w-0">
            <span className="block truncate">Storage Dir: ./data/content_lake</span>
            <span className="block truncate">
              {status?.retention?.enabled
                ? `Media pruned after ${status.retention.retention_hours} h · last sweep ${status.retention.last_videos_pruned} folder(s), ${status.retention.last_freed_mb} MB`
                : 'Media retention disabled'}
            </span>
          </div>
        </div>

        <div className="bento-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Audit Reports
            </span>
            <FileCheck className="w-4 h-4 text-[var(--accent-lime)]" />
          </div>
          <div className="my-4">
            <span className="text-3xl font-extrabold font-display text-[var(--text-primary)]">
              {loading ? (
                <Loader2 className="w-6 h-6 animate-spin text-[var(--text-muted)]" />
              ) : (
                (status?.reports_cached ?? 0)
              )}
            </span>
            <p className="text-xs text-[var(--text-muted)] mt-1">Permanent cryptographic JSON/MD records</p>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
            <span>Reports Dir: ./reports</span>
          </div>
        </div>

        <div className="bento-card p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Toolchain Status
            </span>
            <Cpu className="w-4 h-4 text-[var(--text-secondary)]" />
          </div>
          <div className="my-4">
            <span className="text-3xl font-extrabold font-display text-[var(--text-primary)]">
              {status?.ffmpeg_available ? 'FFMPEG' : 'NATIVE'}
            </span>
            <p className="text-xs text-[var(--text-muted)] mt-1">
              {status?.ffmpeg_available ? 'Hardware Demuxing Ready' : 'Scipy STFT Fallback Engine'}
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] font-mono text-[var(--accent-lime)]">
            <CheckCircle className="w-3.5 h-3.5" />
            <span>Pipelines Calibrated</span>
          </div>
          {onOpenToolsSettings && (
            <button
              onClick={onOpenToolsSettings}
              className="mt-3 w-full py-2 px-3 rounded-xl text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Wrench className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
              <span>Configure Tools</span>
              <ChevronRight className="w-3.5 h-3.5 ml-auto opacity-70" />
            </button>
          )}
        </div>
      </div>

      <div className="bento-card p-6 sm:p-7 space-y-4">
        <div className="flex items-center justify-between pb-3 border-b border-[var(--border-subtle)]">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Terminal className="w-4 h-4 text-[var(--accent-lime)]" />
            Real-Time Forensic Worker Pool
          </h3>
          <div className="flex items-center gap-3">
            {onOpenToolsSettings && (
              <button
                onClick={onOpenToolsSettings}
                className="text-xs font-mono text-[var(--accent-lime)] hover:underline flex items-center gap-1 cursor-pointer"
              >
                <Wrench className="w-3 h-3" />
                <span>Tool Settings</span>
              </button>
            )}
            <span className="text-xs font-mono text-[var(--text-muted)]">
              Active Jobs: {status?.active_jobs ?? 0}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-1">
          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 0 Ingestion</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">yt-dlp + Stream Broker</p>
            <p className="text-[11px] text-[var(--text-muted)]">1080p/720p frame & audio stream extraction</p>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 1 Preprocessing</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">16kHz Mel-Spectrogram</p>
            <p className="text-[11px] text-[var(--text-muted)]">Vocal conditioning and STFT spectrogram transform</p>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 2 Quad Detectors</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">Parallel ThreadPool (4)</p>
            <p className="text-[11px] text-[var(--text-muted)]">Visual ELA, Audio Vocoder, SSIM Splice, Claim RAG</p>
          </div>

          <div className="p-4 rounded-2xl bg-[var(--bg-app)] border border-[var(--border-subtle)] space-y-1">
            <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">Level 3 Bayesian Fusion</span>
            <p className="text-sm font-bold text-[var(--text-primary)]">XGBoost + TreeSHAP</p>
            <p className="text-[11px] text-[var(--text-muted)]">Posterior probability and explainable attributions</p>
          </div>
        </div>
      </div>
    </div>
  );
};
