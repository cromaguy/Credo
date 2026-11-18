/**
 * Client for the local process supervisor and the backend's Ollama lifecycle route.
 *
 * `startBackend` / `restartBackend` only exist while the Vite dev server is running
 * (it owns those processes); `startOllama` falls back to the backend route so the
 * feature still works when the built frontend is served by Credo itself.
 */

export interface SupervisorStatus {
  backend: {
    reachable: boolean;
    port: number;
    managed: boolean;
    pid: number | null;
    command: string;
    operation: string | null;
  };
  ollama: {
    running: boolean;
    base_url: string;
    managed: boolean;
    pid: number | null;
    operation: string | null;
  };
  log: string;
}

export interface SupervisorResult {
  ok: boolean;
  message: string;
  status: SupervisorStatus | null;
}

const SUPERVISOR = '/__credo/system';

export const fetchSupervisorStatus = async (): Promise<SupervisorStatus> => {
  const resp = await fetch(`${SUPERVISOR}/status?_t=${Date.now()}`, {
    cache: 'no-store',
    signal: AbortSignal.timeout(3500),
  });
  if (!resp.ok) throw new Error(`Supervisor returned HTTP ${resp.status}`);
  return (await resp.json()) as SupervisorStatus;
};

const postSupervisor = async (route: string): Promise<SupervisorResult> => {
  try {
    const resp = await fetch(`${SUPERVISOR}${route}`, { method: 'POST' });
    const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    const message =
      typeof data.message === 'string'
        ? data.message
        : typeof data.detail === 'string'
          ? data.detail
          : `Supervisor returned HTTP ${resp.status}`;
    return {
      ok: resp.ok && data.ok !== false,
      message,
      status: (data.backend ? (data as unknown as SupervisorStatus) : null),
    };
  } catch {
    return {
      ok: false,
      message:
        'The dev server supervisor is not reachable. Start the app with "npm run dev" so the UI can manage local processes.',
      status: null,
    };
  }
};

export const startBackend = () => postSupervisor('/backend/start');
export const restartBackend = () => postSupervisor('/backend/restart');

/**
 * Starts the Ollama daemon: through the supervisor when available, else by asking
 * the running backend (which can spawn `ollama serve` itself).
 */
export const startOllama = async (baseUrl?: string): Promise<SupervisorResult> => {
  const supervised = await postSupervisor('/ollama/start');
  if (supervised.ok) return supervised;

  try {
    const resp = await fetch('/api/v1/system/ollama/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ base_url: baseUrl }),
    });
    const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    const message =
      typeof data.message === 'string'
        ? data.message
        : typeof data.detail === 'string'
          ? data.detail
          : `Backend returned HTTP ${resp.status}`;
    return { ok: resp.ok && data.running !== false, message, status: null };
  } catch {
    return {
      ok: false,
      message:
        'Neither the dev server supervisor nor the Credo backend is reachable, so Ollama cannot be started from here.',
      status: null,
    };
  }
};

/**
 * Restarts the Ollama daemon: through the supervisor when available, else by asking
 * the running backend (which stops existing instances and re-spawns `ollama serve`).
 */
export const restartOllama = async (baseUrl?: string): Promise<SupervisorResult> => {
  const supervised = await postSupervisor('/ollama/restart');
  if (supervised.ok) return supervised;

  try {
    const resp = await fetch('/api/v1/system/ollama/restart', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ base_url: baseUrl }),
    });
    const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    const message =
      typeof data.message === 'string'
        ? data.message
        : typeof data.detail === 'string'
          ? data.detail
          : `Backend returned HTTP ${resp.status}`;
    return { ok: resp.ok && data.running !== false, message, status: null };
  } catch {
    return {
      ok: false,
      message:
        'Neither the dev server supervisor nor the Credo backend is reachable, so Ollama cannot be restarted from here.',
      status: null,
    };
  }
};

import type { FFmpegToolTelemetry, RuntimeLogsResponse, SystemToolsTelemetry } from '../types/credo';

export const fetchToolsTelemetry = async (): Promise<SystemToolsTelemetry> => {
  const resp = await fetch(`/api/v1/system/tools?_t=${Date.now()}`, { cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`Failed to fetch system tools (HTTP ${resp.status})`);
  }
  return (await resp.json()) as SystemToolsTelemetry;
};

export const fetchRuntimeLogs = async (options?: {
  level?: string;
  search?: string;
  sinceId?: number;
  limit?: number;
}): Promise<RuntimeLogsResponse> => {
  const params = new URLSearchParams();
  params.set('level', options?.level ?? 'DEBUG');
  params.set('limit', String(options?.limit ?? 1500));
  if (options?.search) params.set('q', options.search);
  if (options?.sinceId) params.set('since_id', String(options.sinceId));

  const resp = await fetch(`/api/v1/system/logs?${params.toString()}`, {
    cache: 'no-store',
    signal: AbortSignal.timeout(8000),
  });
  if (!resp.ok) throw new Error(`Log endpoint returned HTTP ${resp.status}`);
  return (await resp.json()) as RuntimeLogsResponse;
};

export const clearRuntimeLogs = async (): Promise<boolean> => {
  try {
    const resp = await fetch('/api/v1/system/logs', { method: 'DELETE' });
    return resp.ok;
  } catch {
    return false;
  }
};

export const saveFFmpegConfig = async (
  ffmpegPath: string
): Promise<{ ok: boolean; message: string; telemetry?: FFmpegToolTelemetry }> => {
  try {
    const resp = await fetch('/api/v1/settings/tools/ffmpeg', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ffmpeg_path: ffmpegPath }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      return {
        ok: false,
        message: data.detail || `Failed to update FFmpeg path (HTTP ${resp.status})`,
      };
    }
    return {
      ok: true,
      message: data.message || 'FFmpeg path configured successfully.',
      telemetry: data.telemetry,
    };
  } catch (err: any) {
    return { ok: false, message: err?.message || 'Network error updating FFmpeg path.' };
  }
};

export const resetFFmpegConfig = async (): Promise<{
  ok: boolean;
  message: string;
  telemetry?: FFmpegToolTelemetry;
}> => {
  try {
    const resp = await fetch('/api/v1/settings/tools/ffmpeg', { method: 'DELETE' });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      return {
        ok: false,
        message: data.detail || `Failed to reset FFmpeg path (HTTP ${resp.status})`,
      };
    }
    return {
      ok: true,
      message: data.message || 'Reverted to auto-detected FFmpeg.',
      telemetry: data.telemetry,
    };
  } catch (err: any) {
    return { ok: false, message: err?.message || 'Network error resetting FFmpeg configuration.' };
  }
};

export const installFFmpeg = async (): Promise<{
  ok: boolean;
  message: string;
  telemetry?: FFmpegToolTelemetry;
}> => {
  const supervised = await postSupervisor('/tools/ffmpeg/install');
  if (supervised.ok) {
    try {
      const tools = await fetchToolsTelemetry();
      return { ok: true, message: supervised.message, telemetry: tools.ffmpeg };
    } catch {
      return { ok: true, message: supervised.message };
    }
  }

  try {
    const resp = await fetch('/api/v1/system/tools/ffmpeg/install', { method: 'POST' });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      return {
        ok: false,
        message: data.detail || `FFmpeg installation failed (HTTP ${resp.status})`,
      };
    }
    return {
      ok: true,
      message: data.message || 'FFmpeg installed successfully.',
      telemetry: data.telemetry,
    };
  } catch (err: any) {
    return {
      ok: false,
      message:
        err?.message ||
        'Failed to contact supervisor or backend to run FFmpeg installer. Run "launch.bat --install-ffmpeg" from terminal.',
    };
  }
};


export const fetchTranscriptionSettings = async (): Promise<any> => {
  const resp = await fetch('/api/v1/settings/transcription');
  if (!resp.ok) throw new Error(`Failed to load transcription settings (${resp.status})`);
  return await resp.json();
};

export const saveTranscriptionSettings = async (
  config: any
): Promise<any> => {
  const resp = await fetch('/api/v1/settings/transcription', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Failed to save transcription settings (${resp.status})`);
  }
  return await resp.json();
};

export const fetchTranslationSettings = async (): Promise<any> => {
  const resp = await fetch('/api/v1/settings/translation');
  if (!resp.ok) throw new Error(`Failed to load translation settings (${resp.status})`);
  return await resp.json();
};

export const saveTranslationSettings = async (
  config: any
): Promise<any> => {
  const resp = await fetch('/api/v1/settings/translation', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Failed to save translation settings (${resp.status})`);
  }
  return await resp.json();
};


export const resetAllSettings = async (): Promise<{
  ok: boolean;
  message: string;
  removed?: string[];
}> => {
  try {
    const resp = await fetch('/api/v1/settings/reset', { method: 'POST' });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      return {
        ok: false,
        message: data.detail || `Failed to restore defaults (HTTP ${resp.status})`,
      };
    }
    return {
      ok: true,
      message: data.message || 'Default settings restored.',
      removed: data.removed,
    };
  } catch (err: any) {
    return { ok: false, message: err?.message || 'Network error restoring default settings.' };
  }
};

export interface IngestionSettings {
  max_video_duration_seconds: number;
  max_download_size_mb: number;
}

export const fetchIngestionSettings = async (): Promise<IngestionSettings> => {
  const resp = await fetch('/api/v1/settings/ingestion');
  if (!resp.ok) throw new Error(`Failed to load ingestion settings (${resp.status})`);
  return await resp.json();
};

export const saveIngestionSettings = async (
  config: IngestionSettings
): Promise<IngestionSettings> => {
  const resp = await fetch('/api/v1/settings/ingestion', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Failed to save ingestion settings (${resp.status})`);
  }
  return await resp.json();
};
