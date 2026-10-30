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
  const resp = await fetch(`${SUPERVISOR}/status?_t=${Date.now()}`, { cache: 'no-store' });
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
