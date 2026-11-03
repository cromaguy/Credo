/**
 * Keeps the browser console warnings and uncaught errors the app already logs in a
 * small ring buffer, so the developer log viewer can show client-side silent
 * failures next to the backend stream.
 */

import type { LogLevel, RuntimeLogEntry } from '../types/credo';

const MAX_ENTRIES = 250;

const entries: RuntimeLogEntry[] = [];
let nextId = -1;
let installed = false;

const describe = (value: unknown): string => {
  if (typeof value === 'string') return value;
  if (value instanceof Error) return value.stack || `${value.name}: ${value.message}`;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
};

const push = (level: LogLevel, message: string) => {
  entries.unshift({
    id: nextId--,
    timestamp: new Date().toISOString(),
    level,
    logger: 'browser',
    message,
    source: 'browser',
  });
  if (entries.length > MAX_ENTRIES) entries.length = MAX_ENTRIES;
};

export const installConsoleCapture = (): void => {
  if (installed || typeof window === 'undefined') return;
  installed = true;

  const originalError = console.error.bind(console);
  const originalWarn = console.warn.bind(console);

  console.error = (...args: unknown[]) => {
    push('ERROR', args.map(describe).join(' '));
    originalError(...args);
  };
  console.warn = (...args: unknown[]) => {
    push('WARNING', args.map(describe).join(' '));
    originalWarn(...args);
  };

  window.addEventListener('error', (event) => {
    const where = event.filename ? ` (${event.filename}:${event.lineno})` : '';
    push('CRITICAL', `Uncaught ${event.message}${where}`);
  });

  window.addEventListener('unhandledrejection', (event) => {
    push('ERROR', `Unhandled promise rejection: ${describe(event.reason)}`);
  });
};

export const getBrowserLogs = (): RuntimeLogEntry[] => [...entries];

export const clearBrowserLogs = (): void => {
  entries.length = 0;
};
