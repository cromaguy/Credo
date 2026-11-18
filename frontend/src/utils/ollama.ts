import type { OllamaStatus } from '../types/credo';

/** Consistent fallback address for probing, pulling and display. */
export const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';

export const AUTO_OLLAMA_MODEL = 'auto';

export const isAutoModel = (model: string | undefined | null): boolean => {
  const normalized = (model ?? '').trim().toLowerCase();
  return (
    normalized === '' ||
    normalized === 'auto' ||
    normalized === 'automatic' ||
    normalized === 'default'
  );
};

/**
 * Ollama reports the default tag as "name:latest", so "llama3" and "llama3:latest"
 * refer to the same installed model and must compare equal.
 */
export const isModelInstalled = (candidate: string, installed: string[]): boolean =>
  installed.some((name) => name === candidate || name === `${candidate}:latest`);

/**
 * Whether the configured engine is unusable, which is what triggers the onboarding
 * wizard to open on a returning visit. Only a stopped Ollama daemon or an install
 * with no models counts as broken: a saved tag that was since removed is recovered
 * automatically from the installed models. The offline heuristic engine never does.
 */
export const isEngineBroken = (
  provider: string | undefined,
  _model: string | undefined,
  status: OllamaStatus | null
): boolean => {
  if (provider !== 'ollama') return false;
  if (!status || !status.running) return true;
  return (status.models?.length ?? 0) === 0;
};
