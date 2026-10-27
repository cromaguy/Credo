import type { OllamaStatus } from '../types/credo';

/** Consistent fallback address for probing, pulling and display. */
export const DEFAULT_OLLAMA_URL = 'http://localhost:11434';

/**
 * Ollama reports the default tag as "name:latest", so "llama3" and "llama3:latest"
 * refer to the same installed model and must compare equal.
 */
export const isModelInstalled = (candidate: string, installed: string[]): boolean =>
  installed.some((name) => name === candidate || name === `${candidate}:latest`);

/**
 * Whether the configured engine is unusable, which is what triggers the onboarding
 * wizard to open on a returning visit. A stopped Ollama daemon, or one missing the
 * configured model, counts as broken; the offline heuristic engine never does.
 */
export const isEngineBroken = (
  provider: string | undefined,
  model: string | undefined,
  status: OllamaStatus | null
): boolean => {
  if (provider !== 'ollama') return false;
  if (!status || !status.running) return true;
  return !isModelInstalled(model || '', status.models);
};
