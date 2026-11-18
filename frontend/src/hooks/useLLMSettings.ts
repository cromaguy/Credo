import { useState } from 'react';
import type { LLMConfig } from '../types/credo';
import { AUTO_OLLAMA_MODEL } from '../utils/ollama';

const STORAGE_KEY = 'credo_llm_config_v1';

const STALE_OLLAMA_DEFAULTS = new Set(['llama3', 'llama3:latest']);

export const DEFAULT_LLM_CONFIG: LLMConfig = {
  provider: 'ollama',
  model: AUTO_OLLAMA_MODEL,
  base_url: 'http://127.0.0.1:11434',
  api_key: '',
  auto_fallback: true,
};

const normalizeConfig = (config: LLMConfig): LLMConfig => {
  if (config.provider !== 'ollama') return config;
  const model = (config.model || '').trim();
  if (
    !model ||
    STALE_OLLAMA_DEFAULTS.has(model.toLowerCase()) ||
    model.includes('/') ||
    model.toLowerCase().includes('whisper')
  ) {
    return {
      ...config,
      model: AUTO_OLLAMA_MODEL,
      hf_model: config.hf_model || (model.includes('/') ? model : undefined),
    };
  }
  return config;
};

export function useLLMSettings() {
  const [config, setConfig] = useState<LLMConfig>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        return normalizeConfig({ ...DEFAULT_LLM_CONFIG, ...JSON.parse(saved) });
      }
    } catch (e) {
      console.warn('Failed to parse saved LLM config:', e);
    }
    return DEFAULT_LLM_CONFIG;
  });

  const saveConfig = (newConfig: LLMConfig) => {
    setConfig(newConfig);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(newConfig));
    } catch (e) {
      console.error('Failed to save LLM config to localStorage:', e);
    }
  };

  const resetConfig = () => {
    saveConfig(DEFAULT_LLM_CONFIG);
  };

  return {
    config,
    saveConfig,
    resetConfig,
  };
}
