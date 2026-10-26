import { useState } from 'react';
import type { LLMConfig } from '../types/credo';

const STORAGE_KEY = 'credo_llm_config_v1';

export const DEFAULT_LLM_CONFIG: LLMConfig = {
  provider: 'offline',
  model: 'llama3:latest',
  base_url: 'http://localhost:11434',
  api_key: '',
  auto_fallback: true,
};

export function useLLMSettings() {
  const [config, setConfig] = useState<LLMConfig>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        return { ...DEFAULT_LLM_CONFIG, ...JSON.parse(saved) };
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
