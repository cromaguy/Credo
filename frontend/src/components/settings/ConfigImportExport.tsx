import React, { useRef } from 'react';
import { Upload, Download } from 'lucide-react';
import type { UserPreferences } from '../../hooks/usePreferences';
import type { LLMConfig } from '../../types/credo';
import type { ThemeMode, AccentId } from '../../hooks/useTheme';
import { playSettingsSavedVoice } from '../../utils/credoVoice';

interface ConfigImportExportProps {
  preferences: UserPreferences;
  onUpdatePreference: <K extends keyof UserPreferences>(
    key: K,
    value: UserPreferences[K]
  ) => void;
  config: LLMConfig;
  onSaveConfig: (newConfig: LLMConfig) => void;
  theme: ThemeMode;
  onSelectTheme: (theme: ThemeMode) => void;
  accent: AccentId;
  onSelectAccent: (accent: AccentId) => void;
}

export const ConfigImportExport: React.FC<ConfigImportExportProps> = ({
  preferences,
  onUpdatePreference,
  config,
  onSaveConfig,
  theme,
  onSelectTheme,
  accent,
  onSelectAccent,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleExport = () => {
    try {
      const payload = {
        credo_config_version: '1.0',
        exported_at: new Date().toISOString(),
        platform: 'Credo Forensic Verification Platform',
        preferences,
        llm_config: {
          provider: config.provider,
          base_url: config.base_url,
          model: config.model,
          cloud_models: config.cloud_models,
          hf_model: config.hf_model,
          auto_fallback: config.auto_fallback,
        },
        appearance: { theme, accent },
      };

      const jsonStr = JSON.stringify(payload, null, 2);
      const blob = new Blob([jsonStr], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const dateTag = new Date().toISOString().split('T')[0];
      a.href = url;
      a.download = `credo-config-${dateTag}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch {
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const text = event.target?.result as string;
        const parsed = JSON.parse(text);

        if (!parsed || typeof parsed !== 'object') {
          throw new Error('Invalid format');
        }

        if (parsed.preferences && typeof parsed.preferences === 'object') {
          const prefKeys: (keyof UserPreferences)[] = [
            'developerMode',
            'autoAnalyzeOnPaste',
            'credoVoiceEnabled',
            'credoVoiceMutedCues',
            'density',
            'analysisDepth',
            'shortcutsEnabled',
            'autoExportReport',
          ];
          for (const k of prefKeys) {
            if (parsed.preferences[k] !== undefined) {
              onUpdatePreference(k, parsed.preferences[k]);
            }
          }
        }

        if (parsed.llm_config && typeof parsed.llm_config === 'object') {
          onSaveConfig({
            ...config,
            provider: parsed.llm_config.provider || config.provider,
            base_url: parsed.llm_config.base_url || config.base_url,
            model: parsed.llm_config.model || config.model,
            cloud_models: parsed.llm_config.cloud_models || config.cloud_models,
            hf_model: parsed.llm_config.hf_model || config.hf_model,
            auto_fallback:
              parsed.llm_config.auto_fallback !== undefined
                ? parsed.llm_config.auto_fallback
                : config.auto_fallback,
          });
        }

        if (parsed.appearance && typeof parsed.appearance === 'object') {
          if (parsed.appearance.theme) onSelectTheme(parsed.appearance.theme);
          if (parsed.appearance.accent) onSelectAccent(parsed.appearance.accent);
        }

        void playSettingsSavedVoice();
      } catch {
      } finally {
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="flex items-center gap-2">
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileUpload}
        accept=".json,application/json"
        className="hidden"
      />
      <button
        type="button"
        onClick={() => fileInputRef.current?.click()}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer"
      >
        <Upload className="w-3.5 h-3.5" />
        <span>Import</span>
      </button>

      <button
        type="button"
        onClick={handleExport}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-bold bg-accent-active font-display uppercase tracking-wider text-on-accent transition-opacity hover:opacity-95 cursor-pointer shadow-sm"
      >
        <Download className="w-3.5 h-3.5" />
        <span>Export</span>
      </button>
    </div>
  );
};
