import React, { useState, useEffect } from 'react';
import {
  X,
  Cpu,
  Zap,
  RefreshCw,
  Eye,
  EyeOff,
  Palette,
  Sliders,
  Database,
  Code2,
  Sun,
  Moon,
  Laptop,
  Check,
  AlertTriangle,
  ArrowRight,
  Sparkles,
  Settings,
} from 'lucide-react';
import type { LLMConfig } from '../../types/credo';
import { ACCENTS, type AccentId, type ThemeMode } from '../../hooks/useTheme';
import type { UserPreferences } from '../../hooks/usePreferences';
import { OllamaModelManager } from './OllamaModelManager';
import { EngineRecoveryPanel } from '../system/EngineRecoveryPanel';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  config: LLMConfig;
  onSaveConfig: (newConfig: LLMConfig) => void;
  theme: ThemeMode;
  onSelectTheme: (theme: ThemeMode) => void;
  accent: AccentId;
  onSelectAccent: (accent: AccentId) => void;
  preferences: UserPreferences;
  onUpdatePreference: <K extends keyof UserPreferences>(
    key: K,
    value: UserPreferences[K]
  ) => void;
  historyCount?: number;
  onClearHistory?: () => Promise<void> | void;
  onRunOnboarding?: () => void;
  openTab?: SettingsTab;
}

const MODAL_EXIT_MS = 200;

interface MediaSettings {
  speech_enabled: boolean;
  asr_model: string;
  frame_sample_count: number;
  available_asr_models?: string[];
}

const FRAME_SAMPLE_OPTIONS = [12, 30, 60];

const TABS = [
  { id: 'general', label: 'General', icon: Settings },
  { id: 'appearance', label: 'Appearance', icon: Palette },
  { id: 'developer', label: 'Developer Mode', icon: Code2 },
  { id: 'productivity', label: 'Productivity', icon: Zap },
  { id: 'engine', label: 'AI Engine', icon: Cpu },
  { id: 'data', label: 'Data & Cache', icon: Database },
] as const;

export type SettingsTab = (typeof TABS)[number]['id'];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  config,
  onSaveConfig,
  theme,
  onSelectTheme,
  accent,
  onSelectAccent,
  preferences,
  onUpdatePreference,
  historyCount = 0,
  onClearHistory,
  onRunOnboarding,
  openTab,
}) => {
  const [activeTab, setActiveTab] = useState<SettingsTab>(openTab ?? 'general');
  const [tabDirection, setTabDirection] = useState<'forward' | 'back'>('forward');

  const selectTab = (next: SettingsTab) => {
    if (next === activeTab) return;
    const from = TABS.findIndex((tab) => tab.id === activeTab);
    const to = TABS.findIndex((tab) => tab.id === next);
    setTabDirection(to > from ? 'forward' : 'back');
    setActiveTab(next);
  };
  const [localConfig, setLocalConfig] = useState<LLMConfig>(config);
  const [showApiKey, setShowApiKey] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [isClearingCache, setIsClearingCache] = useState(false);
  const [clearMessage, setClearMessage] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<{
    status: 'ok' | 'error' | null;
    message: string;
    latency?: number;
    suggest_offline?: boolean;
  }>({ status: null, message: '' });
  const [savedNotice, setSavedNotice] = useState(false);
  const [media, setMedia] = useState<MediaSettings>({
    speech_enabled: true,
    asr_model: 'base',
    frame_sample_count: 30,
    available_asr_models: ['tiny', 'base', 'small', 'medium'],
  });
  const [mediaNotice, setMediaNotice] = useState<string | null>(null);

  useEffect(() => {
    setLocalConfig(config);
    setTestResult({ status: null, message: '' });
  }, [config, isOpen]);

  useEffect(() => {
    if (isOpen && openTab) setActiveTab(openTab);
  }, [isOpen, openTab]);

  useEffect(() => {
    if (!isOpen) return;
    fetch('/api/v1/settings/media')
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (data) setMedia(data);
      })
      .catch(() => {});
  }, [isOpen]);

  const saveMedia = async (next: MediaSettings) => {
    setMedia(next);
    try {
      const resp = await fetch('/api/v1/settings/media', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          speech_enabled: next.speech_enabled,
          asr_model: next.asr_model,
          frame_sample_count: next.frame_sample_count,
        }),
      });
      if (!resp.ok) {
        setMediaNotice('Could not save media settings.');
        return;
      }
      setMedia(await resp.json());
      setMediaNotice('Saved for new scans.');
      window.setTimeout(() => setMediaNotice(null), 2400);
    } catch {
      setMediaNotice('Backend offline — settings not saved.');
    }
  };

  const [isMounted, setIsMounted] = useState(isOpen);
  const [phase, setPhase] = useState<'in' | 'out'>('in');

  useEffect(() => {
    if (isOpen) {
      setIsMounted(true);
      setPhase('in');
      return;
    }

    setPhase('out');
    const timer = setTimeout(() => setIsMounted(false), MODAL_EXIT_MS);
    return () => clearTimeout(timer);
  }, [isOpen]);

  if (!isMounted) return null;

  const entering = phase === 'in';

  const handleTestConnection = async () => {
    setIsTesting(true);
    setTestResult({ status: null, message: 'Testing engine connectivity...' });

    try {
      const resp = await fetch('/api/v1/settings/llm/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: localConfig.provider,
          model: localConfig.model,
          base_url: localConfig.base_url,
          api_key: localConfig.api_key,
        }),
      });
      const data = await resp.json();

      if (data.status === 'ok') {
        setTestResult({
          status: 'ok',
          message: data.message || 'Connected successfully',
          latency: data.latency_ms,
        });
      } else {
        setTestResult({
          status: 'error',
          message: data.message || 'Connection failed',
          latency: data.latency_ms,
          suggest_offline: data.suggest_offline || localConfig.provider === 'ollama',
        });
      }
    } catch (_e) {
      setTestResult({
        status: 'error',
        message: 'Could not connect to backend server. Make sure Credo engine is active.',
        suggest_offline: true,
      });
    } finally {
      setIsTesting(false);
    }
  };

  const handleSwitchToOffline = () => {
    const offlineCfg: LLMConfig = { ...localConfig, provider: 'offline' };
    setLocalConfig(offlineCfg);
    onSaveConfig(offlineCfg);
    setTestResult({
      status: 'ok',
      message: 'Switched to Offline Heuristics. 100% reliable, zero setup needed.',
    });
  };

  const handleClear = async () => {
    if (!onClearHistory) return;
    setIsClearingCache(true);
    setClearMessage(null);
    try {
      await onClearHistory();
      setClearMessage('Cache and history cleared successfully.');
      setTimeout(() => setClearMessage(null), 3500);
    } finally {
      setIsClearingCache(false);
    }
  };

  const handleSaveEngine = () => {
    onSaveConfig(localConfig);
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 2400);
  };

  const activeEngineSummary =
    config.provider === 'offline'
      ? 'Offline heuristics'
      : config.provider === 'ollama'
        ? `Ollama · ${config.model || 'llama3:latest'}`
        : `${config.provider} · ${config.model || 'default'}`;

  return (
    <div
      className={`fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-black/50 backdrop-blur-xl select-none ${
        entering ? 'animate-modal-overlay-in' : 'animate-modal-overlay-out'
      }`}
    >
      <div
        className={`w-full max-w-3xl rounded-3xl bg-[var(--bg-surface)] shadow-2xl overflow-hidden flex flex-col h-[min(88vh,42rem)] origin-center will-change-transform ${
          entering ? 'animate-modal-panel-in' : 'animate-modal-panel-out'
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className={`h-[2px] w-full bg-gradient-to-r from-transparent via-[var(--accent-lime)] to-transparent origin-left motion-reduce:opacity-0 ${
            entering ? 'animate-modal-sheen' : 'opacity-0'
          }`}
        />

        <div
          className={`px-6 py-5 flex items-center justify-between bg-[var(--bg-app-acrylic)] backdrop-blur-xl ${
            entering ? 'animate-modal-content-in' : ''
          }`}
        >
          <div className="flex items-center gap-3">
            <Sliders className="w-5 h-5 text-[var(--accent-lime)] stroke-[2.2]" />
            <h3 className="text-base font-bold text-[var(--text-primary)] font-display tracking-tight">
              Settings & Configuration
            </h3>
          </div>
          <button
            onClick={onClose}
            aria-label="Close"
            className="w-8 h-8 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4 stroke-[2]" />
          </button>
        </div>

        <div className="flex flex-col sm:flex-row flex-1 overflow-hidden bg-[var(--bg-app-acrylic)]">
          <div
            className={`w-full sm:w-52 p-4 bg-[var(--bg-app-acrylic)] backdrop-blur-xl flex sm:flex-col gap-1.5 overflow-x-auto shrink-0 ${
              entering ? 'animate-modal-content-in modal-stagger-1' : ''
            }`}
          >
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => selectTab(tab.id)}
                  className={`w-full flex items-center gap-2.5 px-4 py-2.5 rounded-2xl text-xs font-semibold transition-colors duration-150 cursor-pointer ${
                    isActive
                      ? 'bg-accent-active font-bold animate-nav-select'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                  }`}
                >
                  <Icon className="w-4 h-4 stroke-[2]" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          <div
            className={`flex-1 p-6 sm:p-7 overflow-y-auto bg-[var(--bg-surface)] rounded-tl-[2rem] ${
              entering ? 'animate-modal-content-in modal-stagger-2' : ''
            }`}
          >
            <div
              key={activeTab}
              className={`space-y-6 ${
                tabDirection === 'forward' ? 'animate-settings-forward' : 'animate-settings-back'
              }`}
            >
              {activeTab === 'general' && (
                <div className="space-y-4">
                  <div className="p-4 rounded-2xl bg-[var(--bg-app)] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div>
                      <h4 className="text-sm font-bold text-[var(--text-primary)] flex items-center gap-2">
                        <Sparkles className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />
                        Guided Setup
                      </h4>
                      <p className="text-xs text-[var(--text-muted)] mt-1 max-w-md">
                        Walk through first-run configuration again: check the engine, choose an AI
                        provider, and download a model.
                      </p>
                    </div>
                    {onRunOnboarding && (
                      <button
                        onClick={onRunOnboarding}
                        className="px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer shrink-0 self-start sm:self-auto"
                      >
                        Run Setup Wizard
                      </button>
                    )}
                  </div>
                </div>
              )}

              {activeTab === 'appearance' && (
                <div className="space-y-6">
                  <div>
                    <h4 className="text-sm font-bold text-[var(--text-primary)] mb-3">
                      Theme & Color Palette
                    </h4>
                    <div className="grid grid-cols-3 gap-3">
                      {[
                        { id: 'system' as ThemeMode, label: 'System Default', icon: Laptop },
                        { id: 'dark' as ThemeMode, label: 'Obsidian Dark', icon: Moon },
                        { id: 'light' as ThemeMode, label: 'Crisp Light', icon: Sun },
                      ].map((m) => {
                        const Icon = m.icon;
                        const isSelected = theme === m.id;
                        return (
                          <button
                            key={m.id}
                            onClick={() => onSelectTheme(m.id)}
                            className={`p-4 rounded-2xl flex flex-col items-center gap-2 transition-all cursor-pointer ${
                              isSelected
                                ? 'bg-accent-active font-bold'
                                : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                            }`}
                          >
                            <Icon className="w-5 h-5 stroke-[2]" />
                            <span className="text-xs font-medium">{m.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="pt-2">
                    <h4 className="text-sm font-bold text-[var(--text-primary)] mb-1">
                      Accent Color
                    </h4>
                    <p className="text-[11px] text-[var(--text-muted)] mb-3">
                      Recolours highlights, active controls and chart accents in both themes.
                    </p>
                    <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
                      {ACCENTS.map((option) => {
                        const isSelected = accent === option.id;
                        return (
                          <button
                            key={option.id}
                            onClick={() => onSelectAccent(option.id)}
                            aria-pressed={isSelected}
                            className={`p-3 rounded-2xl flex flex-col items-center gap-2 transition-all cursor-pointer ${
                              isSelected
                                ? 'bg-[var(--bg-app)] ring-1 ring-[var(--accent-lime)] font-bold'
                                : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                            }`}
                          >
                            <span
                              className={`swatch-${option.id} w-6 h-6 rounded-full block`}
                              aria-hidden="true"
                            />
                            <span className="text-[10px] font-medium">{option.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="pt-2">
                    <h4 className="text-sm font-bold text-[var(--text-primary)] mb-3">
                      Interface Density
                    </h4>
                    <div className="grid grid-cols-2 gap-3">
                      {[
                        { id: 'comfortable', label: 'Comfortable', desc: 'Generous padding and visual breathing room' },
                        { id: 'compact', label: 'Compact', desc: 'Denser data displays for pro monitoring' },
                      ].map((d) => (
                        <button
                          key={d.id}
                          onClick={() => onUpdatePreference('density', d.id as any)}
                          className={`p-4 rounded-2xl text-left transition-all cursor-pointer ${
                            preferences.density === d.id
                              ? 'bg-accent-active font-bold'
                              : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                          }`}
                        >
                          <span className="text-xs font-bold block mb-0.5">{d.label}</span>
                          <span className={`text-[11px] leading-tight ${preferences.density === d.id ? 'opacity-85' : 'text-[var(--text-muted)]'}`}>
                            {d.desc}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'developer' && (
                <div className="space-y-6">
                  <div className="p-4 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between">
                    <div>
                      <h4 className="text-sm font-bold text-[var(--text-primary)] flex items-center gap-2">
                        <Code2 className="w-4 h-4 text-[var(--accent-orange)]" />
                        Developer & Forensic Engineer Mode
                      </h4>
                      <p className="text-xs text-[var(--text-muted)] mt-1 max-w-md">
                        Switches interface terms from plain language to deep signal forensics
                        (SSIM cut detection, STFT vocoder spectra, FFT radial power, SHAP waterfall).
                      </p>
                    </div>
                    <label className="relative inline-flex items-center cursor-pointer">
                      <input
                        type="checkbox"
                        checked={preferences.developerMode}
                        onChange={(e) => onUpdatePreference('developerMode', e.target.checked)}
                        className="sr-only peer"
                      />
                      <div className="w-11 h-6 bg-[var(--bg-pill)] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-[var(--accent-orange)]"></div>
                    </label>
                  </div>

                  <div className="pt-2 space-y-3">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                      Terminology Translation Preview
                    </h4>
                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div className="p-4 rounded-2xl bg-[var(--bg-app)]">
                        <span className="text-[10px] text-[var(--accent-lime)] font-mono font-bold block">SIMPLE MODE</span>
                        <span className="font-semibold text-[var(--text-primary)]">Visual Realism</span>
                        <p className="text-[11px] text-[var(--text-muted)] mt-1">
                          Natural footage, no face-swapping detected.
                        </p>
                      </div>
                      <div className="p-4 rounded-2xl bg-[var(--bg-app)]">
                        <span className="text-[10px] text-[var(--accent-orange)] font-mono font-bold block">DEVELOPER MODE</span>
                        <span className="font-semibold text-[var(--text-primary)]">FFT & Laplacian ELA</span>
                        <p className="text-[11px] text-[var(--text-muted)] mt-1">
                          2D radial power spectrum anomaly and compression gradient.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'productivity' && (
                <div className="space-y-6">
                  <div className="space-y-3">
                    <div className="flex items-center justify-between p-4 rounded-2xl bg-[var(--bg-app)]">
                      <div>
                        <span className="text-xs font-bold text-[var(--text-primary)] block">
                          Auto-Analyze URL on Paste
                        </span>
                        <span className="text-[11px] text-[var(--text-muted)]">
                          Immediately starts verification pipeline when a valid video URL is pasted.
                        </span>
                      </div>
                      <input
                        type="checkbox"
                        checked={preferences.autoAnalyzeOnPaste}
                        onChange={(e) => onUpdatePreference('autoAnalyzeOnPaste', e.target.checked)}
                        className="w-4 h-4 accent-[var(--accent-lime)] rounded cursor-pointer"
                      />
                    </div>

                    <div className="flex items-center justify-between p-4 rounded-2xl bg-[var(--bg-app)]">
                      <div>
                        <span className="text-xs font-bold text-[var(--text-primary)] block">
                          Audio Completion Chime
                        </span>
                        <span className="text-[11px] text-[var(--text-muted)]">
                          Plays a notification chime when deep video verification finishes.
                        </span>
                      </div>
                      <input
                        type="checkbox"
                        checked={preferences.soundEnabled}
                        onChange={(e) => onUpdatePreference('soundEnabled', e.target.checked)}
                        className="w-4 h-4 accent-[var(--accent-lime)] rounded cursor-pointer"
                      />
                    </div>

                    <div className="flex items-center justify-between p-4 rounded-2xl bg-[var(--bg-app)]">
                      <div>
                        <span className="text-xs font-bold text-[var(--text-primary)] block">
                          Auto-Export JSON Report
                        </span>
                        <span className="text-[11px] text-[var(--text-muted)]">
                          Automatically saves a local JSON copy upon audit completion.
                        </span>
                      </div>
                      <input
                        type="checkbox"
                        checked={preferences.autoExportReport}
                        onChange={(e) => onUpdatePreference('autoExportReport', e.target.checked)}
                        className="w-4 h-4 accent-[var(--accent-lime)] rounded cursor-pointer"
                      />
                    </div>
                  </div>

                  <div className="pt-2">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono mb-3">
                      Keyboard Shortcuts
                    </h4>
                    <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
                      <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between">
                        <span className="text-[var(--text-secondary)]">Search / Input</span>
                        <kbd className="px-2 py-0.5 rounded bg-[var(--bg-pill)] text-[var(--accent-lime)] font-bold">Ctrl + K</kbd>
                      </div>
                      <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between">
                        <span className="text-[var(--text-secondary)]">Toggle Dev Mode</span>
                        <kbd className="px-2 py-0.5 rounded bg-[var(--bg-pill)] text-[var(--accent-orange)] font-bold">D</kbd>
                      </div>
                      <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between">
                        <span className="text-[var(--text-secondary)]">Audit History</span>
                        <kbd className="px-2 py-0.5 rounded bg-[var(--bg-pill)] text-[var(--text-primary)] font-bold">H</kbd>
                      </div>
                      <div className="p-3.5 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between">
                        <span className="text-[var(--text-secondary)]">Reset / New Scan</span>
                        <kbd className="px-2 py-0.5 rounded bg-[var(--bg-pill)] text-[var(--text-primary)] font-bold">R</kbd>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'engine' && (
                <div className="space-y-4">
                  <div>
                    <label className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider font-mono block mb-2.5">
                      Runtime & Recovery
                    </label>
                    <EngineRecoveryPanel ollamaBaseUrl={localConfig.base_url} />
                  </div>

                  <div>
                    <label className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider font-mono block mb-2.5">
                      Media Analysis
                    </label>
                    <div className="p-4 rounded-2xl bg-[var(--bg-app)] space-y-4">
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <span className="text-xs font-bold text-[var(--text-primary)] block">
                            Local speech-to-text
                          </span>
                          <span className="text-[11px] text-[var(--text-muted)]">
                            Transcribes the full audio track with faster-whisper instead of describing it from metadata.
                          </span>
                        </div>
                        <input
                          type="checkbox"
                          checked={media.speech_enabled}
                          onChange={(e) => saveMedia({ ...media, speech_enabled: e.target.checked })}
                          className="w-4 h-4 accent-[var(--accent-lime)] rounded cursor-pointer shrink-0 mt-0.5"
                        />
                      </div>

                      <div className={media.speech_enabled ? '' : 'opacity-40 pointer-events-none' }>
                        <span className="text-[11px] font-semibold text-[var(--text-secondary)] block mb-2">
                          Transcription model (larger is slower, first use downloads)
                        </span>
                        <div className="grid grid-cols-4 gap-2">
                          {(media.available_asr_models ?? []).map((model) => {
                            const isSelected = media.asr_model === model;
                            return (
                              <button
                                key={model}
                                onClick={() => saveMedia({ ...media, asr_model: model })}
                                className={`py-2 rounded-xl text-xs font-semibold capitalize transition-all cursor-pointer ${
                                  isSelected
                                    ? 'bg-accent-active font-bold'
                                    : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                                }`}
                              >
                                {model}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div>
                        <span className="text-[11px] font-semibold text-[var(--text-secondary)] block mb-2">
                          Video frame samples per audit
                        </span>
                        <div className="grid grid-cols-3 gap-2">
                          {FRAME_SAMPLE_OPTIONS.map((count) => {
                            const isSelected = media.frame_sample_count === count;
                            return (
                              <button
                                key={count}
                                onClick={() => saveMedia({ ...media, frame_sample_count: count })}
                                className={`py-2 rounded-xl text-xs font-semibold transition-all cursor-pointer ${
                                  isSelected
                                    ? 'bg-accent-active font-bold'
                                    : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                                }`}
                              >
                                {count}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      {mediaNotice && (
                        <span className="text-[11px] font-mono text-[var(--accent-lime)]">{mediaNotice}</span>
                      )}
                    </div>
                  </div>

                  <div>
                    <label className="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wider font-mono block mb-2.5">
                      Inference Backend
                    </label>
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                      {[
                        { id: 'offline', label: 'Offline Heuristics', desc: 'Built-in (Zero Setup)' },
                        { id: 'ollama', label: 'Ollama (Local)', desc: 'Local Llama 3 / Mistral' },
                        { id: 'openai', label: 'OpenAI GPT-4o', desc: 'Cloud API Key' },
                      ].map((prov) => {
                        const isSelected = localConfig.provider === prov.id;
                        return (
                          <button
                            key={prov.id}
                            onClick={() => {
                              setLocalConfig({ ...localConfig, provider: prov.id as any });
                              setTestResult({ status: null, message: '' });
                            }}
                            className={`p-4 rounded-2xl text-left transition-all cursor-pointer ${
                              isSelected
                                ? 'bg-accent-active font-bold'
                                : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                            }`}
                          >
                            <span className="text-xs font-bold block mb-0.5">{prov.label}</span>
                            <span className={`text-[10px] ${isSelected ? 'opacity-85' : 'text-[var(--text-muted)]'}`}>
                              {prov.desc}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {localConfig.provider === 'ollama' && (
                    <div className="space-y-3 pt-2">
                      <div>
                        <label className="text-xs text-[var(--text-muted)] block mb-1">Ollama Base URL</label>
                        <input
                          type="text"
                          value={localConfig.base_url || 'http://localhost:11434'}
                          onChange={(e) => setLocalConfig({ ...localConfig, base_url: e.target.value })}
                          className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
                        />
                      </div>
                      <OllamaModelManager
                        baseUrl={localConfig.base_url || 'http://localhost:11434'}
                        selectedModel={localConfig.model || 'llama3:latest'}
                        onSelectModel={(model) => setLocalConfig({ ...localConfig, model })}
                      />
                    </div>
                  )}

                  {localConfig.provider === 'openai' && (
                    <div className="pt-2">
                      <label className="text-xs text-[var(--text-muted)] block mb-1">OpenAI API Key</label>
                      <div className="relative">
                        <input
                          type={showApiKey ? 'text' : 'password'}
                          value={localConfig.api_key || ''}
                          onChange={(e) => setLocalConfig({ ...localConfig, api_key: e.target.value })}
                          placeholder="sk-..."
                          className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] focus:outline-none pr-10"
                        />
                        <button
                          type="button"
                          onClick={() => setShowApiKey(!showApiKey)}
                          aria-label="Toggle API Key visibility"
                          className="absolute right-3.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                        >
                          {showApiKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                        </button>
                      </div>
                    </div>
                  )}

                  {testResult.status && (
                    <div
                      className={`p-4 rounded-2xl text-xs space-y-2 ${
                        testResult.status === 'ok'
                          ? 'bg-[var(--accent-lime)] text-on-accent font-semibold'
                          : 'bg-rose-500/15 text-rose-500'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          {testResult.status === 'ok' ? (
                            <Check className="w-4 h-4 stroke-[2.5]" />
                          ) : (
                            <AlertTriangle className="w-4 h-4 stroke-[2.5]" />
                          )}
                          <span className="font-medium">{testResult.message}</span>
                        </div>
                        {testResult.latency && (
                          <span className="font-mono text-[10px]">{testResult.latency}ms</span>
                        )}
                      </div>

                      {testResult.status === 'error' && (
                        <div className="pt-2 border-t border-rose-500/20 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                          <span className="text-[11px] text-rose-400">
                            Want instant verification without starting an Ollama daemon?
                          </span>
                          <button
                            onClick={handleSwitchToOffline}
                            className="px-3.5 py-1.5 rounded-full bg-[var(--accent-lime)] text-on-accent font-bold text-xs flex items-center gap-1.5 hover:opacity-95 transition-opacity self-start sm:self-auto cursor-pointer"
                          >
                            <span>Switch to Offline Engine</span>
                            <ArrowRight className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-3 pt-3">
                    <button
                      onClick={handleTestConnection}
                      disabled={isTesting}
                      className="px-4 py-2.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors flex items-center gap-2 cursor-pointer"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${isTesting ? 'animate-spin' : ''}`} />
                      <span>Test Connection</span>
                    </button>


                    <span className="ml-auto text-[11px] font-mono text-[var(--text-muted)]">
                      Active: {activeEngineSummary}
                    </span>

                    <button
                      onClick={handleSaveEngine}
                      className={`px-6 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider flex items-center gap-2 transition-all cursor-pointer ${
                        savedNotice
                          ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                          : 'bg-[var(--accent-lime)] text-on-accent hover:opacity-95'
                      }`}
                    >
                      {savedNotice && <Check className="w-3.5 h-3.5 stroke-[2.5]" />}
                      <span>{savedNotice ? 'Saved' : 'Save Engine Config'}</span>
                    </button>
                  </div>
                </div>
              )}

              {activeTab === 'data' && (
                <div className="space-y-4">
                  <div className="p-4 rounded-2xl bg-[var(--bg-app)] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div>
                      <span className="text-xs font-bold text-[var(--text-primary)] block">
                        Local Audit Repository & Content Lake
                      </span>
                      <span className="text-[11px] text-[var(--text-muted)]">
                        {historyCount} reports stored on disk. Purges all reports, spectrograms, and frames.
                      </span>
                    </div>
                    {onClearHistory && (
                      <button
                        onClick={handleClear}
                        disabled={isClearingCache}
                        className="px-4 py-2 rounded-full text-xs font-bold bg-rose-500 text-white hover:bg-rose-600 transition-all cursor-pointer disabled:opacity-60 shrink-0"
                      >
                        {isClearingCache ? 'Clearing Cache...' : 'Purge All History & Cache'}
                      </button>
                    )}
                  </div>

                  {clearMessage && (
                    <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-semibold text-center animate-fade-in">
                      {clearMessage}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
