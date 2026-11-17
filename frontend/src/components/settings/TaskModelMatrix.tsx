import React, { useEffect, useState } from 'react';
import { playSettingsSavedVoice } from '../../utils/credoVoice';
import {
  ArrowLeftRight,
  Bot,
  Mic,
  Eye,
  Volume2,
  Check,
  Loader2,
  Shield,
  HardDrive,
  Cloud,
  Cpu,
  Sliders,
  AlertCircle,
  RefreshCw,
  Languages,
  Zap,
} from 'lucide-react';
import {
  ChoiceCard,
  SettingsLoader,
  ToggleSwitch,
} from './SettingsUIComponents';
import { DropdownSelect, type DropdownOption } from '../common/DropdownSelect';

interface ModelOption {
  id: string;
  name: string;
  provider: string;
  installed?: boolean;
  recommended?: boolean;
}

interface TaskModelTarget {
  provider: string;
  model_id: string;
  base_url?: string;
  timeout_seconds?: number;
}

interface TaskFallbackConfig {
  task: string;
  primary: TaskModelTarget;
  fallback?: TaskModelTarget | null;
  enable_auto_fallback: boolean;
  safety_net?: string;
}

interface HardwareProfile {
  tier: 'low' | 'mid' | 'high' | 'ultra';
  summary: string;
  memory: { total_gb: number; available_gb: number; used_gb: number; percent: number };
  cpu: { cores: number; threads: number; arch: string; processor: string };
  gpu: { has_gpu: boolean; type: string; devices: any[]; ctranslate2_cuda_count: number; torch_cuda_available: boolean; mps_available: boolean };
}

interface HardwareRecommendations {
  whisper?: { device: string; model_size: string; compute_type: string; reason: string };
  llm?: { tier: string; recommended_family: string; recommended_models: string[]; note: string };
}

interface TaskModelsResponse {
  status: string;
  tasks: Record<string, TaskFallbackConfig>;
  execution_mode?: 'sequential' | 'parallel';
  catalog: Record<string, ModelOption[]>;
  available_providers_by_task: Record<string, string[]>;
  hardware_profile?: HardwareProfile;
  recommendations?: HardwareRecommendations;
  has_proper_recommendation?: boolean;
  installed_models?: Record<string, string[]>;
}

const TASK_META: Record<
  string,
  { title: string; description: string; icon: React.ComponentType<{ className?: string }> }
> = {
  claim_verification: {
    title: 'Claim & Intent Verification',
    description: 'Fact-checks extracted video claims against contextual transcripts and event archives.',
    icon: Bot,
  },
  speech_transcription: {
    title: 'Speech-to-Text Transcription',
    description: 'Transcribes spoken dialog from audio tracks into timestamped segments.',
    icon: Mic,
  },
  visual_detection: {
    title: 'Visual Deepfake & Synthetic Detection',
    description: 'Detects generative AI artifacts, face-swaps, and frame compression tampering.',
    icon: Eye,
  },
  audio_detection: {
    title: 'Audio Voice Clone Detection',
    description: 'Analyzes vocoder signatures and spectral rolloff for neural speech synthesis.',
    icon: Volume2,
  },
  text_translation: {
    title: 'Text Translation & Normalization',
    description: 'Translates non-English transcripts to English via Google Translate API or local models.',
    icon: Languages,
  },
  semantic_embeddings: {
    title: 'Cross-Modal Embeddings',
    description: 'Computes multimodal image-text vector embeddings for semantic alignment.',
    icon: Sliders,
  },
};

const PROVIDER_NAMES: Record<string, string> = {
  ollama: 'Ollama (Local LLM)',
  huggingface: 'Hugging Face (Serverless API)',
  huggingface_local: 'Hugging Face (Local Pipeline)',
  faster_whisper: 'faster-whisper (CTranslate2)',
  'google-translate': 'Google Translate API',
  whisper: 'Whisper Built-in Translate',
  subtitles: 'Embedded Captions / VTT',
  metadata_only: 'Metadata Extraction',
  algorithmic: 'Algorithmic Heuristics',
  hybrid_ensemble: 'Hybrid Forensic Ensemble',
  openai: 'OpenAI (GPT-4o)',
  anthropic: 'Anthropic (Claude)',
  offline: 'Deterministic Rules (Offline)',
  passthrough: 'Passthrough (English)',
};

const DEFAULT_FALLBACKS: Record<string, TaskModelTarget> = {
  claim_verification: { provider: 'offline', model_id: 'rule_engine' },
  speech_transcription: { provider: 'subtitles', model_id: 'vtt' },
  text_translation: { provider: 'google-translate', model_id: 'google-translate' },
  visual_detection: { provider: 'algorithmic', model_id: 'fft_ela_laplacian' },
  audio_detection: { provider: 'algorithmic', model_id: 'spectral_cutoff_flux' },
  semantic_embeddings: { provider: 'offline', model_id: 'lexical_bm25' },
};

type StrategyId = 'local' | 'cloud' | 'ensemble' | 'custom';

const STRATEGIES: Array<{
  id: StrategyId;
  title: string;
  hint: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  {
    id: 'local',
    title: 'All Local',
    hint: 'Ollama + faster-whisper only',
    icon: HardDrive,
  },
  {
    id: 'cloud',
    title: 'Cloud Boosted',
    hint: 'Hugging Face API, local failover',
    icon: Cloud,
  },
  {
    id: 'ensemble',
    title: 'Signal Ensemble',
    hint: 'Neural models + forensic signals',
    icon: Cpu,
  },
  {
    id: 'custom',
    title: 'Per-Task Custom',
    hint: 'Set every task yourself',
    icon: Sliders,
  },
];

const STRATEGY_LABELS: Record<StrategyId, string> = {
  local: 'All Local',
  cloud: 'Cloud Boosted',
  ensemble: 'Signal Ensemble',
  custom: 'Per-Task Custom',
};

type TaskRoute = {
  primary: TaskModelTarget;
  fallback: TaskModelTarget | null;
};

const STRATEGY_ROUTES: Record<Exclude<StrategyId, 'custom'>, Record<string, TaskRoute>> = {
  local: {
    claim_verification: {
      primary: { provider: 'ollama', model_id: 'llama3' },
      fallback: { provider: 'offline', model_id: 'rule_engine' },
    },
    speech_transcription: {
      primary: { provider: 'faster_whisper', model_id: 'auto' },
      fallback: { provider: 'subtitles', model_id: 'vtt' },
    },
    text_translation: {
      primary: { provider: 'huggingface_local', model_id: 'AI-pro11/indictrans2-indic-en-ct2-int8' },
      fallback: { provider: 'google-translate', model_id: 'google-translate' },
    },
    visual_detection: {
      primary: { provider: 'algorithmic', model_id: 'fft_ela_laplacian' },
      fallback: null,
    },
    audio_detection: {
      primary: { provider: 'algorithmic', model_id: 'spectral_cutoff_flux' },
      fallback: null,
    },
    semantic_embeddings: {
      primary: { provider: 'offline', model_id: 'lexical_bm25' },
      fallback: null,
    },
  },
  cloud: {
    claim_verification: {
      primary: { provider: 'huggingface', model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct' },
      fallback: { provider: 'ollama', model_id: 'llama3' },
    },
    speech_transcription: {
      primary: { provider: 'huggingface', model_id: 'openai/whisper-large-v3-turbo' },
      fallback: { provider: 'faster_whisper', model_id: 'auto' },
    },
    text_translation: {
      primary: { provider: 'huggingface_local', model_id: 'AI-pro11/indictrans2-indic-en-ct2-int8' },
      fallback: { provider: 'google-translate', model_id: 'google-translate' },
    },
    visual_detection: {
      primary: { provider: 'huggingface', model_id: 'dima806/deepfake_vs_real_image_detection' },
      fallback: { provider: 'algorithmic', model_id: 'fft_ela_laplacian' },
    },
    audio_detection: {
      primary: { provider: 'huggingface', model_id: 'facebook/wav2vec2-base' },
      fallback: { provider: 'algorithmic', model_id: 'spectral_cutoff_flux' },
    },
    semantic_embeddings: {
      primary: { provider: 'huggingface', model_id: 'openai/clip-vit-base-patch32' },
      fallback: { provider: 'offline', model_id: 'lexical_bm25' },
    },
  },
  ensemble: {
    claim_verification: {
      primary: { provider: 'ollama', model_id: 'llama3' },
      fallback: { provider: 'huggingface', model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct' },
    },
    speech_transcription: {
      primary: { provider: 'faster_whisper', model_id: 'auto' },
      fallback: { provider: 'subtitles', model_id: 'vtt' },
    },
    text_translation: {
      primary: { provider: 'huggingface_local', model_id: 'AI-pro11/indictrans2-indic-en-ct2-int8' },
      fallback: { provider: 'google-translate', model_id: 'google-translate' },
    },
    visual_detection: {
      primary: { provider: 'hybrid_ensemble', model_id: 'hybrid_ensemble' },
      fallback: { provider: 'algorithmic', model_id: 'fft_ela_laplacian' },
    },
    audio_detection: {
      primary: { provider: 'hybrid_ensemble', model_id: 'hybrid_ensemble' },
      fallback: { provider: 'algorithmic', model_id: 'spectral_cutoff_flux' },
    },
    semantic_embeddings: {
      primary: { provider: 'offline', model_id: 'lexical_bm25' },
      fallback: { provider: 'huggingface', model_id: 'openai/clip-vit-base-patch32' },
    },
  },
};

const sameTarget = (
  a: TaskModelTarget | null | undefined,
  b: TaskModelTarget | null | undefined
): boolean => a?.provider === b?.provider && a?.model_id === b?.model_id;

const sanitizeTasks = (
  raw: Record<string, any> | null | undefined
): Record<string, TaskFallbackConfig> => {
  if (!raw || typeof raw !== 'object') return {};
  const clean: Record<string, TaskFallbackConfig> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (
      key !== 'execution_mode' &&
      key !== 'status' &&
      key !== 'message' &&
      value &&
      typeof value === 'object' &&
      (value as any).primary &&
      typeof (value as any).primary === 'object'
    ) {
      clean[key] = {
        task: (value as any).task || key,
        primary: {
          provider: (value as any).primary.provider || 'offline',
          model_id: (value as any).primary.model_id || 'default',
          base_url: (value as any).primary.base_url,
          timeout_seconds: (value as any).primary.timeout_seconds,
        },
        fallback:
          (value as any).fallback && typeof (value as any).fallback === 'object'
            ? {
                provider: (value as any).fallback.provider || 'offline',
                model_id: (value as any).fallback.model_id || 'default',
                base_url: (value as any).fallback.base_url,
                timeout_seconds: (value as any).fallback.timeout_seconds,
              }
            : null,
        enable_auto_fallback: Boolean((value as any).enable_auto_fallback),
        safety_net: (value as any).safety_net,
      };
    }
  }
  return clean;
};

const applyStrategyRoutes = (
  current: Record<string, TaskFallbackConfig>,
  preset: Exclude<StrategyId, 'custom'>
): Record<string, TaskFallbackConfig> => {
  const updated = sanitizeTasks(current);
  for (const [taskKey, route] of Object.entries(STRATEGY_ROUTES[preset])) {
    const existing = updated[taskKey];
    if (!existing) continue;
    updated[taskKey] = {
      ...existing,
      primary: { ...route.primary },
      fallback: route.fallback ? { ...route.fallback } : null,
      enable_auto_fallback: Boolean(route.fallback),
    };
  }
  return updated;
};

const matchesStrategy = (
  tasks: Record<string, TaskFallbackConfig>,
  preset: Exclude<StrategyId, 'custom'>
): boolean =>
  Object.entries(STRATEGY_ROUTES[preset]).every(([taskKey, route]) => {
    const cfg = tasks[taskKey];
    if (!cfg) return true;
    return sameTarget(cfg.primary, route.primary) && sameTarget(cfg.fallback, route.fallback);
  });

const detectStrategy = (tasks: Record<string, TaskFallbackConfig>): StrategyId => {
  const presets: Array<Exclude<StrategyId, 'custom'>> = ['local', 'cloud', 'ensemble'];
  for (const preset of presets) {
    if (matchesStrategy(tasks, preset)) return preset;
  }
  return 'custom';
};

const STRATEGY_STORAGE_KEY = 'credo.taskRouting.strategy';

const readStoredStrategy = (): StrategyId | null => {
  try {
    const stored = window.localStorage.getItem(STRATEGY_STORAGE_KEY);
    return stored === 'local' || stored === 'cloud' || stored === 'ensemble' || stored === 'custom'
      ? stored
      : null;
  } catch {
    return null;
  }
};

const LOCAL_PROVIDERS = new Set(['ollama', 'huggingface_local', 'faster_whisper']);

const ModelSelector: React.FC<{
  provider: string;
  modelId: string;
  catalog: ModelOption[];
  providers: string[];
  hasProperRecommendation?: boolean;
  onSelect: (provider: string, modelId: string) => void;
  disabled?: boolean;
}> = ({
  provider,
  modelId,
  catalog,
  providers,
  hasProperRecommendation = false,
  onSelect,
  disabled = false,
}) => {
  const isCatalogModel = catalog.some((m) => m.provider === provider && m.id === modelId);
  const [isCustomInput, setIsCustomInput] = useState(!isCatalogModel && Boolean(modelId));

  useEffect(() => {
    const isKnown = catalog.some((m) => m.provider === provider && m.id === modelId);
    if (!isKnown && modelId) {
      setIsCustomInput(true);
    } else {
      setIsCustomInput(false);
    }
  }, [provider, modelId, catalog]);

  const modelOptions: DropdownOption[] = [];
  const handledProviders = new Set<string>();

  const processProviderModels = (p: string) => {
    handledProviders.add(p);
    const pModels = catalog.filter((m) => m.provider === p);
    if (pModels.length === 0) return;

    let available = pModels;
    if (LOCAL_PROVIDERS.has(p)) {
      if (hasProperRecommendation) {
        available = pModels.filter((m) => m.installed || m.recommended || m.id === modelId);
      } else {
        available = pModels.filter((m) => m.installed || m.id === modelId);
      }
    }

    const sorted = [...available].sort((a, b) => {
      const aInst = Boolean(a.installed);
      const bInst = Boolean(b.installed);
      if (aInst !== bInst) return aInst ? -1 : 1;
      return 0;
    });

    const groupLabel = PROVIDER_NAMES[p] || p;
    sorted.forEach((m) => {
      const isLocal = LOCAL_PROVIDERS.has(m.provider);
      const needsDownload = isLocal && !m.installed;
      modelOptions.push({
        id: `${m.provider}:::${m.id}`,
        label: m.name,
        hint: m.id !== m.name ? m.id : undefined,
        group: groupLabel,
        isInstalled: m.installed,
        needsDownload,
      });
    });
  };

  providers.forEach(processProviderModels);

  catalog.forEach((m) => {
    if (!handledProviders.has(m.provider)) {
      processProviderModels(m.provider);
    }
  });

  modelOptions.push({
    id: '__custom__',
    label: 'Custom Model ID…',
    hint: 'Specify custom repository or model ID',
    group: 'Custom',
  });

  const selectedCompositeValue = isCustomInput ? '__custom__' : `${provider}:::${modelId}`;

  return (
    <div className="space-y-2">
      <DropdownSelect
        value={selectedCompositeValue}
        options={modelOptions}
        disabled={disabled}
        buttonClassName="bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] text-[var(--text-primary)]"
        onChange={(newVal) => {
          if (newVal === '__custom__') {
            setIsCustomInput(true);
          } else {
            setIsCustomInput(false);
            const sep = newVal.indexOf(':::');
            if (sep !== -1) {
              const newProv = newVal.substring(0, sep);
              const newModel = newVal.substring(sep + 3);
              onSelect(newProv, newModel);
            }
          }
        }}
      />

      {isCustomInput && (
        <div className="mt-2 p-3.5 rounded-2xl bg-[var(--bg-app)] space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <label className="text-[10px] font-mono font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Custom Provider & Model
            </label>
            <button
              type="button"
              onClick={() => {
                const first = catalog[0];
                if (first) {
                  setIsCustomInput(false);
                  onSelect(first.provider, first.id);
                }
              }}
              className="text-[10px] text-[var(--accent-lime)] hover:underline font-mono cursor-pointer"
            >
              Back to Presets
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <div className="sm:col-span-1">
              <DropdownSelect
                value={provider}
                options={providers.map((p) => ({ id: p, label: PROVIDER_NAMES[p] || p }))}
                disabled={disabled}
                onChange={(nextProvider) => onSelect(nextProvider, modelId)}
                buttonClassName="bg-[var(--bg-surface)] hover:bg-[var(--bg-pill)] font-mono text-[var(--text-primary)]"
                menuClassName="min-w-[12rem]"
              />
            </div>
            <div className="sm:col-span-2">
              <input
                type="text"
                value={modelId}
                disabled={disabled}
                onChange={(e) => onSelect(provider, e.target.value)}
                placeholder="e.g. meta-llama/Llama-3.2-3B or custom:latest"
                className="w-full px-3.5 py-2.5 rounded-xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
              />
            </div>
          </div>
          <span className="text-[10px] text-[var(--text-muted)] font-mono block px-0.5">
            Direct model identifier routed via {PROVIDER_NAMES[provider] || provider}.
          </span>
        </div>
      )}
    </div>
  );
};

export const TaskModelMatrix: React.FC<{ onTasksUpdated?: () => void }> = ({ onTasksUpdated }) => {
  const [data, setData] = useState<TaskModelsResponse | null>(null);
  const [tasks, setTasks] = useState<Record<string, TaskFallbackConfig>>({});
  const [dispatchMode, setDispatchMode] = useState<'sequential' | 'parallel'>('sequential');
  const [loading, setLoading] = useState<boolean>(true);
  const [saving, setSaving] = useState<boolean>(false);
  const [swapping, setSwapping] = useState<string | null>(null);
  const [selectedPreset, setSelectedPreset] = useState<StrategyId>(
    () => readStoredStrategy() ?? 'local'
  );
  const [dirty, setDirty] = useState<boolean>(false);
  const [savedNotice, setSavedNotice] = useState<boolean>(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchTasks = async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await fetch('/api/v1/settings/models/tasks');
      if (!res.ok) {
        throw new Error(`Server returned HTTP ${res.status}: ${res.statusText}`);
      }
      const json: TaskModelsResponse = await res.json();
      setData(json);

      if (json.execution_mode === 'parallel' || json.execution_mode === 'sequential') {
        setDispatchMode(json.execution_mode);
      }

      const serverTasks = sanitizeTasks(json.tasks);
      const stored = readStoredStrategy();
      if (stored && stored !== 'custom') {
        const applied = applyStrategyRoutes(serverTasks, stored);
        setTasks(applied);
        setDirty(!matchesStrategy(serverTasks, stored));
        setSelectedPreset(stored);
      } else {
        setTasks(serverTasks);
        setSelectedPreset(stored ?? detectStrategy(serverTasks));
        setDirty(false);
      }
    } catch (e: any) {
      setError(e.message || 'Could not fetch task models. Check if Credo backend is running.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchTasks();
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(STRATEGY_STORAGE_KEY, selectedPreset);
    } catch {}
  }, [selectedPreset]);

  const handleSwap = async (taskKey: string) => {
    const taskCfg = tasks[taskKey];
    if (!taskCfg?.fallback) {
      setError(`Cannot swap: Fallback is disabled for ${TASK_META[taskKey]?.title || taskKey}.`);
      setTimeout(() => setError(null), 3000);
      return;
    }

    try {
      setSwapping(taskKey);
      setMessage(null);
      setError(null);

      const prevPrimary = { ...taskCfg.primary };
      const prevFallback = { ...taskCfg.fallback };
      const optimisticallyUpdated = {
        ...tasks,
        [taskKey]: {
          ...taskCfg,
          primary: prevFallback,
          fallback: prevPrimary,
        },
      };
      setTasks(optimisticallyUpdated);
      setSelectedPreset('custom');

      const res = await fetch('/api/v1/settings/models/tasks/swap', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task: taskKey }),
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || 'Failed to swap primary and fallback on backend.');
      }

      const json = await res.json();
      if (json.tasks) {
        setTasks(sanitizeTasks(json.tasks));
      }
      setDirty(false);
      setMessage(`Swapped Primary & Fallback for ${TASK_META[taskKey]?.title || taskKey}.`);
      onTasksUpdated?.();
      setTimeout(() => setMessage(null), 3500);
    } catch (e: any) {
      setError(e.message || 'Swap failed.');
      void fetchTasks();
      setTimeout(() => setError(null), 4000);
    } finally {
      setSwapping(null);
    }
  };

  const handleToggleFallback = (taskKey: string, enabled: boolean) => {
    const taskCfg = tasks[taskKey];
    if (!taskCfg) return;

    setSelectedPreset('custom');
    setDirty(true);
    if (!enabled) {
      setTasks({
        ...tasks,
        [taskKey]: {
          ...taskCfg,
          fallback: null,
          enable_auto_fallback: false,
        },
      });
    } else {
      const defaultFb = DEFAULT_FALLBACKS[taskKey] || { provider: 'offline', model_id: 'default' };
      setTasks({
        ...tasks,
        [taskKey]: {
          ...taskCfg,
          fallback: defaultFb,
          enable_auto_fallback: true,
        },
      });
    }
  };

  const handleSaveAll = async () => {
    try {
      setSaving(true);
      setMessage(null);
      setError(null);
      const res = await fetch('/api/v1/settings/models/tasks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tasks, execution_mode: dispatchMode }),
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Save failed with status ${res.status}`);
      }

      const json = await res.json();
      if (json.tasks) {
        const clean = sanitizeTasks(json.tasks);
        setTasks(clean);
        setSelectedPreset(detectStrategy(clean));
      }
      if (json.execution_mode === 'parallel' || json.execution_mode === 'sequential') {
        setDispatchMode(json.execution_mode);
      }
      setDirty(false);
      setSavedNotice(true);
      void playSettingsSavedVoice();
      setTimeout(() => setSavedNotice(false), 2400);
      onTasksUpdated?.();
    } catch (e: any) {
      setError(e.message || 'Failed to persist task routing.');
      setTimeout(() => setError(null), 4500);
    } finally {
      setSaving(false);
    }
  };

  const applyPreset = (preset: StrategyId) => {
    setSelectedPreset(preset);

    if (preset === 'custom') {
      setMessage('Per-task routing active. Edit any task below, then save.');
      setTimeout(() => setMessage(null), 3500);
      return;
    }

    setTasks(applyStrategyRoutes(tasks, preset));
    setDirty(true);
    setMessage(`Applied ${STRATEGY_LABELS[preset]}. Save task routing to keep it.`);
  };

  if (loading) {
    return (
      <div className="animate-state-in">
        <SettingsLoader label="Loading model routing…" />
      </div>
    );
  }

  if (error && Object.keys(tasks).length === 0) {
    return (
      <div className="p-6 rounded-2xl bg-[var(--bg-card)] border border-[var(--accent-orange-bg)] space-y-4">
        <div className="flex items-center gap-2.5 text-[var(--accent-orange)]">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <span className="text-xs font-bold font-mono">Could not connect to task routing API</span>
        </div>
        <p className="text-xs text-[var(--text-muted)]">{error}</p>
        <button
          type="button"
          onClick={fetchTasks}
          className="flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Retry Connection</span>
        </button>
      </div>
    );
  }

  const catalog = data?.catalog || {};
  const providersByTask = data?.available_providers_by_task || {};

  return (
    <div className="space-y-8 animate-state-in">
      <div className="space-y-2">
        <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono block">
          Routing Strategy
        </span>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {STRATEGIES.map((strategy) => {
            const Icon = strategy.icon;
            return (
              <ChoiceCard
                key={strategy.id}
                icon={<Icon className="w-5 h-5 stroke-[2]" />}
                title={strategy.title}
                hint={strategy.hint}
                selected={selectedPreset === strategy.id}
                onClick={() => applyPreset(strategy.id)}
              />
            );
          })}
        </div>
      </div>

      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono block">
            Fallback Execution Strategy
          </span>
          <span className="text-[10px] font-mono text-[var(--text-muted)]">
            Controls failover priority and concurrency
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <ChoiceCard
            icon={<Shield className="w-5 h-5 stroke-[2]" />}
            title="Sequential Waterfall"
            hint="Priority Cascade: Primary runs first. Fallback executes only if Primary times out or fails."
            status="Recommended · Resource Efficient"
            tone="ok"
            selected={dispatchMode === 'sequential'}
            onClick={() => {
              setDispatchMode('sequential');
              setDirty(true);
            }}
          />
          <ChoiceCard
            icon={<Zap className="w-5 h-5 stroke-[2]" />}
            title="Parallel Race"
            hint="Speculative Execution: Primary and Fallback run concurrently; fastest verdict wins."
            status="Lowest Latency · Higher Compute"
            tone="warn"
            selected={dispatchMode === 'parallel'}
            onClick={() => {
              setDispatchMode('parallel');
              setDirty(true);
            }}
          />
        </div>
      </div>

      <div className="space-y-6">
        <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono block pt-1">
          Forensic Tasks Routing
        </span>

        <div className="space-y-8">
          {Object.entries(tasks)
            .filter(([taskKey, taskCfg]) => taskKey !== 'execution_mode' && taskCfg && typeof taskCfg === 'object' && taskCfg.primary)
            .map(([taskKey, taskCfg]) => {
            const meta = TASK_META[taskKey] || {
              title: taskKey,
              description: 'Forensic analysis pipeline module.',
              icon: Shield,
            };
            const Icon = meta.icon;
            const taskCatalog = catalog[taskKey] || [];
            const primaryProvider = taskCfg.primary?.provider || 'offline';
            const primaryModelId = taskCfg.primary?.model_id || 'default';
            const fallbackProvider = taskCfg.fallback?.provider || 'offline';
            const fallbackModelId = taskCfg.fallback?.model_id || 'default';
            const taskProviders = Array.from(
              new Set(
                providersByTask[taskKey] || [
                  primaryProvider,
                  fallbackProvider,
                ]
              )
            );
            const hasFallback = Boolean(taskCfg.fallback);

            return (
              <div
                key={taskKey}
                className="space-y-4 pb-7 border-b border-[var(--border-subtle)]/40 last:border-b-0 last:pb-0"
              >
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <h4 className="text-xs font-bold font-display uppercase tracking-wider text-[var(--text-primary)] flex items-center gap-1.5">
                      <Icon className="w-3.5 h-3.5 text-[var(--accent-lime)] stroke-[2.2]" />
                      <span>{meta.title}</span>
                    </h4>
                    <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
                  </div>

                  <button
                    type="button"
                    onClick={() => handleSwap(taskKey)}
                    disabled={swapping === taskKey || !hasFallback}
                    title={
                      hasFallback
                        ? 'Swap Primary and Fallback engines'
                        : 'Enable failover engine below to swap'
                    }
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
                  >
                    <ArrowLeftRight
                      className={`w-3 h-3 text-[var(--accent-lime)] ${
                        swapping === taskKey ? 'animate-spin' : ''
                      }`}
                    />
                    <span>Swap</span>
                  </button>
                </div>

              <div className="space-y-3">
                <div className="space-y-1.5">
                  <span className="text-[10px] font-bold uppercase tracking-wider font-mono text-[var(--text-muted)] block">
                    Primary Engine
                  </span>

                  <ModelSelector
                    provider={primaryProvider}
                    modelId={primaryModelId}
                    catalog={taskCatalog}
                    providers={taskProviders}
                    hasProperRecommendation={data?.has_proper_recommendation ?? false}
                    onSelect={(newProv, newModelId) => {
                      setSelectedPreset('custom');
                      setDirty(true);
                      setTasks({
                        ...tasks,
                        [taskKey]: {
                          ...taskCfg,
                          primary: {
                            ...(taskCfg.primary || {}),
                            provider: newProv,
                            model_id: newModelId,
                          },
                        },
                      });
                    }}
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-bold uppercase tracking-wider font-mono text-[var(--text-muted)]">
                      Fallback Engine
                    </span>
                    <ToggleSwitch
                      checked={hasFallback}
                      onChange={(enabled) => handleToggleFallback(taskKey, enabled)}
                    />
                  </div>

                  {hasFallback ? (
                    <ModelSelector
                      provider={fallbackProvider}
                      modelId={fallbackModelId}
                      catalog={taskCatalog}
                      providers={taskProviders}
                      hasProperRecommendation={data?.has_proper_recommendation ?? false}
                      onSelect={(newProv, newModelId) => {
                        setSelectedPreset('custom');
                        setDirty(true);
                        setTasks({
                          ...tasks,
                          [taskKey]: {
                            ...taskCfg,
                            fallback: {
                              provider: newProv,
                              model_id: newModelId,
                            },
                          },
                        });
                      }}
                    />
                  ) : (
                    <div className="h-10 px-3.5 rounded-xl bg-[var(--bg-app)] text-xs text-[var(--text-muted)] flex items-center justify-between">
                      <span>No automatic failover configured</span>
                      <button
                        type="button"
                        onClick={() => handleToggleFallback(taskKey, true)}
                        className="text-xs font-semibold text-[var(--accent-lime)] hover:underline cursor-pointer shrink-0"
                      >
                        + Enable Fallback
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>
          );
        })}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-end gap-3 pt-2">
        <button
          type="button"
          onClick={() => applyPreset('local')}
          disabled={saving}
          className="px-4 py-2.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors flex items-center gap-2 cursor-pointer disabled:opacity-60"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Reset to All Local</span>
        </button>

        <button
          type="button"
          onClick={handleSaveAll}
          disabled={saving}
          className={`px-6 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider flex items-center gap-2 transition-all cursor-pointer disabled:opacity-60 ${
            savedNotice
              ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
              : 'bg-[var(--accent-lime)] text-on-accent hover:opacity-95'
          }`}
        >
          {saving ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : savedNotice ? (
            <Check className="w-3.5 h-3.5 stroke-[2.5]" />
          ) : null}
          <span>{savedNotice ? 'Saved' : saving ? 'Saving...' : 'Save Task Routing'}</span>
        </button>
      </div>

      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] font-mono text-[var(--text-muted)]">
          <span className="break-words">
            Active strategy:{' '}
            <span className="text-[var(--text-secondary)]">{STRATEGY_LABELS[selectedPreset]}</span>
            {' · '}
            Dispatch: <span className="text-[var(--text-secondary)]">{dispatchMode === 'parallel' ? 'Parallel Race' : 'Sequential Waterfall'}</span>
          </span>
          <span className="shrink-0">Applies to all detection runs</span>
        </div>

        {dirty && (
          <span className="text-[11px] text-[var(--accent-orange)] font-mono flex items-center gap-1.5 pt-0.5">
            <AlertCircle className="w-3 h-3 shrink-0" />
            Unsaved changes — save task routing to apply
          </span>
        )}

        {message && (
          <span className="text-[11px] text-[var(--accent-lime)] font-mono flex items-center gap-1.5 pt-0.5">
            <Check className="w-3 h-3 stroke-[2.5]" />
            {message}
          </span>
        )}

        {error && (
          <span className="text-[11px] text-[var(--accent-danger)] font-mono block pt-0.5">
            {error}
          </span>
        )}
      </div>
    </div>
  );
};
