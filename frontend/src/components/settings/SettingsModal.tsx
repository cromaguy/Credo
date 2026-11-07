import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  X,
  Cpu,
  Zap,
  RefreshCw,
  Loader2,
  Eye,
  Palette,
  Database,
  Code2,
  Sun,
  Moon,
  Laptop,
  Check,
  AlertTriangle,
  ArrowRight,
  Settings,
  Search,
  Copy,
  ChevronRight,
  Activity,
  ShieldCheck,
  HardDrive,
  Cloud,
  Server,
  Info,
  Users,
  KeyRound,
  Film,
  LayoutGrid,
  LayoutList,
  Wrench,
  FolderOpen,
  Download,
  RotateCw,
} from 'lucide-react';
import { AUTO_OLLAMA_MODEL, isAutoModel, isModelInstalled } from '../../utils/ollama';
import type { SystemToolsTelemetry, ToolRunStatus } from '../../types/credo';
import {
  fetchToolsTelemetry,
  saveFFmpegConfig,
  resetFFmpegConfig,
  installFFmpeg,
  restartOllama,
  fetchTranscriptionSettings,
  saveTranscriptionSettings,
  saveIngestionSettings,
} from '../../utils/system';
import { DropdownSelect } from '../common/DropdownSelect';
import type { LLMConfig, OllamaStatus, VerificationJob, TranscriptionConfig } from '../../types/credo';
import { ACCENTS, type AccentId, type ThemeMode } from '../../hooks/useTheme';
import type { UserPreferences } from '../../hooks/usePreferences';
import { OllamaModelManager } from './OllamaModelManager';
import { RuntimeLogsPanel } from './RuntimeLogsPanel';
import { ApiKeysPanel } from './ApiKeysPanel';
import { CredoLogo } from '../common/CredoLogo';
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
  /** Jumps to the Monitoring dashboard from the diagnostics row. */
  onOpenMonitoring?: () => void;
  openTab?: SettingsTab;
}

const MODAL_EXIT_MS = 200;

interface MediaSettings {
  // Speech engine/model live in the Transcription tab (single source of truth).
  frame_sample_count: number;
}

const FRAME_SAMPLE_OPTIONS = [12, 30, 60];

const CardPill: React.FC<{ text: string; tone?: 'ok' | 'warn' | 'neutral' }> = ({
  text,
  tone = 'neutral',
}) => (
  <span
    className={`flex items-center gap-1.5 w-full min-w-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold whitespace-nowrap overflow-hidden ${
      tone === 'ok'
        ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
        : tone === 'warn'
          ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
          : 'bg-[var(--bg-pill)] text-[var(--text-secondary)]'
    }`}
  >
    <span className="w-1.5 h-1.5 rounded-full bg-current shrink-0" />
    <span className="truncate">{text}</span>
  </span>
);

/** Same silhouette as the AI Engine switcher cards: icon, title, status pill. */
const ChoiceCard: React.FC<{
  icon: React.ReactNode;
  title: string;
  hint?: string;
  status?: string;
  tone?: 'ok' | 'warn' | 'neutral';
  selected?: boolean;
  onClick: () => void;
}> = ({ icon, title, hint, status, tone = 'neutral', selected = false, onClick }) => (
  <button
    onClick={onClick}
    aria-pressed={selected}
    className={`p-3.5 rounded-2xl text-left transition-all cursor-pointer flex flex-col ${
      selected
        ? 'bg-accent-active font-bold'
        : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
    }`}
  >
    <span className="flex items-start justify-between w-full">
      {icon}
      {selected && <Check className="w-3.5 h-3.5 stroke-[2.5]" />}
    </span>
    <span className="text-sm font-bold font-display block mt-2.5">{title}</span>
    {hint && (
      <span className="text-[10px] block mt-1 opacity-70 leading-snug">{hint}</span>
    )}
    {status && (
      <span className="block mt-1.5">
        <CardPill text={status} tone={tone} />
      </span>
    )}
  </button>
);

const SettingCard: React.FC<{
  icon?: React.ReactNode;
  title: string;
  description?: string;
  right?: React.ReactNode;
  children?: React.ReactNode;
}> = ({ icon, title, description, right, children }) => (
  <div className="p-4 rounded-2xl bg-[var(--bg-app)]">
    <div className="flex items-start justify-between gap-3">
      <div className="min-w-0">
        <span className="flex items-center gap-2 text-xs font-bold text-[var(--text-primary)]">
          {icon}
          {title}
        </span>
        {description && (
          <p className="text-[11px] text-[var(--text-muted)] mt-1 leading-snug">{description}</p>
        )}
      </div>
      {right && <div className="shrink-0">{right}</div>}
    </div>
    {children && <div className="mt-3">{children}</div>}
  </div>
);

const ToggleSwitch: React.FC<{ checked: boolean; onChange: (value: boolean) => void }> = ({
  checked,
  onChange,
}) => (
  <label className="relative inline-flex items-center cursor-pointer">
    <input
      type="checkbox"
      checked={checked}
      onChange={(e) => onChange(e.target.checked)}
      className="sr-only peer"
    />
    <div className="w-11 h-6 bg-[var(--bg-pill)] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-[var(--accent-lime)]"></div>
  </label>
);

/** Turns configured-state + last real run into the status a card shows. */
const toolStatus = (
  tool?: {
    status?: string;
    configured?: boolean;
    last_run?: ToolRunStatus | null;
  }
): { label: string; tone: 'ok' | 'warn' | 'neutral' } => {
  if (!tool) return { label: 'Checking…', tone: 'neutral' };

  const status = tool.status ?? 'unknown';
  const base =
    status === 'ready'
      ? 'Ready'
      : status === 'disabled'
        ? 'Disabled'
        : status === 'misconfigured'
          ? 'Misconfigured'
          : status === 'missing'
            ? 'Not installed'
            : status === 'error'
              ? 'Error'
              : status;

  const run = tool.last_run;
  if (run?.last_ok === false) return { label: `${base} · last run failed`, tone: 'warn' };
  if (run?.last_ok === true) {
    return { label: `${base} · last run ok`, tone: status === 'ready' ? 'ok' : 'neutral' };
  }
  if (status === 'ready') return { label: `${base} · no runs yet`, tone: 'neutral' };
  if (status === 'disabled') return { label: base, tone: 'neutral' };
  return { label: base, tone: 'warn' };
};

const formatRunTime = (iso?: string | null): string => {
  if (!iso) return 'never';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
};

/** Tabs other screens deep-link into. Each maps onto a leaf of the settings tree. */
export type SettingsTab =
  | 'general'
  | 'appearance'
  | 'developer'
  | 'productivity'
  | 'engine'
  | 'data'
  | 'tools'
  | 'logs';

type IconType = React.ComponentType<{ className?: string }>;

interface NavNode {
  id: string;
  label: string;
  icon?: IconType;
  keywords?: string;
  description?: string;
  /** Only this node drills into another navigation level inside the right pane. */
  nested?: boolean;
  children?: NavNode[];
}

const NAV: NavNode[] = [
  {
    id: 'general',
    label: 'General',
    icon: Settings,
    children: [
      {
        id: 'general.setup',
        label: 'Guided setup',
        keywords: 'onboarding wizard first run start over',
      },
      {
        id: 'general.runtime',
        label: 'Processes',
        keywords: 'runtime recovery restart backend ollama engine status repair daemon',
        description: 'Start, restart or repair the backend and Ollama processes.',
      },
    ],
  },
  {
    id: 'appearance',
    label: 'Appearance',
    icon: Palette,
    children: [
      {
        id: 'appearance.theme',
        label: 'Theme & color',
        keywords: 'dark light system accent palette emerald',
      },
      {
        id: 'appearance.density',
        label: 'Density',
        keywords: 'compact comfortable spacing layout',
      },
    ],
  },
  {
    id: 'engine',
    label: 'AI Engine',
    icon: Cpu,
    nested: true,
    children: [
      {
        id: 'engine.llm',
        label: 'Local LLMs',
        keywords: 'ollama llama local models',
        description: 'On-device models served by a local Ollama daemon.',
        children: [
          {
            id: 'engine.llm.ollama',
            label: 'Ollama',
            keywords: 'base url host port daemon models pull tags',
            description: 'Daemon address, status and installed models.',
          },
        ],
      },
      {
        id: 'engine.keys',
        label: 'API Keys',
        keywords: 'api key secret token credential openai anthropic youtube fact check provider',
        description: 'Optional provider credentials saved on this machine.',
      },
      {
        id: 'engine.cloud',
        label: 'Cloud LLMs',
        keywords: 'cloud providers api key remote openai anthropic',
        description: 'Hosted models that bill per request.',
        children: [
          {
            id: 'engine.cloud.openai',
            label: 'OpenAI',
            keywords: 'gpt api key secret model',
            description: 'GPT models through an API key.',
          },
          {
            id: 'engine.cloud.anthropic',
            label: 'Anthropic',
            keywords: 'claude api key secret model',
            description: 'Claude models through an API key.',
          },
        ],
      },
    ],
  },
  {
    id: 'tools',
    label: 'Tools',
    icon: Wrench,
    nested: true,
    children: [
      {
        id: 'tools.transcription',
        label: 'Transcription',
        keywords: 'speech asr whisper hindi language subtitles transcription fallbacks models translate',
        description: 'Multi-language speech-to-text, translation, and Whisper fallback chain.',
      },
      {
        id: 'tools.ffmpeg',
        label: 'Media Demuxing',
        keywords: 'ffmpeg ffprobe media video demuxing path install download convert audio executable',
        description: 'Frame extraction, audio track splitting, and stream decoding via FFmpeg.',
      },
      {
        id: 'tools.ingestion',
        label: 'Stream Ingestion',
        keywords: 'yt-dlp stream broker youtube twitter reels tiktok video download content lake',
        description: 'Remote video downloading and streaming buffer management via yt-dlp.',
      },
      {
        id: 'tools.vision',
        label: 'Visual Forensics',
        keywords: 'frames samples visual stills coverage vision classifier ssim ela fft',
        description: 'Frame sampling depth and computer vision heuristics.',
      },
      {
        id: 'tools.health',
        label: 'Runtime health',
        keywords: 'runs failures last error status health registry telemetry',
        description: 'Live operational telemetry and health checks across all forensic pipeline stages.',
      },
    ],
  },
  {
    id: 'data',
    label: 'Data',
    icon: Database,
    children: [
      {
        id: 'data.history',
        label: 'History & cache',
        keywords: 'purge clear reports storage content lake disk',
      },
      {
        id: 'data.addresses',
        label: 'Server addresses',
        keywords: 'url localhost port api endpoint docs health link',
      },
    ],
  },
  {
    id: 'productivity',
    label: 'Productivity',
    icon: Zap,
    children: [
      {
        id: 'productivity.automation',
        label: 'Automation',
        keywords: 'paste export sound chime auto analyze',
      },
      {
        id: 'productivity.shortcuts',
        label: 'Keyboard shortcuts',
        keywords: 'hotkeys keys ctrl',
      },
    ],
  },
  {
    id: 'about',
    label: 'About',
    icon: Info,
    keywords: 'version build release documentation api license credits',
  },
  {
    id: 'developer',
    label: 'Developer',
    icon: Code2,
    children: [
      {
        id: 'developer.mode',
        label: 'Developer mode',
        keywords: 'forensic engineer terminology signals',
      },
      {
        id: 'developer.logs',
        label: 'Runtime logs',
        keywords: 'log debug error traceback silent failures console buffer backend',
        description: 'Every captured backend and browser log line, including silent failures.',
      },
    ],
  },
];

const LEGACY_LEAF: Record<SettingsTab, string> = {
  general: 'general.runtime',
  appearance: 'appearance.theme',
  productivity: 'productivity.automation',
  engine: 'engine',
  data: 'data.history',
  developer: 'developer.mode',
  tools: 'tools',
  logs: 'developer.logs',
};

const findPath = (nodes: NavNode[], id: string, trail: NavNode[] = []): NavNode[] => {
  for (const node of nodes) {
    const next = [...trail, node];
    if (node.id === id) return next;
    if (node.children) {
      const found = findPath(node.children, id, next);
      if (found.length) return found;
    }
  }
  return [];
};

const flattenAll = (nodes: NavNode[]): NavNode[] =>
  nodes.flatMap((node) => [node, ...(node.children ? flattenAll(node.children) : [])]);

const ALL_NODES = flattenAll(NAV);

const leavesOf = (node: NavNode): NavNode[] =>
  node.children ? node.children.flatMap(leavesOf) : [node];

interface SearchEntry {
  node: NavNode;
  path: NavNode[];
}

const searchEntries = (nodes: NavNode[], query: string, trail: NavNode[] = []): SearchEntry[] =>
  nodes.flatMap((node) => {
    const path = [...trail, node];
    const self = `${node.label} ${node.keywords ?? ''}`.toLowerCase().includes(query)
      ? [{ node, path }]
      : [];
    const below = node.children ? searchEntries(node.children, query, path) : [];
    return [...self, ...below];
  });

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
  onOpenMonitoring,
  openTab,
}) => {
  const [activeNode, setActiveNode] = useState<string>(LEGACY_LEAF[openTab ?? 'general']);
  const [query, setQuery] = useState('');
  type TransitionDirection = 'forward' | 'back' | 'up' | 'down';
  const [direction, setDirection] = useState<TransitionDirection>('forward');
  // Remembers which deep link was last honoured so reopening from the same entry
  // keeps the page you were on instead of snapping back to the category root.
  const appliedTabRef = useRef<SettingsTab | null>(openTab ?? null);

  const goToNode = (id: string, isSidebar = false) => {
    if (id === activeNode) return;
    if (isSidebar) {
      const fromCategory = findPath(NAV, activeNode)[0];
      const toCategory = findPath(NAV, id)[0];
      const fromCatIdx = NAV.findIndex((n) => n.id === fromCategory?.id);
      const toCatIdx = NAV.findIndex((n) => n.id === toCategory?.id);
      setDirection(toCatIdx >= fromCatIdx ? 'up' : 'down');
    } else {
      const from = ALL_NODES.findIndex((node) => node.id === activeNode);
      const to = ALL_NODES.findIndex((node) => node.id === id);
      setDirection(to >= from ? 'forward' : 'back');
    }
    setActiveNode(id);
  };

  const [localConfig, setLocalConfig] = useState<LLMConfig>(config);
  const [isTesting, setIsTesting] = useState(false);
  const [isClearingCache, setIsClearingCache] = useState(false);
  const [clearMessage, setClearMessage] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<{
    status: 'ok' | 'error' | null;
    message: string;
    latency?: number;
    suggest_offline?: boolean;
  }>({ status: null, message: '' });
  const [savedNotice, setSavedNotice] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [media, setMedia] = useState<MediaSettings>({
    frame_sample_count: 30,
  });
  const [mediaNotice, setMediaNotice] = useState<string | null>(null);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatus | null>(null);
  const [engineInfo, setEngineInfo] = useState<{
    active_provider: string;
    has_openai_key: boolean;
    has_anthropic_key: boolean;
  } | null>(null);
  const [statusProbing, setStatusProbing] = useState(false);
  const [appInfo, setAppInfo] = useState<{ version?: string; service?: string } | null>(null);
  const [cloudModels, setCloudModels] = useState<{
    status: 'idle' | 'loading' | 'ok' | 'error';
    provider: 'openai' | 'anthropic' | null;
    models: string[];
    message?: string;
  }>({ status: 'idle', provider: null, models: [] });
  const [toolsData, setToolsData] = useState<SystemToolsTelemetry | null>(null);
  const [toolsLoading, setToolsLoading] = useState(false);
  const [ffmpegInput, setFfmpegInput] = useState('');
  const [ffmpegSaving, setFfmpegSaving] = useState(false);
  const [ffmpegInstalling, setFfmpegInstalling] = useState(false);
  const [ffmpegFeedback, setFfmpegFeedback] = useState<{ ok: boolean; text: string } | null>(null);
  const [transcription, setTranscription] = useState<TranscriptionConfig>({
    enabled: true,
    provider: 'faster-whisper',
    model: 'turbo',
    language: 'auto',
    task: 'transcribe',
    auto_fallback: true,
    fallback_provider: 'subtitles',
    duration_mode: 'capped',
    max_duration_seconds: 120,
    available_models: ['turbo', 'small', 'base', 'medium', 'tiny'],
    available_providers: ['faster-whisper', 'openai', 'subtitles'],
    available_tasks: ['transcribe', 'translate'],
    supported_languages: [
      { code: 'auto', name: 'Auto-Detect (Multilingual)' },
      { code: 'hi', name: 'Hindi (हिन्दी)' },
      { code: 'en', name: 'English' },
      { code: 'bn', name: 'Bengali (বাংলা)' },
      { code: 'ta', name: 'Tamil (தமிழ்)' },
      { code: 'te', name: 'Telugu (తెలుగు)' },
      { code: 'mr', name: 'Marathi (मराठी)' },
      { code: 'gu', name: 'Gujarati (ગુજરાતી)' },
      { code: 'ur', name: 'Urdu (اردو)' },
      { code: 'pa', name: 'Punjabi (ਪੰਜਾਬੀ)' },
      { code: 'es', name: 'Spanish (Español)' },
      { code: 'fr', name: 'French (Français)' },
      { code: 'de', name: 'German (Deutsch)' },
      { code: 'ar', name: 'Arabic (العربية)' },
      { code: 'zh', name: 'Chinese (中文)' },
      { code: 'ja', name: 'Japanese (日本語)' },
    ],
  });
  const [transcriptionNotice, setTranscriptionNotice] = useState<string | null>(null);
  const [transcriptionLoading, setTranscriptionLoading] = useState(false);

  const loadTools = useCallback(async () => {
    setToolsLoading(true);
    try {
      const data = await fetchToolsTelemetry();
      setToolsData(data);
      if (data.ffmpeg.configured_path) {
        setFfmpegInput(data.ffmpeg.configured_path);
      } else if (data.ffmpeg.path && !ffmpegInput) {
        setFfmpegInput(data.ffmpeg.path);
      }
    } catch {
    } finally {
      setToolsLoading(false);
    }
  }, [ffmpegInput]);

  const loadTranscription = useCallback(async () => {
    setTranscriptionLoading(true);
    try {
      const data = await fetchTranscriptionSettings();
      setTranscription((prev) => ({ ...prev, ...data }));
    } catch {
    } finally {
      setTranscriptionLoading(false);
    }
  }, []);

  const saveTranscription = useCallback(async (newConfig: TranscriptionConfig) => {
    setTranscription(newConfig);
    try {
      const saved = await saveTranscriptionSettings(newConfig);
      setTranscription((prev) => ({ ...prev, ...saved }));
      setTranscriptionNotice('Saved.');
      setTimeout(() => setTranscriptionNotice(null), 2500);
      void loadTools();
    } catch (e: any) {
      setTranscriptionNotice(e?.message || 'Failed to save transcription settings.');
    }
  }, [loadTools]);

  useEffect(() => {
    if (!isOpen) return;
    void loadTools();
    void loadTranscription();
  }, [isOpen, loadTools, loadTranscription]);

  const handleSaveFFmpeg = async () => {
    if (!ffmpegInput.trim()) {
      setFfmpegFeedback({ ok: false, text: 'Please enter a path to ffmpeg executable or folder.' });
      return;
    }
    setFfmpegSaving(true);
    setFfmpegFeedback(null);
    try {
      const res = await saveFFmpegConfig(ffmpegInput);
      setFfmpegFeedback({ ok: res.ok, text: res.message });
      if (res.ok) {
        await loadTools();
      }
    } finally {
      setFfmpegSaving(false);
    }
  };

  const handleResetFFmpeg = async () => {
    setFfmpegSaving(true);
    setFfmpegFeedback(null);
    try {
      const res = await resetFFmpegConfig();
      setFfmpegFeedback({ ok: res.ok, text: res.message });
      setFfmpegInput('');
      await loadTools();
    } finally {
      setFfmpegSaving(false);
    }
  };

  const handleInstallFFmpeg = async () => {
    setFfmpegInstalling(true);
    setFfmpegFeedback(null);
    try {
      const res = await installFFmpeg();
      setFfmpegFeedback({ ok: res.ok, text: res.message });
      await loadTools();
    } finally {
      setFfmpegInstalling(false);
    }
  };

  const [jobs, setJobs] = useState<VerificationJob[]>([]);
  const [jobsLoading, setJobsLoading] = useState(false);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [cancellingJob, setCancellingJob] = useState<string | null>(null);

  const fetchJobs = async () => {
    setJobsLoading(true);
    try {
      const resp = await fetch('/api/v1/jobs', { cache: 'no-store' });
      if (!resp.ok) throw new Error('The engine did not return its job list.');
      const data: { jobs?: VerificationJob[] } = await resp.json();
      setJobs(data.jobs ?? []);
      setJobsError(null);
    } catch (e) {
      setJobsError(e instanceof Error ? e.message : 'Could not reach the engine.');
    } finally {
      setJobsLoading(false);
    }
  };

  const cancelJob = async (jobId: string) => {
    setCancellingJob(jobId);
    try {
      await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
      await fetchJobs();
    } catch {
      setJobsError('Could not cancel that job.');
    } finally {
      setCancellingJob(null);
    }
  };

  useEffect(() => {
    setLocalConfig(config);
    setTestResult({ status: null, message: '' });
  }, [config, isOpen]);

  useEffect(() => {
    if (!isOpen || !openTab) return;
    if (appliedTabRef.current === openTab) return;
    appliedTabRef.current = openTab;
    setActiveNode(LEGACY_LEAF[openTab]);
    setQuery('');
  }, [isOpen, openTab]);

  useEffect(() => {
    if (!isOpen || activeNode !== 'general.runtime') return;
    void fetchJobs();
    const timer = window.setInterval(fetchJobs, 4000);
    return () => window.clearInterval(timer);
  }, [isOpen, activeNode]);

  useEffect(() => {
    if (!isOpen) return;
    fetch('/api/v1/settings/media')
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (data) setMedia(data);
      })
      .catch(() => {})
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    fetch('/health', { cache: 'no-store' })
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (data) setAppInfo(data);
      })
      .catch(() => {});
  }, [isOpen]);

  const probeEngine = async (baseUrl = localConfig.base_url || 'http://localhost:11434') => {
    setStatusProbing(true);
    try {
      const [llmResp, ollamaResp] = await Promise.all([
        fetch('/api/v1/settings/llm').then((resp) => (resp.ok ? resp.json() : null)),
        fetch(
          `/api/v1/settings/ollama/status?base_url=${encodeURIComponent(baseUrl)}`
        ).then((resp) => (resp.ok ? resp.json() : null)),
      ]);
      if (llmResp) setEngineInfo(llmResp);
      setOllamaStatus(ollamaResp);
    } catch {
      setOllamaStatus(null);
    } finally {
      setStatusProbing(false);
    }
  };

  useEffect(() => {
    if (!isOpen) return;
    void probeEngine();
  }, [isOpen]);

  const cloudModel = (provider: 'openai' | 'anthropic'): string =>
    localConfig.cloud_models?.[provider] ??
    (localConfig.provider === provider ? (localConfig.model ?? '') : '');

  const setCloudModel = (provider: 'openai' | 'anthropic', value: string) => {
    setLocalConfig((prev) => {
      const next: LLMConfig = {
        ...prev,
        cloud_models: { ...(prev.cloud_models ?? {}), [provider]: value },
      };
      if (prev.provider === provider) next.model = value;
      return next;
    });
  };

  const activateProvider = (provider: LLMConfig['provider']) => {
    setLocalConfig((prev) => {
      if (provider !== 'openai' && provider !== 'anthropic') {
        if (provider !== 'ollama') return { ...prev, provider };
        const installed = ollamaStatus?.models ?? [];
        const keepModel =
          isAutoModel(prev.model) || isModelInstalled(prev.model || '', installed);
        return { ...prev, provider, model: keepModel ? prev.model : AUTO_OLLAMA_MODEL };
      }
      return {
        ...prev,
        provider,
        model: cloudModel(provider),
      };
    });
    setTestResult({ status: null, message: '' });
  };

  const loadCloudModels = async (provider: 'openai' | 'anthropic') => {
    setCloudModels({ status: 'loading', provider, models: [] });
    try {
      const resp = await fetch('/api/v1/settings/provider/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider }),
      });
      const data = await resp.json();
      if (data.status === 'ok') {
        setCloudModels({
          status: 'ok',
          provider,
          models: data.models ?? [],
          message: data.message,
        });
      } else {
        setCloudModels({
          status: 'error',
          provider,
          models: [],
          message: data.message,
        });
      }
    } catch {
      setCloudModels({
        status: 'error',
        provider,
        models: [],
        message: 'Backend offline — could not list models.',
      });
    }
  };

  useEffect(() => {
    if (!isOpen) return;
    if (activeNode === 'engine.cloud.openai') void loadCloudModels('openai');
    if (activeNode === 'engine.cloud.anthropic') void loadCloudModels('anthropic');
  }, [isOpen, activeNode]);

  const saveMedia = async (next: MediaSettings) => {
    setMedia(next);
    try {
      const resp = await fetch('/api/v1/settings/media', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame_sample_count: next.frame_sample_count }),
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

  const handleSaveIngestion = async (maxDurationSeconds: number, maxDownloadSizeMb: number) => {
    try {
      await saveIngestionSettings({
        max_video_duration_seconds: maxDurationSeconds,
        max_download_size_mb: maxDownloadSizeMb,
      });
      if (toolsData?.ytdlp) {
        setToolsData({
          ...toolsData,
          ytdlp: {
            ...toolsData.ytdlp,
            max_duration_seconds: maxDurationSeconds,
            max_download_size_mb: maxDownloadSizeMb,
          },
        });
      }
    } catch (e) {
      console.error('Failed to save ingestion settings', e);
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
  const breadcrumb = findPath(NAV, activeNode);
  const category = breadcrumb[0];
  const currentNode = breadcrumb[breadcrumb.length - 1] ?? NAV[0];
  const trimmedQuery = query.trim().toLowerCase();
  const results = trimmedQuery ? searchEntries(NAV, trimmedQuery) : [];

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

  const handleSaveEngine = async () => {
    onSaveConfig(localConfig);
    setSaveError(null);
    try {
      const resp = await fetch('/api/v1/settings/llm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: localConfig.provider,
          model: localConfig.model,
          base_url: localConfig.base_url,
        }),
      });
      if (!resp.ok) {
        const detail = await resp.json().catch(() => null);
        throw new Error(detail?.detail || 'The engine rejected these defaults.');
      }
      setSavedNotice(true);
      window.setTimeout(() => setSavedNotice(false), 2400);
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : 'Could not save engine defaults.');
    }
  };

  const copyValue = async (key: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      setCopiedKey(null);
    }
  };

  const activeEngineSummary =
    config.provider === 'offline'
      ? 'Offline heuristics'
      : config.provider === 'ollama'
        ? `Ollama · ${isAutoModel(config.model) ? 'Auto (installed models)' : config.model}`
        : `${config.provider} · ${config.model || 'default'}`;

  const origin = typeof window === 'undefined' ? '' : window.location.origin;
  const addresses = [
    { key: 'app', label: 'Web app', value: origin, href: origin },
    { key: 'api', label: 'API base', value: `${origin}/api/v1`, href: `${origin}/docs` },
    { key: 'health', label: 'Health probe', value: `${origin}/health`, href: `${origin}/health` },
    {
      key: 'ollama',
      label: 'Ollama daemon',
      value: localConfig.base_url || 'http://localhost:11434',
    },
  ];

  const renderPane = () => {
    if (trimmedQuery) {
      if (!results.length) {
        return (
          <div className="h-full flex flex-col items-center justify-center text-center px-6 gap-2.5 py-16">
            <Search className="w-6 h-6 text-[var(--text-muted)] stroke-[1.8]" />
            <p className="text-xs font-semibold text-[var(--text-primary)]">
              No settings match “{query.trim()}”
            </p>
            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              Try a different word, like “ollama”, “theme” or “cache”.
            </p>
          </div>
        );
      }

      return (
        <div className="space-y-2">
          <p className="text-[10px] uppercase tracking-wider font-mono text-[var(--text-muted)] pb-1">
            {results.length} result{results.length === 1 ? '' : 's'}
          </p>
          {results.map(({ node, path }) => (
            <button
              key={path.map((crumb) => crumb.id).join('/')}
              onClick={() => {
                goToNode(node.id);
                setQuery('');
              }}
              className="w-full p-3.5 rounded-2xl bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] text-left transition-colors cursor-pointer flex items-center gap-3"
            >
              <div className="min-w-0 flex-1">
                <span className="text-xs font-semibold text-[var(--text-primary)] block truncate">
                  {node.label}
                </span>
                <span className="text-[10px] font-mono text-[var(--text-muted)] truncate block">
                  {path
                    .slice(0, -1)
                    .map((crumb) => crumb.label)
                    .join(' › ') || 'Settings'}
                </span>
              </div>
              <ChevronRight className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
            </button>
          ))}
        </div>
      );
    }

    if (currentNode.children?.length) {
      if (currentNode.nested) {
        const isEngineRoot = currentNode.id === 'engine';
        const isToolsRoot = currentNode.id === 'tools';
        const modelChildren = currentNode.children;

        const navRow = (child: NavNode) => (
          <button
            key={child.id}
            onClick={() => goToNode(child.id)}
            className="w-full p-4 rounded-2xl bg-[var(--bg-app)] hover:bg-[var(--bg-pill)] text-left transition-colors cursor-pointer flex items-center gap-3"
          >
            <div className="min-w-0 flex-1">
              <span className="text-xs font-bold text-[var(--text-primary)] block">
                {child.label}
              </span>
              {child.description && (
                <span className="text-[11px] text-[var(--text-muted)] block mt-0.5">
                  {child.description}
                </span>
              )}
            </div>
            <ChevronRight className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
          </button>
        );

        if (isToolsRoot) {
          return (
            <div className="space-y-6">
              {renderLeaf('tools.root')}
              <section className="space-y-2">{modelChildren.map(navRow)}</section>
            </div>
          );
        }

        return (
          <div className="space-y-6">
            {isEngineRoot && renderLeaf('engine.provider')}

            <section className="space-y-2">
              {isEngineRoot && (
                <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono pb-1">
                  AI models
                </h4>
              )}
              {modelChildren.map(navRow)}
            </section>

          </div>
        );
      }

      return (
        <div className="space-y-7">
          {leavesOf(currentNode).map((leaf) => (
            <section key={leaf.id} className="space-y-3">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                {leaf.label}
              </h4>
              <div key={leaf.id} className={direction === 'forward' ? 'animate-settings-forward' : 'animate-settings-back'}>
                {renderLeaf(leaf.id)}
              </div>
            </section>
          ))}
        </div>
      );
    }

    return renderLeaf(activeNode);
  };

  const engineActions = (
    <div className="flex flex-wrap items-center gap-3 pt-1">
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

      {saveError && (
        <span className="w-full text-[11px] text-[var(--accent-danger)]">{saveError}</span>
      )}
    </div>
  );

  const testPanel = testResult.status ? (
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
        {testResult.latency && <span className="font-mono text-[10px]">{testResult.latency}ms</span>}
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
  ) : null;

  const renderLeaf = (id: string) => {
    switch (id) {
      case 'general.setup':
        return (
          <SettingCard
            icon={<Settings className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
            title="Guided setup"
            description="Walk through first-run configuration again: check the engine, choose an AI provider, and download a model."
            right={
              onRunOnboarding ? (
                <button
                  onClick={onRunOnboarding}
                  className="px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer"
                >
                  Run Setup Wizard
                </button>
              ) : undefined
            }
          />
        );

      case 'general.runtime':
        return (
          <div className="space-y-3">
            <EngineRecoveryPanel ollamaBaseUrl={localConfig.base_url} />

            <SettingCard
              icon={<Activity className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="Job queue"
              description="Scans the engine has queued or is running. Cancel one to stop its workers."
              right={
                <button
                  onClick={() => void fetchJobs()}
                  aria-label="Refresh job queue"
                  className="w-7 h-7 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)] transition-colors cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${jobsLoading ? 'animate-spin' : ''}`} />
                </button>
              }
            >
              {jobsError ? (
                <p className="text-[11px] text-[var(--accent-danger)]">{jobsError}</p>
              ) : jobs.length === 0 ? (
                <p className="text-[11px] text-[var(--text-muted)]">
                  {jobsLoading ? 'Reading the queue…' : 'No scans queued or running.'}
                </p>
              ) : (
                <div className="space-y-1.5">
                  {jobs.slice(0, 8).map((job) => {
                    const isActive = job.status === 'queued' || job.status === 'running';
                    return (
                      <div
                        key={job.job_id}
                        className="flex items-center gap-2.5 py-2 border-b border-[var(--border-subtle)] last:border-b-0"
                      >
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold shrink-0 ${
                            job.status === 'failed'
                              ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
                              : job.status === 'completed'
                                ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                                : 'bg-[var(--bg-pill)] text-[var(--text-secondary)]'
                          }`}
                        >
                          {job.status}
                        </span>
                        <div className="min-w-0 flex-1">
                          <span className="block text-xs text-[var(--text-primary)] truncate">
                            {job.source_url}
                          </span>
                          <span className="block text-[10px] font-mono text-[var(--text-muted)] truncate">
                            {job.progress?.message || job.progress?.stage || 'waiting'} ·{' '}
                            {Math.round(job.progress?.percent ?? 0)}%
                          </span>
                        </div>
                        {isActive && (
                          <button
                            onClick={() => void cancelJob(job.job_id)}
                            disabled={cancellingJob === job.job_id}
                            className="px-2.5 py-1 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--accent-danger)] transition-colors disabled:opacity-60 cursor-pointer shrink-0"
                          >
                            {cancellingJob === job.job_id ? 'Cancelling…' : 'Cancel'}
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </SettingCard>
          </div>
        );

      case 'about':
        return (
          <div className="space-y-3">
            <div className="flex flex-col items-center justify-center text-center gap-3 py-8">
              <CredoLogo size="xl" />
              <span className="px-2.5 py-1 rounded-full bg-[var(--bg-pill)] text-[11px] font-mono font-semibold text-[var(--text-secondary)]">
                v{appInfo?.version ? appInfo.version.replace(/^v/i, '') : '0.2.6 Alpha'}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              <SettingCard
                icon={<Code2 className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
                title="API docs"
                right={
                  <a
                    href="/docs"
                    target="_blank"
                    rel="noreferrer"
                    className="text-[11px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
                  >
                    Open
                  </a>
                }
              />
              <SettingCard
                icon={<Users className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
                title="Team"
              />
              <SettingCard
                icon={<KeyRound className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
                title="License"
              />
            </div>
          </div>
        );

      case 'appearance.theme':
        return (
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2.5">
              {[
                { id: 'system' as ThemeMode, label: 'System Default', icon: Laptop },
                { id: 'dark' as ThemeMode, label: 'Obsidian Dark', icon: Moon },
                { id: 'light' as ThemeMode, label: 'Crisp Light', icon: Sun },
              ].map((m) => (
                <ChoiceCard
                  key={m.id}
                  icon={<m.icon className="w-5 h-5 stroke-[2]" />}
                  title={m.label}
                  selected={theme === m.id}
                  onClick={() => onSelectTheme(m.id)}
                />
              ))}
            </div>

            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
              {ACCENTS.map((option) => (
                <ChoiceCard
                  key={option.id}
                  icon={<span className={`swatch-${option.id} w-5 h-5 rounded-full block`} />}
                  title={option.label}
                  selected={accent === option.id}
                  onClick={() => onSelectAccent(option.id)}
                />
              ))}
            </div>
          </div>
        );

      case 'appearance.density':
        return (
          <div className="grid grid-cols-2 gap-2.5">
            {[
              {
                id: 'comfortable' as const,
                label: 'Comfortable',
                desc: 'Generous padding',
                icon: LayoutGrid,
              },
              {
                id: 'compact' as const,
                label: 'Compact',
                desc: 'Denser data displays',
                icon: LayoutList,
              },
            ].map((d) => (
              <ChoiceCard
                key={d.id}
                icon={<d.icon className="w-5 h-5 stroke-[2]" />}
                title={d.label}
                hint={d.desc}
                selected={preferences.density === d.id}
                onClick={() => onUpdatePreference('density', d.id)}
              />
            ))}
          </div>
        );

      case 'engine.provider': {
        const cloudProvider: LLMConfig['provider'] =
          localConfig.provider === 'anthropic' ? 'anthropic' : 'openai';
        const cloudReady =
          Boolean(engineInfo?.has_openai_key) || Boolean(engineInfo?.has_anthropic_key);

        const providers: Array<{
          key: 'offline' | 'local' | 'cloud';
          label: string;
          icon: IconType;
          provider: LLMConfig['provider'];
          ready: boolean;
          detail: string;
        }> = [
          {
            key: 'offline',
            label: 'Offline Heuristics',
            icon: ShieldCheck,
            provider: 'offline',
            ready: true,
            detail: 'Always available',
          },
          {
            key: 'local',
            label: 'Local LLMs',
            icon: HardDrive,
            provider: 'ollama',
            ready: Boolean(ollamaStatus?.running),
            detail: ollamaStatus?.running
              ? `Running · ${ollamaStatus.models?.[0] ?? 'no models'}`
              : ollamaStatus
                ? 'Daemon stopped'
                : 'Status unknown',
          },
          {
            key: 'cloud',
            label: 'Cloud LLMs',
            icon: Cloud,
            provider: cloudProvider,
            ready: cloudReady,
            detail: cloudReady ? 'API key configured' : 'API key missing',
          },
        ];

        return (
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                Provider & testing
              </h4>
              <button
                onClick={() => void probeEngine()}
                disabled={statusProbing}
                aria-label="Refresh provider status"
                className="flex items-center gap-1.5 text-[10px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
              >
                <RefreshCw className={`w-3 h-3 ${statusProbing ? 'animate-spin' : ''}`} />
                Refresh
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {providers.map((prov) => {
                const Icon = prov.icon;
                const isSelected =
                  prov.key === 'cloud'
                    ? localConfig.provider === 'openai' || localConfig.provider === 'anthropic'
                    : localConfig.provider === prov.provider;
                return (
                  <ChoiceCard
                    key={prov.key}
                    icon={<Icon className="w-5 h-5 stroke-[2]" />}
                    title={prov.label}
                    status={prov.detail}
                    tone={prov.ready ? 'ok' : 'warn'}
                    selected={isSelected}
                    onClick={() => activateProvider(prov.provider)}
                  />
                );
              })}
            </div>
            {testPanel}
            {engineActions}
          </div>
        );
      }

      case 'engine.keys':
        return <ApiKeysPanel />;

      case 'engine.llm.ollama':
        return (
          <div className="space-y-3">
            <SettingCard
              icon={<HardDrive className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="Ollama"
              description={
                ollamaStatus?.running
                  ? `Version ${ollamaStatus.version ?? 'unknown'} · ${ollamaStatus.models?.length ?? 0} model(s) installed`
                  : (ollamaStatus?.message ?? 'Checking the local daemon...')
              }
              right={
                <div className="flex items-center gap-2">
                  <button
                    onClick={async () => {
                      setStatusProbing(true);
                      await restartOllama(localConfig.base_url || 'http://localhost:11434');
                      await probeEngine();
                    }}
                    disabled={statusProbing}
                    aria-label="Restart Ollama daemon"
                    title="Restart Ollama daemon"
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
                  >
                    <RotateCw className={`w-3 h-3 ${statusProbing ? 'animate-spin' : ''}`} />
                    <span>Restart</span>
                  </button>
                  <button
                    onClick={() => void probeEngine()}
                    disabled={statusProbing}
                    aria-label="Refresh Ollama status"
                    title="Refresh Ollama status"
                    className="w-7 h-7 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${statusProbing ? 'animate-spin' : ''}`} />
                  </button>
                </div>
              }
            >
              <div className="space-y-2">
                <CardPill
                  text={ollamaStatus?.running ? 'Daemon running' : 'Daemon not reachable'}
                  tone={ollamaStatus?.running ? 'ok' : 'warn'}
                />
                {!ollamaStatus?.running && (
                  <p className="text-[11px] text-[var(--text-muted)] leading-snug">
                    Start it from General → Processes, or run “ollama serve”.
                  </p>
                )}
              </div>
            </SettingCard>

            <SettingCard
              icon={<Server className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
              title="Base URL"
              description="Where the daemon listens. Model listing, pulls and audits all use this address."
            >
              <input
                type="text"
                value={localConfig.base_url || 'http://localhost:11434'}
                onChange={(e) => setLocalConfig({ ...localConfig, base_url: e.target.value })}
                className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
              />
            </SettingCard>

            <OllamaModelManager
              baseUrl={localConfig.base_url || 'http://localhost:11434'}
              selectedModel={localConfig.model || AUTO_OLLAMA_MODEL}
              onSelectModel={(model) => setLocalConfig({ ...localConfig, model })}
            />

            {testPanel}
            {engineActions}
          </div>
        );

      case 'engine.cloud.openai':
      case 'engine.cloud.anthropic': {
        const isAnthropic = id === 'engine.cloud.anthropic';
        const provider = isAnthropic ? 'anthropic' : 'openai';
        const backendHasKey = isAnthropic
          ? engineInfo?.has_anthropic_key
          : engineInfo?.has_openai_key;
        const defaultModel = isAnthropic ? 'claude-3-5-sonnet-20241022' : 'gpt-4o-mini';

        return (
          <div className="space-y-3">
            <SettingCard
              icon={<Cloud className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title={isAnthropic ? 'Anthropic account' : 'OpenAI account'}
              description={
                backendHasKey
                  ? 'A server-side key is configured. Manage it under AI Engine → API Keys.'
                  : 'No server-side key yet. Add one under AI Engine → API Keys, or keep using Offline Heuristics.'
              }
              right={
                <button
                  onClick={() => activateProvider(provider)}
                  className="px-3 py-1.5 rounded-full text-[10px] font-bold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer"
                >
                  Use {isAnthropic ? 'Anthropic' : 'OpenAI'}
                </button>
              }
            />

            <SettingCard
              icon={<KeyRound className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
              title="Credentials"
            >
              <div className="space-y-3">
              <div>
                <label className="text-[11px] font-semibold text-[var(--text-secondary)] block mb-2">
                  Model
                </label>
                <input
                  type="text"
                  value={cloudModel(provider)}
                  onChange={(e) => setCloudModel(provider, e.target.value)}
                  placeholder={defaultModel}
                  className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
                />
                <div className="mt-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] uppercase tracking-wider font-mono text-[var(--text-muted)]">
                      {isAnthropic ? 'From Anthropic' : 'From OpenAI'}
                    </span>
                    <button
                      onClick={() => void loadCloudModels(provider)}
                      disabled={cloudModels.status === 'loading'}
                      className="flex items-center gap-1.5 text-[10px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
                    >
                      <RefreshCw
                        className={`w-3 h-3 ${cloudModels.status === 'loading' ? 'animate-spin' : ''}`}
                      />
                      Refresh
                    </button>
                  </div>

                  {cloudModels.status === 'loading' ? (
                    <span className="flex items-center gap-1.5 text-[10px] font-mono text-[var(--text-muted)] mt-2">
                      <Loader2 className="w-3 h-3 animate-spin" />
                      Loading models...
                    </span>
                  ) : cloudModels.provider === provider && cloudModels.models.length ? (
                    <div className="flex flex-wrap gap-1.5 mt-2 max-h-24 overflow-y-auto">
                      {cloudModels.models.map((model) => (
                        <button
                          key={model}
                          onClick={() => setCloudModel(provider, model)}
                          className={`px-2.5 py-1 rounded-full text-[10px] font-mono transition-colors cursor-pointer ${
                            cloudModel(provider) === model
                              ? 'bg-accent-active font-bold'
                              : 'bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                          }`}
                        >
                          {model}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <p className="text-[10px] text-[var(--text-muted)] mt-1 leading-snug">
                      {cloudModels.provider === provider && cloudModels.message
                        ? cloudModels.message
                        : 'Add a key and refresh to list the models this account can use.'}
                    </p>
                  )}
                </div>
              </div>
              </div>
            </SettingCard>

            {testPanel}
            {engineActions}
          </div>
        );
      }

      case 'data.history':
        return (
          <div className="space-y-4">
            <SettingCard
              icon={<Database className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="Local audit repository & content lake"
              description={`${historyCount} reports stored on disk. Purges all reports, spectrograms, and frames.`}
              right={
                onClearHistory ? (
                  <button
                    onClick={handleClear}
                    disabled={isClearingCache}
                    className="px-4 py-2 rounded-full text-xs font-bold bg-rose-500 text-white hover:bg-rose-600 transition-all cursor-pointer disabled:opacity-60"
                  >
                    {isClearingCache ? 'Clearing Cache...' : 'Purge All History & Cache'}
                  </button>
                ) : undefined
              }
            />

            {clearMessage && (
              <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-semibold text-center animate-fade-in">
                {clearMessage}
              </div>
            )}
          </div>
        );

      case 'data.addresses':
        return (
          <div className="space-y-2.5">
            {addresses.map((row) => (
              <SettingCard
                key={row.key}
                icon={<Server className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
                title={row.label}
                right={
                  <div className="flex items-center gap-1.5">
                    {row.href && (
                      <a
                        href={row.href}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[11px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
                      >
                        Open
                      </a>
                    )}
                    <button
                      onClick={() => copyValue(row.key, row.value)}
                      aria-label={`Copy ${row.label}`}
                      className="w-7 h-7 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)] transition-colors cursor-pointer"
                    >
                      {copiedKey === row.key ? (
                        <Check className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>
                }
              >
                <span className="text-xs font-mono text-[var(--text-primary)] break-all">
                  {row.value}
                </span>
              </SettingCard>
            ))}
            <SettingCard
              icon={<Activity className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
              title="System diagnostics"
              description="ffmpeg availability, cache size, active jobs and worker pool state."
              right={
                onOpenMonitoring ? (
                  <button
                    onClick={onOpenMonitoring}
                    className="text-[11px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                  >
                    Open
                  </button>
                ) : undefined
              }
            />

            <p className="text-[11px] text-[var(--text-muted)] leading-relaxed pt-1">
              These are resolved from the page you are on, so they stay correct when the dev server
              picks another port.
            </p>
          </div>
        );

      case 'productivity.automation':
        return (
          <div className="space-y-3">
            {[
              {
                key: 'autoAnalyzeOnPaste' as const,
                label: 'Auto-Analyze URL on Paste',
                desc: 'Immediately starts verification pipeline when a valid video URL is pasted.',
              },
              {
                key: 'soundEnabled' as const,
                label: 'Audio Completion Chime',
                desc: 'Plays a notification chime when deep video verification finishes.',
              },
              {
                key: 'autoExportReport' as const,
                label: 'Auto-Export JSON Report',
                desc: 'Automatically saves a local JSON copy upon audit completion.',
              },
            ].map((row) => (
              <SettingCard
                key={row.key}
                icon={<Zap className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
                title={row.label}
                description={row.desc}
                right={
                  <ToggleSwitch
                    checked={preferences[row.key]}
                    onChange={(value) => onUpdatePreference(row.key, value)}
                  />
                }
              />
            ))}
          </div>
        );

      case 'productivity.shortcuts':
        return (
          <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
            {[
              { label: 'Search / Input', keys: 'Ctrl + K', tone: 'text-[var(--accent-lime)]' },
              { label: 'Toggle Dev Mode', keys: 'D', tone: 'text-[var(--accent-orange)]' },
              { label: 'Audit History', keys: 'H', tone: 'text-[var(--text-primary)]' },
              { label: 'Reset / New Scan', keys: 'R', tone: 'text-[var(--text-primary)]' },
            ].map((row) => (
              <div
                key={row.label}
                className="p-3.5 rounded-2xl bg-[var(--bg-app)] flex items-center justify-between"
              >
                <span className="text-[var(--text-secondary)]">{row.label}</span>
                <kbd className={`px-2 py-0.5 rounded bg-[var(--bg-pill)] font-bold ${row.tone}`}>
                  {row.keys}
                </kbd>
              </div>
            ))}
          </div>
        );

      case 'developer.logs':
        return <RuntimeLogsPanel />;

      case 'developer.mode':
        return (
          <SettingCard
            icon={<Code2 className="w-4 h-4 text-[var(--accent-orange)] stroke-[2.2]" />}
            title="Developer mode"
            description="Switches interface terms from plain language to deep signal forensics (SSIM cut detection, STFT vocoder spectra, FFT radial power, SHAP waterfall)."
            right={
              <ToggleSwitch
                checked={preferences.developerMode}
                onChange={(value) => onUpdatePreference('developerMode', value)}
              />
            }
          />
        );

      case 'tools.ffmpeg': {
        const ff = toolsData?.ffmpeg;
        const isReady = ff?.available ?? false;
        const isCustom = ff?.is_custom ?? false;
        const sourceLabel =
          ff?.source === 'portable_local'
            ? 'Portable (.tools/ffmpeg)'
            : ff?.source === 'custom_path'
              ? 'Custom configuration'
              : ff?.source === 'system_path'
                ? 'System PATH'
                : ff?.source === 'auto_discovered'
                  ? 'Discovered on system'
                  : 'Not found';

        return (
          <div className="space-y-3">
            <SettingCard
              icon={<Film className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="FFmpeg & FFprobe"
              description={
                isReady
                  ? `Version ${ff?.version || 'detected'} · ${sourceLabel}`
                  : ff?.message ||
                    'Not detected on system. Video frame extraction and audio resampling require FFmpeg.'
              }
              right={
                <button
                  onClick={() => void loadTools()}
                  disabled={toolsLoading}
                  aria-label="Refresh FFmpeg status"
                  className="w-7 h-7 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${toolsLoading ? 'animate-spin' : ''}`} />
                </button>
              }
            >
              <div className="space-y-2">
                <CardPill
                  text={
                    isReady
                      ? `Ready · ${sourceLabel}`
                      : ff?.status === 'misconfigured'
                        ? 'Found but cannot run'
                        : 'Missing on system'
                  }
                  tone={isReady ? 'ok' : 'warn'}
                />
                {ff?.path && (
                  <p className="text-[11px] font-mono text-[var(--text-muted)] truncate">
                    {ff.path}
                  </p>
                )}
              </div>
            </SettingCard>

            <SettingCard
              icon={<FolderOpen className="w-4 h-4 text-[var(--text-muted)] stroke-[2]" />}
              title="Executable path"
              description="Custom path to ffmpeg binary or containing folder. Leave blank for auto-detection."
            >
              <div className="space-y-3">
                <input
                  type="text"
                  value={ffmpegInput}
                  onChange={(e) => setFfmpegInput(e.target.value)}
                  placeholder="e.g. C:\ffmpeg\bin\ffmpeg.exe or /usr/local/bin/ffmpeg"
                  className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-surface)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
                />
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    onClick={handleSaveFFmpeg}
                    disabled={ffmpegSaving}
                    className="px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-60"
                  >
                    {ffmpegSaving ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                    )}
                    <span>Test & Save</span>
                  </button>
                  {isCustom && (
                    <button
                      onClick={handleResetFFmpeg}
                      disabled={ffmpegSaving}
                      className="px-4 py-2.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
                    >
                      Reset to Auto-detect
                    </button>
                  )}
                </div>
                {ffmpegFeedback && (
                  <span
                    className={`text-[11px] font-mono block ${
                      ffmpegFeedback.ok ? 'text-[var(--accent-lime)]' : 'text-[var(--accent-danger)]'
                    }`}
                  >
                    {ffmpegFeedback.text}
                  </span>
                )}
              </div>
            </SettingCard>

            <SettingCard
              icon={<Download className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="Portable installation"
              description="Downloads and unpacks a self-contained release into .tools/ffmpeg/bin with no administrator privileges required."
              right={
                <button
                  onClick={handleInstallFFmpeg}
                  disabled={ffmpegInstalling}
                  className="px-4 py-2 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all flex items-center gap-1.5 cursor-pointer disabled:opacity-60"
                >
                  {ffmpegInstalling ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>Installing…</span>
                    </>
                  ) : (
                    <>
                      <Download className="w-3.5 h-3.5" />
                      <span>{isReady ? 'Reinstall' : 'Install FFmpeg'}</span>
                    </>
                  )}
                </button>
              }
            />
          </div>
        );
      }

      case 'tools.root': {
        const ff = toolsData?.ffmpeg;
        const yt = toolsData?.ytdlp;
        const wh = toolsData?.whisper;
        const cv = toolsData?.cv_forensics;
        const isRefreshing = toolsLoading || transcriptionLoading;

        const toolTypesList: Array<{
          id: string;
          name: string;
          icon: IconType;
          status: string;
          tone: 'ok' | 'warn' | 'neutral';
          onClick: () => void;
        }> = [
          {
            id: 'transcription',
            name: 'Transcription',
            icon: Activity,
            status: toolStatus(wh).label,
            tone: toolStatus(wh).tone,
            onClick: () => goToNode('tools.transcription'),
          },
          {
            id: 'ffmpeg',
            name: 'Media Demuxing',
            icon: Film,
            status: toolStatus(ff).label,
            tone: toolStatus(ff).tone,
            onClick: () => goToNode('tools.ffmpeg'),
          },
          {
            id: 'ingestion',
            name: 'Stream Ingestion',
            icon: Cloud,
            status: toolStatus(yt).label,
            tone: toolStatus(yt).tone,
            onClick: () => goToNode('tools.ingestion'),
          },
          {
            id: 'vision',
            name: 'Visual Forensics',
            icon: Eye,
            status: toolStatus(cv).label,
            tone: toolStatus(cv).tone,
            onClick: () => goToNode('tools.vision'),
          },
          {
            id: 'health',
            name: 'Runtime Health',
            icon: ShieldCheck,
            status: 'Live telemetry',
            tone: 'ok',
            onClick: () => goToNode('tools.health'),
          },
          {
            id: 'refresh',
            name: 'Refresh Toolchain',
            icon: RotateCw,
            status: isRefreshing ? 'Probing…' : 'Check now',
            tone: 'ok',
            onClick: () => {
              void loadTools();
              void loadTranscription();
            },
          },
        ];

        return (
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
              {toolTypesList.map((tool) => {
                const Icon = tool.icon;
                const isSpinning = tool.id === 'refresh' && isRefreshing;
                return (
                  <ChoiceCard
                    key={tool.id}
                    icon={<Icon className={`w-5 h-5 stroke-[2] ${isSpinning ? 'animate-spin text-[var(--accent-lime)]' : ''}`} />}
                    title={tool.name}
                    status={tool.status}
                    tone={tool.tone}
                    onClick={tool.onClick}
                  />
                );
              })}
            </div>
          </div>
        );
      }

      case 'tools.transcription':
      case 'analysis.speech': {
        const wh = toolsData?.whisper;
        const hasOpenAI = Boolean(engineInfo?.has_openai_key);

        const providers: Array<{
          id: TranscriptionConfig['provider'];
          label: string;
          icon: IconType;
          detail: string;
          ready: boolean;
        }> = [
          {
            id: 'faster-whisper',
            label: 'Local Faster-Whisper',
            icon: Activity,
            detail: wh?.available ? `Ready (${transcription.model})` : 'Not installed',
            ready: Boolean(wh?.available),
          },
          {
            id: 'openai',
            label: 'Cloud Whisper (OpenAI)',
            icon: Cloud,
            detail: hasOpenAI ? 'API key ready' : 'API key missing',
            ready: hasOpenAI,
          },
          {
            id: 'subtitles',
            label: 'Captions & Subtitles',
            icon: Film,
            detail: 'Embedded VTT',
            ready: true,
          },
        ];

        const modelsList: Array<{ id: string; label: string; hint: string }> = [
          { id: 'turbo', label: 'Turbo (Large-v3-Turbo)', hint: 'Best for Hindi & 99+ languages · Fast' },
          { id: 'small', label: 'Small', hint: 'Fast multilingual' },
          { id: 'base', label: 'Base', hint: 'Lightweight CPU' },
          { id: 'medium', label: 'Medium', hint: 'High accuracy' },
          { id: 'tiny', label: 'Tiny', hint: 'Ultra-fast' },
        ];

        const fallbackEngines: Array<{ id: TranscriptionConfig['fallback_provider']; label: string }> = [
          { id: 'subtitles', label: 'Captions / VTT' },
          { id: 'openai', label: 'Cloud OpenAI Whisper' },
          { id: 'metadata', label: 'Metadata Synthesis' },
          { id: 'none', label: 'Fail Loudly' },
        ];

        return (
          <div className="space-y-4">

            {transcriptionLoading && (
              <div className="flex items-center gap-2 text-[11px] text-[var(--text-muted)] px-1">
                <Loader2 className="w-3 h-3 animate-spin" />
                Loading transcription settings...
              </div>
            )}

            <div className="flex items-center justify-between gap-2 pb-1">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                Transcription Engine
              </h4>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-mono text-[var(--text-muted)]">
                  {transcription.enabled ? 'Enabled' : 'Disabled'}
                </span>
                <ToggleSwitch
                  checked={transcription.enabled}
                  onChange={(val) => void saveTranscription({ ...transcription, enabled: val })}
                />
              </div>
            </div>

            <div className={transcription.enabled ? 'space-y-4' : 'space-y-4 opacity-40 pointer-events-none'}>
              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono mb-2">
                  Primary Engine
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  {providers.map((prov) => {
                    const Icon = prov.icon;
                    return (
                      <ChoiceCard
                        key={prov.id}
                        icon={<Icon className="w-5 h-5 stroke-[2]" />}
                        title={prov.label}
                        status={prov.detail}
                        tone={prov.ready ? 'ok' : 'warn'}
                        selected={transcription.provider === prov.id}
                        onClick={() => void saveTranscription({ ...transcription, provider: prov.id })}
                      />
                    );
                  })}
                </div>
              </div>

              {transcription.provider === 'faster-whisper' && (
                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono mb-2">
                    Model Size
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                    {modelsList.map((m) => (
                      <ChoiceCard
                        key={m.id}
                        icon={<Cpu className="w-5 h-5 stroke-[2]" />}
                        title={m.label}
                        status={m.hint}
                        selected={transcription.model === m.id}
                        onClick={() => void saveTranscription({ ...transcription, model: m.id })}
                      />
                    ))}
                  </div>
                </div>
              )}

              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono mb-2">
                  Coverage & Duration Mode
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  <ChoiceCard
                    icon={<Zap className="w-5 h-5 stroke-[2]" />}
                    title="Fast (Capped)"
                    status={`First ${transcription.max_duration_seconds ?? 120}s`}
                    selected={(transcription.duration_mode ?? 'capped') === 'capped'}
                    onClick={() => void saveTranscription({ ...transcription, duration_mode: 'capped' })}
                  />
                  <ChoiceCard
                    icon={<Activity className="w-5 h-5 stroke-[2]" />}
                    title="Smart Sample"
                    status="Start, Mid & End Windows"
                    selected={transcription.duration_mode === 'smart_sample'}
                    onClick={() => void saveTranscription({ ...transcription, duration_mode: 'smart_sample' })}
                  />
                  <ChoiceCard
                    icon={<Film className="w-5 h-5 stroke-[2]" />}
                    title="Full Video (Unlimited)"
                    status="Transcribe 100% of Audio"
                    selected={transcription.duration_mode === 'full'}
                    onClick={() => void saveTranscription({ ...transcription, duration_mode: 'full' })}
                  />
                </div>
                {(transcription.duration_mode ?? 'capped') === 'capped' && (
                  <div className="flex items-center gap-2 mt-2 px-1">
                    <span className="text-[11px] font-mono text-[var(--text-muted)]">Capped limit:</span>
                    {[60, 120, 180, 300].map((sec) => (
                      <button
                        key={sec}
                        type="button"
                        onClick={() => void saveTranscription({ ...transcription, max_duration_seconds: sec })}
                        className={`px-2 py-0.5 rounded text-[11px] font-mono transition-all ${
                          (transcription.max_duration_seconds ?? 120) === sec
                            ? 'bg-[var(--accent-lime)] text-black font-bold shadow-sm'
                            : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                        }`}
                      >
                        {sec}s
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <DropdownSelect
                  label="Spoken Language"
                  value={transcription.language || 'auto'}
                  options={(transcription.supported_languages ?? []).map((lang) => ({
                    id: lang.code,
                    label: lang.name,
                  }))}
                  onChange={(val) => void saveTranscription({ ...transcription, language: val })}
                />

                <DropdownSelect
                  label="Task Mode"
                  value={transcription.task || 'transcribe'}
                  options={[
                    { id: 'transcribe', label: 'Transcribe in Native Script (हिन्दी / etc.)' },
                    { id: 'translate', label: 'Translate to English' },
                  ]}
                  onChange={(val) => void saveTranscription({ ...transcription, task: val as 'transcribe' | 'translate' })}
                />
              </div>

              <div>
                <div className="flex items-center justify-between pb-1 mb-2">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                    Fallback Chain
                  </h4>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">Auto-fallback:</span>
                    <ToggleSwitch
                      checked={transcription.auto_fallback}
                      onChange={(val) => void saveTranscription({ ...transcription, auto_fallback: val })}
                    />
                  </div>
                </div>

                <div className={transcription.auto_fallback ? 'grid grid-cols-2 sm:grid-cols-4 gap-2.5' : 'grid grid-cols-2 sm:grid-cols-4 gap-2.5 opacity-40 pointer-events-none'}>
                  {fallbackEngines.map((fb) => (
                    <ChoiceCard
                      key={fb.id}
                      icon={<ShieldCheck className="w-5 h-5 stroke-[2]" />}
                      title={fb.label}
                      selected={transcription.fallback_provider === fb.id}
                      onClick={() => void saveTranscription({ ...transcription, fallback_provider: fb.id })}
                    />
                  ))}
                </div>
              </div>
            </div>

            {transcriptionNotice && (
              <span className="text-[11px] font-mono text-[var(--accent-lime)]">{transcriptionNotice}</span>
            )}
          </div>
        );
      }

      case 'tools.ingestion': {
        const yt = toolsData?.ytdlp;
        const currentDuration = yt?.max_duration_seconds ?? 2400;
        const currentSize = yt?.max_download_size_mb ?? 1000;

        const durationOptions = [
          { label: '10 min', seconds: 600 },
          { label: '20 min', seconds: 1200 },
          { label: '40 min (Default)', seconds: 2400 },
          { label: '60 min', seconds: 3600 },
          { label: 'Unlimited', seconds: 0 },
        ];

        const sizeOptions = [
          { label: '250 MB', mb: 250 },
          { label: '500 MB', mb: 500 },
          { label: '1 GB (Default)', mb: 1000 },
          { label: '2 GB', mb: 2000 },
          { label: 'Unlimited', mb: 0 },
        ];

        return (
          <div className="space-y-5">
            <SettingCard
              icon={<Cloud className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
              title="yt-dlp Stream Broker"
              right={
                <span className="text-xs font-mono text-[var(--text-muted)]">
                  {yt?.version ? `v${yt.version}` : 'Not installed'}
                </span>
              }
            >
              <div className="mt-2">
                <CardPill
                  text={yt?.status === 'ready' ? 'Stream broker ready' : 'Stream broker missing or error'}
                  tone={yt?.status === 'ready' ? 'ok' : 'warn'}
                />
              </div>
            </SettingCard>

            <div className="p-4 rounded-2xl bg-[var(--bg-card)] border border-[var(--border-subtle)] space-y-4">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                    Max Video Ingestion Duration
                  </h4>
                  <span className="text-xs font-mono font-bold text-[var(--accent-cyan)]">
                    {currentDuration === 0 ? 'Unlimited (No limit)' : `${Math.round(currentDuration / 60)} min (${currentDuration}s)`}
                  </span>
                </div>
                <p className="text-xs text-[var(--text-secondary)] mb-3">
                  Videos longer than this limit will be rejected at ingestion. Set higher for podcasts, TV shows, and long-form YouTube sketches.
                </p>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                  {durationOptions.map((opt) => (
                    <button
                      key={opt.seconds}
                      type="button"
                      onClick={() => void handleSaveIngestion(opt.seconds, currentSize)}
                      className={`px-3 py-2 rounded-xl text-xs font-mono font-semibold transition-all cursor-pointer border ${
                        currentDuration === opt.seconds
                          ? 'bg-[var(--accent-lime)] text-black border-[var(--accent-lime)] font-bold shadow-sm'
                          : 'bg-[var(--bg-app)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="border-t border-[var(--border-subtle)] pt-4">
                <div className="flex items-center justify-between mb-2">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                    Max Download Size Limit
                  </h4>
                  <span className="text-xs font-mono font-bold text-[var(--accent-cyan)]">
                    {currentSize === 0 ? 'Unlimited (No limit)' : `${currentSize >= 1000 ? `${(currentSize / 1000).toFixed(1)} GB` : `${currentSize} MB`}`}
                  </span>
                </div>
                <p className="text-xs text-[var(--text-secondary)] mb-3">
                  Rejects file downloads that exceed estimated size to conserve local bandwidth and disk space.
                </p>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                  {sizeOptions.map((opt) => (
                    <button
                      key={opt.mb}
                      type="button"
                      onClick={() => void handleSaveIngestion(currentDuration, opt.mb)}
                      className={`px-3 py-2 rounded-xl text-xs font-mono font-semibold transition-all cursor-pointer border ${
                        currentSize === opt.mb
                          ? 'bg-[var(--accent-lime)] text-black border-[var(--accent-lime)] font-bold shadow-sm'
                          : 'bg-[var(--bg-app)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        );
      }

      case 'tools.vision':
      case 'analysis.frames': {
        const cv = toolsData?.cv_forensics;
        return (
          <div className="space-y-4">
            <p className="text-xs text-[var(--text-secondary)] font-medium">
              Calibrated frame sampling depth and computer vision forensics.
            </p>
            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono mb-2">
                Frame Sampling
              </h4>
              <div className="grid grid-cols-3 gap-2.5">
                {FRAME_SAMPLE_OPTIONS.map((count) => (
                  <ChoiceCard
                    key={count}
                    icon={<Film className="w-5 h-5 stroke-[2]" />}
                    title={`${count} frames`}
                    hint={count === 30 ? 'Calibrated depth' : count === 12 ? 'Fast preview' : 'Deep audit'}
                    selected={media.frame_sample_count === count}
                    onClick={() => saveMedia({ ...media, frame_sample_count: count })}
                  />
                ))}
              </div>
            </div>

            <SettingCard
              icon={<Cpu className="w-4 h-4 text-[var(--accent-lime)] stroke-[2]" />}
              title="Vision Model & Heuristics"
              right={
                <CardPill
                  text={cv?.vision_model?.mode === 'hybrid_model' ? 'Learned model ready' : 'Frequency heuristics only'}
                  tone={cv?.vision_model?.mode === 'hybrid_model' ? 'ok' : 'neutral'}
                />
              }
            />

            {mediaNotice && (
              <span className="text-[11px] font-mono text-[var(--accent-lime)]">{mediaNotice}</span>
            )}
          </div>
        );
      }

      case 'tools.health': {
        const ff = toolsData?.ffmpeg;
        const yt = toolsData?.ytdlp;
        const wh = toolsData?.whisper;
        const cv = toolsData?.cv_forensics;

        const healthRows: Array<{ id: string; label: string; run?: ToolRunStatus }> = [
          { id: 'ffmpeg', label: 'FFmpeg', run: ff?.last_run },
          { id: 'ffprobe', label: 'FFprobe', run: ff?.ffprobe_last_run },
          { id: 'ytdlp', label: 'yt-dlp', run: yt?.last_run },
          { id: 'whisper', label: 'faster-whisper', run: wh?.last_run },
          { id: 'cv_forensics', label: 'CV & signal libraries', run: cv?.last_run },
        ];

        return (
          <SettingCard
            icon={<Wrench className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />}
            title="Runtime health"
            description="Recorded from real scans. A tool that imported successfully but failed its last run is shown as failing."
            right={
              <button
                onClick={() => void loadTools()}
                disabled={toolsLoading}
                aria-label="Refresh tools status"
                className="w-7 h-7 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-60"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${toolsLoading ? 'animate-spin' : ''}`} />
              </button>
            }
          >
            <div className="space-y-1.5">
              {healthRows.map((row) => {
                const failed = row.run?.status === 'failing';
                const worked = row.run?.status === 'working';
                return (
                  <div
                    key={row.id}
                    className="flex items-start gap-2.5 py-2 border-b border-[var(--border-subtle)] last:border-b-0"
                  >
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold shrink-0 ${
                        failed
                          ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
                          : worked
                            ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                            : 'bg-[var(--bg-pill)] text-[var(--text-muted)]'
                      }`}
                    >
                      {failed ? 'failed' : worked ? 'ok' : 'no runs'}
                    </span>
                    <div className="min-w-0 flex-1">
                      <span className="block text-xs font-semibold text-[var(--text-primary)]">
                        {row.label}
                      </span>
                      <span className="block text-[10px] font-mono text-[var(--text-muted)] break-words">
                        {row.run?.runs
                          ? `${row.run.runs} run(s) · ${row.run.failures} failure(s) · last ${formatRunTime(row.run.last_run_at)}`
                          : 'No scan has used this tool yet.'}
                      </span>
                      {row.run?.last_error && (
                        <span className="block text-[10px] font-mono text-[var(--accent-danger)] break-words">
                          {row.run.last_error}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </SettingCard>
        );
      }

      default:
        return null;
    }
  };

  return (
    <div
      className={`fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-black/50 backdrop-blur-xl select-none ${
        entering ? 'animate-modal-overlay-in' : 'animate-modal-overlay-out'
      }`}
    >
      <div
        className={`w-full max-w-4xl rounded-3xl bg-[var(--bg-surface)] shadow-2xl overflow-hidden flex flex-col h-[min(88vh,44rem)] origin-center will-change-transform ${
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
          className={`px-6 py-4 bg-[var(--bg-app-acrylic)] backdrop-blur-xl ${
            entering ? 'animate-modal-content-in' : ''
          }`}
        >
          <div className="flex items-center gap-3">
            <Settings className="w-5 h-5 text-[var(--accent-lime)] stroke-[2.2]" />
            <h3 className="text-base font-bold text-[var(--text-primary)] font-display tracking-tight">
              Settings
            </h3>
            <button
              onClick={onClose}
              aria-label="Close"
              className="ml-auto w-8 h-8 rounded-full flex items-center justify-center bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-4 h-4 stroke-[2]" />
            </button>
          </div>

          <div className="mt-3 flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-1 flex-wrap min-w-0 flex-1">
              {breadcrumb.map((crumb, index) => {
                const isLast = index === breadcrumb.length - 1;
                return (
                  <React.Fragment key={crumb.id}>
                    {isLast ? (
                      <span className="text-[11px] font-bold text-[var(--text-primary)]">
                        {crumb.label}
                      </span>
                    ) : (
                      <button
                        onClick={() => goToNode(crumb.id)}
                        className="text-[11px] font-semibold text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                      >
                        {crumb.label}
                      </button>
                    )}
                    {!isLast && <ChevronRight className="w-3 h-3 text-[var(--text-muted)]" />}
                  </React.Fragment>
                );
              })}
            </div>

            <div className="relative w-48 sm:w-64 shrink-0">
              <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)] stroke-[2.2]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') setQuery('');
                  if (e.key === 'Enter' && results.length) {
                    goToNode(results[0].node.id);
                    setQuery('');
                  }
                }}
                placeholder="Search settings"
                className="w-full pl-9 pr-8 py-2 rounded-full bg-[var(--bg-pill)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              />
              {query && (
                <button
                  onClick={() => setQuery('')}
                  aria-label="Clear search"
                  className="absolute right-2 top-1/2 -translate-y-1/2 w-5 h-5 rounded-full flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row flex-1 overflow-hidden bg-[var(--bg-app-acrylic)]">
          <div
            className={`w-full sm:w-60 p-3 bg-[var(--bg-app-acrylic)] backdrop-blur-xl flex sm:flex-col gap-1 overflow-x-auto sm:overflow-y-auto shrink-0 ${
              entering ? 'animate-modal-content-in modal-stagger-1' : ''
            }`}
          >
            {NAV.map((node) => {
              const Icon = node.icon;
              const isActive = category?.id === node.id;
              return (
                <button
                  key={node.id}
                  onClick={() => goToNode(node.id, true)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`w-full flex items-center gap-2.5 px-3.5 py-2.5 rounded-2xl text-xs font-semibold transition-colors duration-150 cursor-pointer ${
                    isActive
                      ? 'bg-accent-active font-bold animate-nav-select'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                  }`}
                >
                  {Icon && <Icon className="w-4 h-4 stroke-[2] shrink-0" />}
                  <span className="truncate">{node.label}</span>
                </button>
              );
            })}
          </div>

          <div
            className={`flex-1 flex flex-col overflow-hidden bg-[var(--bg-surface)] rounded-tl-[2rem] ${
              entering ? 'animate-modal-content-in modal-stagger-2' : ''
            }`}
          >
            <div className="flex-1 overflow-y-auto px-6 sm:px-7 pt-5 pb-6">
              <div
                key={`${currentNode.id}:${trimmedQuery ? 'search' : 'view'}`}
                className={`space-y-4 ${
                  direction === 'up'
                    ? 'animate-settings-up'
                    : direction === 'down'
                      ? 'animate-settings-down'
                      : direction === 'forward'
                        ? 'animate-settings-forward'
                        : 'animate-settings-back'
                }`}
              >
                {renderPane()}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
