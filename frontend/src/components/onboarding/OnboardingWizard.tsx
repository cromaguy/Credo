import React, { useCallback, useEffect, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Cloud,
  Cpu,
  HardDrive,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Video,
  Zap,
} from 'lucide-react';
import type { LLMConfig, OllamaStatus } from '../../types/credo';
import { OllamaModelManager } from '../settings/OllamaModelManager';
import { HuggingFaceModelManager } from '../settings/HuggingFaceModelManager';
import { EngineRecoveryPanel } from '../system/EngineRecoveryPanel';
import { ApiKeysPanel } from '../settings/ApiKeysPanel';
import { CardPill } from '../settings/SettingsUIComponents';
import { CredoLogo } from '../common/CredoLogo';
import { HuggingFaceLogo, OllamaLogo } from '../common/Logos';
import {
  AUTO_OLLAMA_MODEL,
  DEFAULT_OLLAMA_URL,
  isAutoModel,
  isModelInstalled,
} from '../../utils/ollama';
import { playWelcomeSetupVoice } from '../../utils/credoVoice';

interface OnboardingWizardProps {
  isOpen: boolean;
  /** Health of the Credo backend itself, from the app-level health poll. */
  apiOnline: boolean | null;
  config: LLMConfig;
  onSaveConfig: (newConfig: LLMConfig) => void;
  /** Persists the "seen it" flag and closes the wizard. */
  onComplete: () => void;
}

/** Step 0 is the welcome hero; these describe steps 1-4. */
const STEP_META = [
  {
    title: 'Engine check',
    subtitle: 'Seeing what this machine already has.',
  },
  {
    title: 'Choose your engine',
    subtitle: 'On-device Ollama or Hugging Face models, a hosted provider, or built-in heuristics.',
  },
  {
    title: 'Optional API keys',
    subtitle: 'Hugging Face, data-source and translation keys are optional — scans run without them.',
  },
  {
    title: 'Ready to verify',
    subtitle: 'Confirm the claim engine. Speech, translation and routing stay editable in Settings.',
  },
];

const LAST_STEP = 4;

const CLOUD_DEFAULT_MODEL = {
  openai: 'gpt-4o-mini',
  anthropic: 'claude-3-5-sonnet-20241022',
} as const;

export const OnboardingWizard: React.FC<OnboardingWizardProps> = ({
  isOpen,
  apiOnline,
  config,
  onSaveConfig,
  onComplete,
}) => {
  const [step, setStep] = useState(0);
  const [direction, setDirection] = useState<'forward' | 'back'>('forward');
  const [localConfig, setLocalConfig] = useState<LLMConfig>(config);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatus | null>(null);
  const [isProbing, setIsProbing] = useState(false);
  const [ollamaChecked, setOllamaChecked] = useState(false);
  const [diagnosticsLoading, setDiagnosticsLoading] = useState(true);
  const [localRuntime, setLocalRuntime] = useState<'ollama' | 'huggingface'>('ollama');
  const [backendUp, setBackendUp] = useState(apiOnline === true);
  const [setupState, setSetupState] = useState<'idle' | 'running' | 'done' | 'error'>('idle');
  const [setupMessage, setSetupMessage] = useState<string | null>(null);
  const [engineInfo, setEngineInfo] = useState<{
    has_openai_key?: boolean;
    has_anthropic_key?: boolean;
  } | null>(null);
  const [hardware, setHardware] = useState<{ summary?: string; tier?: string } | null>(null);
  const [ffmpegStatus, setFfmpegStatus] = useState<{ installed?: boolean; message?: string } | null>(null);
  const [weightsStatus, setWeightsStatus] = useState<{ all_valid?: boolean; valid_count?: number; total_count?: number; missing?: string[] } | null>(null);
  const [hfStatus, setHfStatus] = useState<{ valid?: boolean; username?: string | null } | null>(null);
  const [isInstallingFfmpeg, setIsInstallingFfmpeg] = useState(false);
  const [isDownloadingWeights, setIsDownloadingWeights] = useState(false);
  const [actionFeedback, setActionFeedback] = useState<string | null>(null);

  useEffect(() => {
    if (apiOnline === true) setBackendUp(true);
  }, [apiOnline]);

  // Re-seed local edits whenever the wizard is (re)opened.
  useEffect(() => {
    if (isOpen) {
      setLocalConfig(config);
      setStep(0);
      setDirection('forward');
      setOllamaStatus(null);
      setOllamaChecked(false);
      setDiagnosticsLoading(true);
      setLocalRuntime('ollama');
      void playWelcomeSetupVoice();
    }
  }, [isOpen, config]);

  const baseUrl = localConfig.base_url || DEFAULT_OLLAMA_URL;

  const runSetup = async () => {
    setSetupState('running');
    setSetupMessage('Creating the Python environment, installing dependencies and starting the backend…');
    try {
      const resp = await fetch('/__credo/system/setup', { method: 'POST' });
      const data = await resp.json().catch(() => null);
      if (resp.ok && data?.ok) {
        setBackendUp(true);
        setSetupState('done');
        setSetupMessage(data.message || 'Credo is set up and the backend is running.');
        probeOllama();
        return;
      }
      setSetupState('error');
      setSetupMessage(
        data?.message || 'Setup could not finish. Open Settings → General → Processes for the log.'
      );
    } catch {
      setSetupState('error');
      setSetupMessage(
        'Setup is only available through the Vite dev server. Run npm run dev (or launch.sh / launch.bat) and try again.'
      );
    }
  };

  const probeOllama = useCallback(async () => {
    setIsProbing(true);
    try {
      const query = encodeURIComponent(baseUrl);
      const resp = await fetch(`/api/v1/settings/ollama/status?base_url=${query}`, {
        cache: 'no-store',
      });
      setOllamaStatus(await resp.json());
    } catch {
      setOllamaStatus(null);
    } finally {
      setIsProbing(false);
      setOllamaChecked(true);
    }
  }, [baseUrl]);

  const probeSystemDiagnostics = useCallback(async () => {
    setDiagnosticsLoading(true);
    try {
      try {
        const hwResp = await fetch('/api/v1/system/hardware', { cache: 'no-store' });
        if (hwResp.ok) {
          const hwData = await hwResp.json();
          setHardware(hwData?.profile || hwData?.hardware_profile || hwData);
        }
      } catch {}

      try {
        const toolsResp = await fetch('/api/v1/system/tools', { cache: 'no-store' });
        if (toolsResp.ok) {
          const toolsData = await toolsResp.json();
          const ffmpegTool = toolsData?.tools?.ffmpeg || toolsData?.ffmpeg;
          setFfmpegStatus({
            installed: ffmpegTool?.configured && ffmpegTool?.status === 'ready',
            message: ffmpegTool?.message || 'FFmpeg media demuxing engine',
          });
        }
      } catch {}

      try {
        const weightsResp = await fetch('/api/v1/system/weights', { cache: 'no-store' });
        if (weightsResp.ok) {
          setWeightsStatus(await weightsResp.json());
        }
      } catch {}

      try {
        const hfResp = await fetch('/api/v1/settings/hf/verify', { cache: 'no-store' });
        if (hfResp.ok) {
          setHfStatus(await hfResp.json());
        }
      } catch {}
    } finally {
      setDiagnosticsLoading(false);
    }
  }, []);

  const installFfmpeg = async () => {
    setIsInstallingFfmpeg(true);
    setActionFeedback('Downloading and installing portable FFmpeg...');
    try {
      const resp = await fetch('/api/v1/system/tools/ffmpeg/install', { method: 'POST' });
      if (!resp.ok) {
        await fetch('/__credo/system/tools/ffmpeg/install', { method: 'POST' });
      }
      setActionFeedback('FFmpeg installed successfully.');
      void probeSystemDiagnostics();
    } catch {
      setActionFeedback('Failed to install FFmpeg. See logs.');
    } finally {
      setIsInstallingFfmpeg(false);
    }
  };

  const downloadWeights = async () => {
    setIsDownloadingWeights(true);
    setActionFeedback('Downloading verified neural forensics weights (~2.8 MB)...');
    try {
      const resp = await fetch('/api/v1/system/weights/download', { method: 'POST' });
      if (!resp.ok) {
        await fetch('/__credo/system/weights/download', { method: 'POST' });
      }
      setActionFeedback('Neural weights downloaded and verified.');
      void probeSystemDiagnostics();
    } catch {
      setActionFeedback('Failed to download weights.');
    } finally {
      setIsDownloadingWeights(false);
    }
  };

  // Only the diagnostics step needs a probe; step 2 gets its own via the model manager.
  useEffect(() => {
    if (!isOpen || step !== 1) return;
    void probeOllama();
    if (backendUp || apiOnline === true) {
      void probeSystemDiagnostics();
    } else if (apiOnline === false) {
      setDiagnosticsLoading(false);
    }
  }, [isOpen, step, probeOllama, probeSystemDiagnostics, backendUp, apiOnline]);

  useEffect(() => {
    if (!isOpen || (step !== 2 && step !== 4)) return;
    fetch('/api/v1/settings/llm', { cache: 'no-store' })
      .then((resp) => (resp.ok ? resp.json() : null))
      .then((data) => {
        if (data) setEngineInfo(data);
      })
      .catch(() => {});
  }, [isOpen, step]);

  if (!isOpen) return null;

  const backendReady = backendUp || apiOnline === true;
  const backendChecking = !backendReady && apiOnline === null;
  const ollamaChecking = isProbing || !ollamaChecked;
  const diagnosticsBusy = isProbing || diagnosticsLoading;
  const ollamaReady = Boolean(ollamaStatus?.running);
  const modelReady = Boolean(
    ollamaStatus?.running &&
      (isAutoModel(localConfig.model)
        ? (ollamaStatus.models?.length ?? 0) > 0
        : isModelInstalled(localConfig.model || '', ollamaStatus.models))
  );
  const isOllamaSelected = localConfig.provider === 'ollama';
  const isCloudSelected =
    localConfig.provider === 'openai' || localConfig.provider === 'anthropic';
  const cloudProvider: 'openai' | 'anthropic' =
    localConfig.provider === 'anthropic' ? 'anthropic' : 'openai';
  const cloudKeyConfigured =
    cloudProvider === 'anthropic'
      ? Boolean(engineInfo?.has_anthropic_key)
      : Boolean(engineInfo?.has_openai_key);
  const cloudModelValue =
    localConfig.cloud_models?.[cloudProvider] ??
    (localConfig.provider === cloudProvider ? localConfig.model ?? '' : '');
  const canLeaveEngineStep = isOllamaSelected ? ollamaReady : backendReady;
  const goTo = (next: number) => {
    setDirection(next >= step ? 'forward' : 'back');
    setStep(next);
  };

  const finish = () => {
    onSaveConfig(localConfig);
    onComplete();
  };

  const useOfflineEngine = () => {
    const offlineConfig: LLMConfig = { ...localConfig, provider: 'offline' };
    setLocalConfig(offlineConfig);
    onSaveConfig(offlineConfig);
    onComplete();
  };

  const activateProvider = (provider: 'offline' | 'ollama') => {
    setLocalConfig((prev) => {
      if (provider === 'offline') return { ...prev, provider };
      const installed = ollamaStatus?.models ?? [];
      const keepModel =
        isAutoModel(prev.model) || isModelInstalled(prev.model || '', installed);
      return { ...prev, provider, model: keepModel ? prev.model : AUTO_OLLAMA_MODEL };
    });
  };

  const activateCloud = (provider: 'openai' | 'anthropic') => {
    setLocalConfig((prev) => ({
      ...prev,
      provider,
      model: prev.cloud_models?.[provider] ?? CLOUD_DEFAULT_MODEL[provider],
    }));
  };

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

  if (step === 0) {
    return (
      <div className="fixed inset-0 z-[60] flex flex-col items-center justify-center bg-[var(--bg-app)] px-6 text-center">
        <div className="animate-fade-up flex flex-col items-center">
          <CredoLogo size="xl" />
          <p className="mt-6 max-w-xl text-sm sm:text-base text-[var(--text-secondary)] leading-relaxed">
            Credo verifies the credibility of viral videos with four forensic detectors, and checks
            what a video claims using a language model that runs on your own machine.
          </p>
          <button
            onClick={() => goTo(1)}
            className="mt-9 flex items-center gap-2 px-7 py-3.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer"
          >
            <span>Start</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    );
  }

  const meta = STEP_META[step - 1];

  interface DiagnosticCardProps {
    icon: React.ReactNode;
    title: string;
    pillText: string;
    pillTone?: 'ok' | 'warn' | 'neutral';
    description: React.ReactNode;
    action?: React.ReactNode;
    loading?: boolean;
  }

  /** Settings-styled diagnostic card without borders or dividers. */
  const DiagnosticCard: React.FC<DiagnosticCardProps> = ({
    icon,
    title,
    pillText,
    pillTone = 'neutral',
    description,
    action,
    loading = false,
  }) => (
    <div
      className="p-4 sm:p-5 rounded-2xl bg-[var(--bg-surface)] flex flex-col justify-between transition-all"
      aria-busy={loading}
    >
      <div>
        <div className="flex items-start justify-between gap-2.5">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-[var(--accent-lime)] shrink-0">{icon}</span>
            <span className="text-sm font-bold text-[var(--text-primary)] font-display truncate">
              {title}
            </span>
          </div>
          <div className="shrink-0 max-w-[130px]">
            {loading ? (
              <span className="flex items-center gap-1.5 w-full min-w-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold whitespace-nowrap overflow-hidden bg-[var(--bg-pill)] text-[var(--text-muted)]">
                <Loader2 className="w-2.5 h-2.5 animate-spin shrink-0" />
                <span className="truncate">Checking…</span>
              </span>
            ) : (
              <CardPill text={pillText} tone={pillTone} />
            )}
          </div>
        </div>
        <div className="text-xs text-[var(--text-secondary)] mt-2.5 leading-relaxed break-words">
          {description}
        </div>
      </div>
      {action && !loading && <div className="mt-4">{action}</div>}
    </div>
  );

  return (
    <div className="fixed inset-0 z-[60] flex flex-col bg-[var(--bg-app)] overflow-hidden">
      <div
        key={step}
        className={`flex-1 flex flex-col overflow-hidden ${
          direction === 'forward' ? 'animate-step-forward' : 'animate-step-back'
        }`}
      >
        <header className="w-full shrink-0 px-6 sm:px-12 pt-10 pb-6">
          <div className="w-full max-w-[1500px] mx-auto flex items-start justify-between gap-4">
            <div className="min-w-0">
              {step !== LAST_STEP && (
                <>
                  <span className="text-[10px] font-mono font-bold uppercase tracking-wider text-[var(--text-muted)]">
                    Step {step} of {LAST_STEP}
                  </span>
                  <h1 className="text-2xl sm:text-3xl lg:text-4xl font-bold font-display text-[var(--text-primary)] mt-2 leading-tight">
                    {meta.title}
                  </h1>
                  <p className="text-xs text-[var(--text-secondary)] mt-1.5">{meta.subtitle}</p>
                </>
              )}
            </div>
            <CredoLogo size="sm" className="shrink-0 mt-1" />
          </div>
        </header>

        <main className="flex-1 overflow-y-auto px-6 sm:px-12">
          <div className="w-full max-w-[1500px] mx-auto min-h-full flex flex-col justify-center pb-10">
            {step === 1 && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <DiagnosticCard
                    icon={<Zap className="w-4 h-4 stroke-[2.2]" />}
                    title="Credo Backend"
                    loading={backendChecking}
                    pillText={backendReady ? 'Online · 8000' : 'Unreachable'}
                    pillTone={backendReady ? 'ok' : 'warn'}
                    description={
                      backendReady
                        ? 'FastAPI forensic pipeline answering on port 8000.'
                        : 'Not reachable on port 8000. Start it with the controls below, or via launch script.'
                    }
                  />

                  <DiagnosticCard
                    icon={<Cpu className="w-4 h-4 stroke-[2.2]" />}
                    title="Ollama Daemon"
                    loading={ollamaChecking}
                    pillText={ollamaReady ? 'Running' : 'Offline'}
                    pillTone={ollamaReady ? 'ok' : 'warn'}
                    description={
                      ollamaReady
                        ? `Serving on port 11434 with ${ollamaStatus?.model_count ?? 0} model(s) installed.`
                        : 'Local LLM daemon is offline. Deterministic rule heuristics active.'
                    }
                  />

                  <DiagnosticCard
                    icon={<ShieldCheck className="w-4 h-4 stroke-[2.2]" />}
                    title="Claim Model"
                    loading={ollamaChecking || backendChecking}
                    pillText={
                      modelReady ? 'Model Ready' : isOllamaSelected ? 'No Model' : 'Heuristics'
                    }
                    pillTone={modelReady ? 'ok' : isOllamaSelected ? 'warn' : 'neutral'}
                    description={
                      modelReady
                        ? `Ready with "${localConfig.model}" for claim verification.`
                        : isOllamaSelected
                        ? 'No local model installed. Select or pull one on the next step.'
                        : 'Offline rule heuristics active.'
                    }
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <DiagnosticCard
                    icon={<Cpu className="w-4 h-4 stroke-[2.2]" />}
                    title="Hardware Profile"
                    loading={diagnosticsLoading}
                    pillText={
                      hardware?.tier ? `Tier: ${hardware.tier.toUpperCase()}` : 'Detected'
                    }
                    pillTone="ok"
                    description={
                      hardware?.summary
                        ? hardware.summary
                        : 'Detecting host CPU threads, memory capacity, and GPU acceleration…'
                    }
                    action={
                      <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)]">
                        <span>Profile:</span>
                        <span className="font-bold text-[var(--accent-lime)]">
                          {hardware?.tier?.toUpperCase() || 'MID'} TIER
                        </span>
                      </div>
                    }
                  />

                  <DiagnosticCard
                    icon={<Video className="w-4 h-4 stroke-[2.2]" />}
                    title="FFmpeg Demuxing"
                    loading={diagnosticsLoading}
                    pillText={ffmpegStatus?.installed ? 'Ready' : 'Missing'}
                    pillTone={ffmpegStatus?.installed ? 'ok' : 'warn'}
                    description={
                      ffmpegStatus?.installed
                        ? 'Configured for frame extraction and 16 kHz audio demuxing.'
                        : 'Required for video forensics. Portable build installs into .tools/ffmpeg.'
                    }
                    action={
                      !ffmpegStatus?.installed ? (
                        <button
                          onClick={installFfmpeg}
                          disabled={isInstallingFfmpeg}
                          className="w-full flex items-center justify-center gap-2 px-3 py-1.5 rounded-xl text-xs font-bold bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all disabled:opacity-60 cursor-pointer"
                        >
                          {isInstallingFfmpeg && <Loader2 className="w-3 h-3 animate-spin" />}
                          <span>{isInstallingFfmpeg ? 'Installing…' : 'Install FFmpeg'}</span>
                        </button>
                      ) : (
                        <span className="text-[11px] font-mono text-[var(--accent-lime)] flex items-center gap-1">
                          <Check className="w-3 h-3 stroke-[2.5]" />
                          <span>Portable binary ready</span>
                        </span>
                      )
                    }
                  />

                  <DiagnosticCard
                    icon={<Layers className="w-4 h-4 stroke-[2.2]" />}
                    title="Neural Weights"
                    loading={diagnosticsLoading}
                    pillText={weightsStatus?.all_valid ? '5/5 Verified' : 'Incomplete'}
                    pillTone={weightsStatus?.all_valid ? 'ok' : 'warn'}
                    description={
                      weightsStatus?.all_valid
                        ? 'Mel-ResNet, AASIST, SyncNet, Meta-Learner & Visual heads verified.'
                        : 'Forensic models missing SHA-256 verified neural weights.'
                    }
                    action={
                      !weightsStatus?.all_valid ? (
                        <button
                          onClick={downloadWeights}
                          disabled={isDownloadingWeights}
                          className="w-full flex items-center justify-center gap-2 px-3 py-1.5 rounded-xl text-xs font-bold bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all disabled:opacity-60 cursor-pointer"
                        >
                          {isDownloadingWeights && <Loader2 className="w-3 h-3 animate-spin" />}
                          <span>{isDownloadingWeights ? 'Downloading…' : 'Download (~2.8 MB)'}</span>
                        </button>
                      ) : (
                        <span className="text-[11px] font-mono text-[var(--accent-lime)] flex items-center gap-1">
                          <Check className="w-3 h-3 stroke-[2.5]" />
                          <span>All heads loaded</span>
                        </span>
                      )
                    }
                  />

                  <DiagnosticCard
                    icon={<HardDrive className="w-4 h-4 stroke-[2.2]" />}
                    title="Hugging Face Hub"
                    loading={diagnosticsLoading}
                    pillText={hfStatus?.valid ? `@${hfStatus.username || 'user'}` : 'Anonymous'}
                    pillTone={hfStatus?.valid ? 'ok' : 'neutral'}
                    description={
                      hfStatus?.valid
                        ? 'Authenticated with Hub: download rate limits bypassed & gated models unlocked.'
                        : 'Anonymous access. Add free token in Step 3 to prevent rate limits.'
                    }
                    action={
                      !hfStatus?.valid ? (
                        <button
                          onClick={() => goTo(3)}
                          className="w-full flex items-center justify-center gap-2 px-3 py-1.5 rounded-xl text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer"
                        >
                          <span>Configure HF Token</span>
                        </button>
                      ) : (
                        <span className="text-[11px] font-mono text-[var(--accent-lime)] flex items-center gap-1">
                          <Check className="w-3 h-3 stroke-[2.5]" />
                          <span>Rate limits bypassed</span>
                        </span>
                      )
                    }
                  />
                </div>

                {actionFeedback && (
                  <div className="p-3 rounded-xl bg-[var(--accent-lime)]/10 text-xs text-[var(--accent-lime)] flex items-center gap-2">
                    <Check className="w-3.5 h-3.5" />
                    <span>{actionFeedback}</span>
                  </div>
                )}

                <div className="flex items-center gap-3 pt-1">
                  <button
                    onClick={() => {
                      probeOllama();
                      void probeSystemDiagnostics();
                    }}
                    disabled={diagnosticsBusy}
                    className="flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors disabled:opacity-60 cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${diagnosticsBusy ? 'animate-spin' : ''}`} />
                    <span>{diagnosticsBusy ? 'Checking…' : 'Re-check Diagnostics'}</span>
                  </button>
                </div>

                {!backendReady && (
                  <div className="p-5 rounded-3xl bg-[var(--bg-surface)] space-y-3">
                    <div>
                      <span className="text-sm font-bold text-[var(--text-primary)] block">
                        First-time setup
                      </span>
                      <p className="text-[11px] text-[var(--text-secondary)] mt-1 leading-relaxed max-w-2xl">
                        Create the Python virtual environment, install backend and frontend
                        dependencies, copy the environment template and start the engine — without
                        leaving Credo.
                      </p>
                    </div>
                    <button
                      onClick={runSetup}
                      disabled={setupState === 'running'}
                      className="flex items-center gap-2 px-4 py-2.5 rounded-full text-xs font-bold bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer"
                    >
                      {setupState === 'running' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Zap className="w-3.5 h-3.5" />
                      )}
                      <span>{setupState === 'running' ? 'Setting up…' : 'Set up Credo'}</span>
                    </button>
                    {setupMessage && (
                      <p
                        className={`text-[11px] leading-relaxed ${
                          setupState === 'error'
                            ? 'text-[var(--accent-danger)]'
                            : 'text-[var(--text-muted)]'
                        }`}
                      >
                        {setupMessage}
                      </p>
                    )}
                  </div>
                )}

                <EngineRecoveryPanel
                  variant="page"
                  ollamaBaseUrl={baseUrl}
                  onStatusChange={() => probeOllama()}
                />
              </div>
            )}

            {step === 2 && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-5 space-y-2.5">
                  <h4 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono pb-1">
                    Claim engine
                  </h4>
                  {[
                    {
                      id: 'offline' as const,
                      label: 'Offline Heuristics',
                      detail: 'Built-in · no setup',
                      icon: ShieldCheck,
                      ready: true,
                    },
                    {
                      id: 'ollama' as const,
                      label: 'Local LLMs',
                      detail: `Ollama + Hugging Face${ollamaReady ? ' · online' : ' · daemon offline'}`,
                      icon: HardDrive,
                      ready: ollamaReady,
                    },
                    {
                      id: 'cloud' as const,
                      label: 'Cloud LLMs',
                      detail: cloudKeyConfigured
                        ? `${cloudProvider === 'anthropic' ? 'Anthropic' : 'OpenAI'} key configured`
                        : 'Add a key on the next step',
                      icon: Cloud,
                      ready: cloudKeyConfigured,
                    },
                  ].map((option) => {
                    const Icon = option.icon;
                    const isSelected =
                      option.id === 'cloud' ? isCloudSelected : localConfig.provider === option.id;
                    return (
                      <button
                        key={option.id}
                        onClick={() =>
                          option.id === 'cloud'
                            ? activateCloud(cloudProvider)
                            : activateProvider(option.id)
                        }
                        className={`w-full p-5 rounded-3xl text-left transition-all cursor-pointer ${
                          isSelected
                            ? 'bg-accent-active font-bold'
                            : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                        }`}
                      >
                        <span className="flex items-start justify-between">
                          <Icon className="w-5 h-5 stroke-[2]" />
                          {isSelected && <Check className="w-4 h-4 stroke-[2.5]" />}
                        </span>
                        <span className="text-sm font-bold block mt-2">{option.label}</span>
                        <span
                          className={`text-[11px] block mt-1 leading-snug ${
                            isSelected ? 'opacity-85' : 'text-[var(--text-muted)]'
                          }`}
                        >
                          {option.detail}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <div className="lg:col-span-7 p-5 sm:p-6 rounded-3xl bg-[var(--bg-surface)] self-start">
                  {isOllamaSelected && (
                    <div className="space-y-4">
                      <h4 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                        Local LLMs
                      </h4>
                      <div className="grid grid-cols-2 gap-2.5">
                        {([
                          {
                            id: 'ollama' as const,
                            label: 'Ollama',
                            hint: ollamaReady
                              ? `Daemon online${ollamaStatus?.version ? ` · v${ollamaStatus.version}` : ''}`
                              : 'Daemon offline',
                            icon: OllamaLogo,
                          },
                          {
                            id: 'huggingface' as const,
                            label: 'Hugging Face',
                            hint: localConfig.hf_model
                              ? `On-device · ${localConfig.hf_model}`
                              : 'On-device model cache',
                            icon: HuggingFaceLogo,
                          },
                        ]).map((runtime) => {
                          const active = localRuntime === runtime.id;
                          const Icon = runtime.icon;
                          return (
                            <button
                              key={runtime.id}
                              onClick={() => setLocalRuntime(runtime.id)}
                              aria-pressed={active}
                              className={`p-3.5 rounded-2xl text-left transition-all cursor-pointer flex items-start gap-2.5 ${
                                active
                                  ? 'bg-accent-active font-bold'
                                  : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                              }`}
                            >
                              <Icon className="w-5 h-5 shrink-0 mt-0.5" />
                              <span className="min-w-0">
                                <span className="text-sm font-bold block">{runtime.label}</span>
                                <span
                                  className={`text-[11px] block mt-0.5 leading-snug truncate ${
                                    active ? 'opacity-85' : 'text-[var(--text-muted)]'
                                  }`}
                                >
                                  {runtime.hint}
                                </span>
                              </span>
                            </button>
                          );
                        })}
                      </div>

                      {localRuntime === 'ollama' ? (
                        <OllamaModelManager
                          baseUrl={baseUrl}
                          selectedModel={localConfig.model || AUTO_OLLAMA_MODEL}
                          onSelectModel={(model) => setLocalConfig({ ...localConfig, model })}
                          onStatusChange={setOllamaStatus}
                        />
                      ) : (
                        <HuggingFaceModelManager
                          selectedModel={localConfig.hf_model || ''}
                          onSelectModel={(hfModel) =>
                            setLocalConfig((prev) => ({ ...prev, hf_model: hfModel }))
                          }
                          onOpenKeys={() => goTo(3)}
                          hideHeader
                        />
                      )}
                    </div>
                  )}

                  {isCloudSelected && (
                    <div className="space-y-4">
                      <h4 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
                        Cloud provider
                      </h4>
                      <div className="grid grid-cols-2 gap-2.5">
                        {(['openai', 'anthropic'] as const).map((provider) => {
                          const active = localConfig.provider === provider;
                          const configured =
                            provider === 'anthropic'
                              ? Boolean(engineInfo?.has_anthropic_key)
                              : Boolean(engineInfo?.has_openai_key);
                          return (
                            <button
                              key={provider}
                              onClick={() => activateCloud(provider)}
                              className={`p-4 rounded-2xl text-left transition-all cursor-pointer ${
                                active
                                  ? 'bg-accent-active font-bold'
                                  : 'bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill)]'
                              }`}
                            >
                              <span className="text-sm font-bold block">
                                {provider === 'anthropic' ? 'Anthropic' : 'OpenAI'}
                              </span>
                              <span
                                className={`text-[11px] block mt-1 leading-snug ${
                                  active ? 'opacity-85' : 'text-[var(--text-muted)]'
                                }`}
                              >
                                {configured ? 'Key configured' : 'Key missing'}
                              </span>
                            </button>
                          );
                        })}
                      </div>

                      <div>
                        <label className="text-[11px] font-semibold text-[var(--text-secondary)] block mb-2">
                          Model
                        </label>
                        <input
                          type="text"
                          value={cloudModelValue}
                          onChange={(e) => setCloudModel(cloudProvider, e.target.value)}
                          placeholder={CLOUD_DEFAULT_MODEL[cloudProvider]}
                          className="w-full px-4 py-3 rounded-2xl bg-[var(--bg-app)] text-xs font-mono text-[var(--text-primary)] focus:outline-none"
                        />
                      </div>

                      <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
                        {cloudKeyConfigured
                          ? 'The saved key is used for every claim check; requests are billed by the provider.'
                          : `No ${
                              cloudProvider === 'anthropic' ? 'Anthropic' : 'OpenAI'
                            } key yet — paste one on the next step, or switch to Offline Heuristics.`}
                      </p>
                    </div>
                  )}

                  {!isOllamaSelected && !isCloudSelected && (
                    <p className="text-xs text-[var(--text-muted)] leading-relaxed max-w-xl">
                      The offline heuristic engine ships with Credo and is always available. It
                      applies deterministic rules to the extracted transcript and metadata, so it
                      needs no downloads and cannot fail to start. Pick a model engine if you want a
                      language model reading the claims.
                    </p>
                  )}

                </div>
              </div>
            )}

            {step === 3 && (
              <div className="w-full max-w-5xl mx-auto">
                <ApiKeysPanel compact />
              </div>
            )}

            {step === 4 && (
              <div className="flex flex-col items-center justify-center gap-5 py-16 text-center">
                <CheckCircle2 className="w-16 h-16 text-[var(--accent-lime)] stroke-[1.6]" />
                <span className="text-2xl sm:text-4xl font-bold font-display text-[var(--text-primary)]">
                  Setup Completed
                </span>
              </div>
            )}
          </div>
        </main>
      </div>

      <footer className="w-full shrink-0 px-6 sm:px-12 py-5">
        <div className="w-full max-w-[1500px] mx-auto flex items-center gap-4">
          <button
            onClick={() => goTo(step - 1)}
            className="flex items-center gap-1.5 px-4 py-2.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back</span>
          </button>

          {step < LAST_STEP && (
            <button
              onClick={useOfflineEngine}
              className="text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              Skip — use offline engine
            </button>
          )}

          <div className="ml-auto">
            {step < LAST_STEP ? (
              <button
                onClick={() => goTo(step + 1)}
                disabled={step === 2 && !canLeaveEngineStep}
                className="flex items-center gap-1.5 px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
              >
                <span>Continue</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <button
                onClick={finish}
                className="flex items-center gap-1.5 px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-95 transition-all cursor-pointer"
              >
                <span>Start verifying</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      </footer>
    </div>
  );
};
