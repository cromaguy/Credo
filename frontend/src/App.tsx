import { useState, useEffect, useCallback, useRef } from 'react';
import { AlertCircle, AlertTriangle, Fingerprint } from 'lucide-react';
import { DockNav, type NavItem } from './components/layout/DockNav';
import { CredoLogo } from './components/common/CredoLogo';
import { TopBar, type ActiveTab } from './components/layout/TopBar';
import { Subheader } from './components/layout/Subheader';
import { OmniInput } from './components/input/OmniInput';
import { PipelineTracker } from './components/pipeline/PipelineTracker';
import { ScanDock } from './components/pipeline/ScanDock';
import { UpdateNotificationDock } from './components/pipeline/UpdateNotificationDock';
import { ScorecardHero } from './components/scorecard/ScorecardHero';
import { ReportReveal } from './components/scorecard/ReportReveal';
import { VisualRealismCard } from './components/bento/VisualRealismCard';
import { AudioVoiceCard } from './components/bento/AudioVoiceCard';
import { CapsuleEqualizerCard } from './components/bento/CapsuleEqualizerCard';
import { AuditTimelineCard } from './components/bento/AuditTimelineCard';
import { ShapWaterfall } from './components/scorecard/ShapWaterfall';
import { EvidenceTrail } from './components/scorecard/EvidenceTrail';
import { ContentTranscript } from './components/scorecard/ContentTranscript';
import { ForensicInspectors } from './components/inspectors/ForensicInspectors';
import { SettingsModal, type SettingsTab } from './components/settings/SettingsModal';
import { ErrorBoundary } from './components/common/ErrorBoundary';
import { OnboardingWizard } from './components/onboarding/OnboardingWizard';
import { CatastrophicOutageView } from './components/system/CatastrophicOutageView';
import { AuditDrawer } from './components/history/AuditDrawer';
import { MonitoringView } from './components/views/MonitoringView';
import { SectionHeading } from './components/common/SectionHeading';
import { InsightsView } from './components/views/InsightsView';
import { useTheme } from './hooks/useTheme';
import { usePreferences } from './hooks/usePreferences';
import { useLLMSettings } from './hooks/useLLMSettings';
import {
  AUTO_OLLAMA_MODEL,
  DEFAULT_OLLAMA_URL,
  isAutoModel,
  isEngineBroken,
  isModelInstalled,
} from './utils/ollama';
import { installConsoleCapture } from './utils/consoleBuffer';
import {
  playScanStartVoice,
  playScanCompleteVoice,
  playScanFailedVoice,
  playReportOpenVoice,
  playBackendStartedVoice,
  playSystemOfflineVoice,
  playUpdateAvailableVoice,
} from './utils/credoVoice';
import type { BatchProgress, JobProgress, ReportSummary, TrustScoreCard } from './types/credo';

/** Marks that first-run engine setup has been shown at least once. */
const ONBOARDING_SEEN_KEY = 'credo_onboarding_complete_v1';

const TAB_ORDER: ActiveTab[] = ['verify', 'monitoring', 'support'];

// Captures browser warnings/uncaught errors so the developer log viewer can show them.
installConsoleCapture();

export function App() {
  const { theme, setTheme, accent, setAccent } = useTheme();
  const { preferences, updatePreference, toggleDeveloperMode } = usePreferences();
  const { config: llmConfig, saveConfig: saveLLMConfig } = useLLMSettings();

  const [mode, setMode] = useState<'idle' | 'analyzing' | 'report'>('idle');
  const [activeTab, setActiveTab] = useState<ActiveTab>('verify');
  const [tabDirection, setTabDirection] = useState<'forward' | 'back'>('forward');

  const [activeUrl, setActiveUrl] = useState('');
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  const [progress, setProgress] = useState<JobProgress>({
    level: 0,
    stage: 'queued',
    message: 'Initiating verification pipeline...',
    percent: 5,
  });
  const [scorecard, setScorecard] = useState<TrustScoreCard | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('general');
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [searchToken, setSearchToken] = useState(0);
  const [shellToken, setShellToken] = useState(0);
  const [isOnboardingOpen, setIsOnboardingOpen] = useState(false);

  const activeNav: NavItem = isSettingsOpen
    ? (settingsTab === 'engine' ? 'engine' : 'settings')
    : isHistoryOpen
    ? 'history'
    : isOnboardingOpen
    ? 'support'
    : activeTab;
  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [isLoadingReports, setIsLoadingReports] = useState(true);
  const [reportReveal, setReportReveal] = useState<'verdict' | 'score' | 'report' | null>(null);
  const revealTimersRef = useRef<number[]>([]);
  // Guards the breakage probe so a dead engine opens setup at most once per session.
  const engineCheckedRef = useRef(false);
  const streamRef = useRef<EventSource | null>(null);
  const jobIdRef = useRef<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeScanUrl, setActiveScanUrl] = useState<string>('');
  const [scanStartedAt, setScanStartedAt] = useState<number | null>(null);
  const [updatesSummary, setUpdatesSummary] = useState<{ count: number; items: any[] } | null>(null);
  const [batchProgress, setBatchProgress] = useState<BatchProgress | null>(null);
  const [updatesDismissed, setUpdatesDismissed] = useState(false);

  useEffect(() => {
    let isMounted = true;
    const checkUpdates = async () => {
      try {
        const resp = await fetch('/api/v1/system/updates', { cache: 'no-store' });
        if (!resp.ok) return;
        const data = await resp.json();
        if (isMounted) {
          if (data?.batch_progress) {
            setBatchProgress(data.batch_progress);
          }
          const avail = data?.summary?.updates_available || 0;
          const updating = (data?.items || []).filter((it: any) => it.status === 'update_available');
          if (avail > 0) {
            setUpdatesSummary((prev) => {
              if (!prev || prev.count < avail) {
                void playUpdateAvailableVoice(preferences.credoVoiceEnabled);
              }
              return { count: avail, items: updating };
            });
          } else {
            setUpdatesSummary(null);
          }
        }
      } catch {
      }
    };

    void checkUpdates();
    const interval = window.setInterval(checkUpdates, 5 * 60 * 1000);
    return () => {
      isMounted = false;
      window.clearInterval(interval);
    };
  }, []);

  // Poll update task progress when sequential queue is active
  useEffect(() => {
    if (!batchProgress || batchProgress.status !== 'in_progress') return;

    const interval = window.setInterval(async () => {
      try {
        const resp = await fetch('/api/v1/system/updates/tasks', { cache: 'no-store' });
        if (!resp.ok) return;
        const data = await resp.json();
        if (data?.batch_progress) {
          setBatchProgress(data.batch_progress);
          if (data.batch_progress.status === 'completed') {
            // Refresh main dependency list on completion
            fetch('/api/v1/system/updates', { cache: 'no-store' })
              .then((r) => r.json())
              .then((fresh) => {
                const avail = fresh?.summary?.updates_available || 0;
                const updating = (fresh?.items || []).filter((it: any) => it.status === 'update_available');
                setUpdatesSummary(avail > 0 ? { count: avail, items: updating } : null);
              })
              .catch(() => {});
          }
        }
      } catch {
      }
    }, 1200);

    return () => window.clearInterval(interval);
  }, [batchProgress]);

  useEffect(() => {
    if (!isSettingsOpen) {
      void fetch('/api/v1/system/updates/tasks', { cache: 'no-store' })
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (data?.batch_progress && data.batch_progress.status !== 'idle') {
            setBatchProgress(data.batch_progress);
            if (data.batch_progress.status === 'in_progress') {
              setUpdatesDismissed(false);
            }
          }
        })
        .catch(() => {});
    }
  }, [isSettingsOpen]);

  const clearRevealTimers = () => {
    revealTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    revealTimersRef.current = [];
  };

  const stopPolling = () => {
    if (pollTimerRef.current) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => () => {
    clearRevealTimers();
    stopPolling();
  }, []);

  const startJobPolling = (jobId: string) => {
    stopPolling();
    pollTimerRef.current = window.setInterval(async () => {
      try {
        const resp = await fetch(`/api/v1/jobs/${jobId}?_t=${Date.now()}`, { cache: 'no-store' });
        if (!resp.ok) {
          if (resp.status === 404) {
            stopPolling();
            setActiveJobId(null);
            sessionStorage.removeItem('credo_active_job_id');
            sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
            setErrorMsg('Verification job was not found.');
            setMode('idle');
          }
          return;
        }
        const data = await resp.json();
        if (data.progress) setProgress(data.progress);
        if (data.status === 'completed' && data.scorecard) {
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          presentReport(data.scorecard);
          fetchReports();
          streamRef.current?.close();
          streamRef.current = null;
          jobIdRef.current = null;
        } else if (data.status === 'cancelled') {
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          streamRef.current?.close();
          streamRef.current = null;
          jobIdRef.current = null;
          setMode('idle');
        } else if (data.status === 'failed') {
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          streamRef.current?.close();
          streamRef.current = null;
          jobIdRef.current = null;
          setErrorMsg(data.error || 'Verification job failed.');
          void playScanFailedVoice(preferences.credoVoiceEnabled);
          setMode('idle');
        }
      } catch (err) {
        console.warn('Polling error for job:', err);
      }
    }, 2500);
  };

  const handleReset = () => {
    clearRevealTimers();
    stopPolling();
    setReportReveal(null);
    const inFlightJob = jobIdRef.current;
    streamRef.current?.close();
    streamRef.current = null;
    jobIdRef.current = null;
    setActiveJobId(null);
    setActiveScanUrl('');
    sessionStorage.removeItem('credo_active_job_id');
    sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
    if (inFlightJob) {
      fetch(`/api/v1/jobs/${inFlightJob}`, { method: 'DELETE' }).catch(() => {});
    }
    setMode('idle');
    setScorecard(null);
    setActiveUrl('');
    setErrorMsg(null);
  };

  const handleCancelScan = () => {
    stopPolling();
    const inFlightJob = jobIdRef.current;

    streamRef.current?.close();
    streamRef.current = null;
    jobIdRef.current = null;
    setActiveJobId(null);
    setActiveScanUrl('');
    sessionStorage.removeItem('credo_active_job_id');
    sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);

    if (inFlightJob) {
      fetch(`/api/v1/jobs/${inFlightJob}`, { method: 'DELETE' }).catch(() => {});
    }

    setMode('idle');
    setScorecard(null);
    setActiveUrl('');
    setProgress({
      level: 0,
      stage: 'queued',
      message: 'Verification scan cancelled.',
      percent: 0,
    });
  };

  const presentReport = (card: TrustScoreCard, isHistorical = false) => {
    clearRevealTimers();
    setScorecard(card);
    setMode('report');
    setReportReveal('verdict');
    if (!isHistorical) {
      void playScanCompleteVoice(preferences.credoVoiceEnabled);
    }
    revealTimersRef.current = [
      window.setTimeout(() => setReportReveal('score'), 900),
      window.setTimeout(() => setReportReveal('report'), 2500),
    ];
  };

  const handleSelectReport = async (videoId: string, isAutoLoad = false) => {
    setErrorMsg(null);
    setIsHistoryOpen(false);
    setActiveTab('verify');
    if (!isAutoLoad) {
      void playReportOpenVoice(preferences.credoVoiceEnabled);
    }
    try {
      const resp = await fetch(`/api/v1/reports/${videoId}?_t=${Date.now()}`, { cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        setActiveUrl(data.source_url || '');
        presentReport(data, true);
      } else {
        setErrorMsg(`Failed to retrieve audit report for '${videoId}'.`);
      }
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to load report.');
    }
  };

  const handleRerunReport = async (videoId: string) => {
    setErrorMsg(null);
    setIsHistoryOpen(false);
    setActiveTab('verify');
    setScorecard(null);
    setMode('analyzing');
    void playScanStartVoice(preferences.credoVoiceEnabled);
    setProgress({
      level: 0,
      stage: 'queued',
      message: 'Queueing re-run from cached media...',
      percent: 10,
    });

    try {
      const resp = await fetch(`/api/v1/reports/${videoId}/rerun`, { method: 'POST' });
      if (!resp.ok) {
        const err = await resp.json().catch(() => null);
        throw new Error(err?.detail || 'Failed to start the re-run.');
      }
      const data = await resp.json();
      const reportItem = reports.find((r) => r.video_id === videoId);
      const targetUrl = data.source_url || reportItem?.source_url || videoId;
      setActiveScanUrl(targetUrl);
      setActiveUrl(targetUrl);
      sessionStorage.setItem('credo_active_url', targetUrl);
      setActiveJobId(data.job_id);
      sessionStorage.setItem('credo_active_job_id', data.job_id);
      const now = Date.now();
      setScanStartedAt(now);
      sessionStorage.setItem('credo_scan_started_at', String(now));
      subscribeToJobStream(data.job_id);
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to re-run this audit.');
      setMode('idle');
    }
  };

  const prevApiOnlineRef = useRef<boolean | null>(null);

  const checkHealth = useCallback(async () => {
    try {
      const resp = await fetch('/health?_t=' + Date.now(), { cache: 'no-store' });
      const online = resp.ok;
      if (prevApiOnlineRef.current !== null) {
        if (!prevApiOnlineRef.current && online) {
          void playBackendStartedVoice(preferences.credoVoiceEnabled);
        } else if (prevApiOnlineRef.current && !online) {
          void playSystemOfflineVoice(preferences.credoVoiceEnabled);
        }
      }
      prevApiOnlineRef.current = online;
      setApiOnline(online);
    } catch {
      if (prevApiOnlineRef.current === true) {
        void playSystemOfflineVoice(preferences.credoVoiceEnabled);
      }
      prevApiOnlineRef.current = false;
      setApiOnline(false);
    }
  }, [preferences.credoVoiceEnabled]);

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, apiOnline === false ? 3000 : 25000);
    return () => clearInterval(interval);
  }, [checkHealth, apiOnline]);

  // Clear only notices about the API being unreachable once health recovers. Pipeline
  // tool failures (FFmpeg, yt-dlp, Ollama) must stay visible so the user can act on them.
  useEffect(() => {
    if (!errorMsg) return;
    if (apiOnline === true) {
      const lower = errorMsg.toLowerCase();
      if (
        lower.includes('backend') ||
        lower.includes('api service') ||
        lower.includes('failed to initiate') ||
        lower.includes('failed to submit') ||
        lower.includes('failed to fetch')
      ) {
        setErrorMsg(null);
      }
    }
  }, [apiOnline, errorMsg]);

  // Open engine setup on a first visit, or once per session when the configured
  // engine is unusable (backend down, or Ollama stopped / missing the chosen model).
  useEffect(() => {
    if (engineCheckedRef.current || isOnboardingOpen) return;

    if (!localStorage.getItem(ONBOARDING_SEEN_KEY)) {
      engineCheckedRef.current = true;
      setIsOnboardingOpen(true);
      return;
    }

    if (apiOnline !== true || llmConfig.provider !== 'ollama') return;

    engineCheckedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const query = encodeURIComponent(llmConfig.base_url || DEFAULT_OLLAMA_URL);
        const resp = await fetch(`/api/v1/settings/ollama/status?base_url=${query}`, {
          cache: 'no-store',
        });
        const status = await resp.json();
        if (cancelled) return;
        if (isEngineBroken(llmConfig.provider, llmConfig.model, status)) {
          setIsOnboardingOpen(true);
          return;
        }
        if (
          status?.running &&
          (status.models?.length ?? 0) > 0 &&
          !isAutoModel(llmConfig.model) &&
          !isModelInstalled(llmConfig.model || '', status.models)
        ) {
          saveLLMConfig({ ...llmConfig, model: AUTO_OLLAMA_MODEL });
        }
      } catch {
        // /health already answered, so a failed probe here is not worth interrupting for.
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    apiOnline,
    llmConfig.provider,
    llmConfig.model,
    llmConfig.base_url,
    isOnboardingOpen,
    saveLLMConfig,
  ]);

  const handleOnboardingComplete = () => {
    localStorage.setItem(ONBOARDING_SEEN_KEY, new Date().toISOString());
    setIsOnboardingOpen(false);
    setShellToken((prev) => prev + 1);
  };

  const fetchReports = async (autoLoadLatest = false) => {
    setIsLoadingReports(true);
    try {
      const resp = await fetch(`/api/v1/reports?_t=${Date.now()}`, { cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        const list: ReportSummary[] = data.reports || [];
        setReports(list);
        if (autoLoadLatest && list.length > 0) {
          handleSelectReport(list[0].video_id, true);
        }
      }
    } catch (_e) {
      console.warn('Failed to load past reports:', _e);
    } finally {
      setIsLoadingReports(false);
    }
  };

  useEffect(() => {
    fetchReports(false);
  }, []);

  const handleClearHistory = async () => {
    try {
      const resp = await fetch('/api/v1/reports', { method: 'DELETE', cache: 'no-store' });
      await fetch('/api/v1/cache', { method: 'DELETE', cache: 'no-store' });
      if (resp.ok) {
        setReports([]);
        handleReset();
        await fetchReports(false);
      }
    } catch (_e) {
      console.warn('Failed to clear reports from disk:', _e);
    }
  };

  const handleDeleteSingleReport = async (videoId: string) => {
    try {
      const resp = await fetch(`/api/v1/reports/${videoId}`, { method: 'DELETE', cache: 'no-store' });
      if (resp.ok) {
        if (scorecard?.video_id === videoId) {
          handleReset();
        }
        await fetchReports(false);
      }
    } catch (_e) {
      console.warn(`Failed to delete report ${videoId}:`, _e);
    }
  };

  const selectTab = (next: ActiveTab) => {
    if (next === activeTab) return;
    const from = TAB_ORDER.indexOf(activeTab);
    const to = TAB_ORDER.indexOf(next);
    setTabDirection(to > from ? 'forward' : 'back');
    setActiveTab(next);
  };

  const openSearch = useCallback(() => {
    if (reports.length > 0) {
      setIsHistoryOpen(true);
      setSearchToken((prev) => prev + 1);
      return;
    }

    window.scrollTo({ top: 0, behavior: 'smooth' });
    const input = document.querySelector('input[type="text"]') as HTMLInputElement;
    input?.focus();
  }, [reports.length]);

  useEffect(() => {
    if (!preferences.shortcutsEnabled) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        document.activeElement?.tagName === 'INPUT' ||
        document.activeElement?.tagName === 'TEXTAREA'
      ) {
        if (e.key === 'Escape') {
          (document.activeElement as HTMLElement).blur();
        }
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        openSearch();
      } else if (e.key.toLowerCase() === 'd') {
        e.preventDefault();
        toggleDeveloperMode();
      } else if (e.key.toLowerCase() === 'h') {
        e.preventDefault();
        setIsHistoryOpen((prev) => !prev);
      } else if (e.key.toLowerCase() === 'r') {
        e.preventDefault();
        handleReset();
      } else if (e.key === 'Escape') {
        setIsSettingsOpen(false);
        setIsHistoryOpen(false);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [preferences.shortcutsEnabled, toggleDeveloperMode, openSearch]);

  useEffect(() => {
    const savedJobId = sessionStorage.getItem('credo_active_job_id');
    const savedUrl = sessionStorage.getItem('credo_active_url');
    if (!savedJobId) return;

    fetch(`/api/v1/jobs/${savedJobId}?_t=${Date.now()}`, { cache: 'no-store' })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data) {
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          return;
        }
        if (data.status === 'running' || data.status === 'queued') {
          const savedStartedAt = sessionStorage.getItem('credo_scan_started_at');
          if (savedStartedAt) {
            setScanStartedAt(Number(savedStartedAt));
          } else {
            const now = Date.now();
            setScanStartedAt(now);
            sessionStorage.setItem('credo_scan_started_at', String(now));
          }
          setActiveJobId(savedJobId);
          setActiveScanUrl(savedUrl || data.source_url || '');
          setActiveUrl(savedUrl || data.source_url || '');
          setMode('analyzing');
          if (data.progress) setProgress(data.progress);
          subscribeToJobStream(savedJobId);
        } else if (data.status === 'completed' && data.scorecard) {
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          setActiveUrl(savedUrl || data.source_url || '');
          presentReport(data.scorecard);
        } else {
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
        }
      })
      .catch(() => {
        sessionStorage.removeItem('credo_active_job_id');
        sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
      });
  }, []);

  const subscribeToJobStream = (jobId: string) => {
    stopPolling();
    streamRef.current?.close();
    jobIdRef.current = jobId;
    setActiveJobId(jobId);
    sessionStorage.setItem('credo_active_job_id', jobId);

    const eventSource = new EventSource(`/api/v1/jobs/${jobId}/stream`);
    streamRef.current = eventSource;

    eventSource.addEventListener('status', (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data);
        if (data.source_url) {
          setActiveScanUrl((prev) => prev || data.source_url);
          setActiveUrl((prev) => prev || data.source_url);
        }
        if (data.progress) setProgress(data.progress);
        if (data.status === 'completed' && data.scorecard) {
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          presentReport(data.scorecard);
          fetchReports();
          eventSource.close();
          streamRef.current = null;
          jobIdRef.current = null;
        } else if (data.status === 'failed') {
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          setErrorMsg(data.error || 'Verification job failed.');
          void playScanFailedVoice(preferences.credoVoiceEnabled);
          eventSource.close();
          streamRef.current = null;
          jobIdRef.current = null;
          setMode('idle');
        }
      } catch (err) {
        console.error('Error parsing SSE status:', err);
      }
    });

    eventSource.addEventListener('progress', (e: MessageEvent) => {
      try {
        setProgress(JSON.parse(e.data));
      } catch (err) {
        console.error('Error parsing SSE progress:', err);
      }
    });

    eventSource.addEventListener('complete', (e: MessageEvent) => {
      try {
        stopPolling();
        setActiveJobId(null);
        sessionStorage.removeItem('credo_active_job_id');
        sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
        presentReport(JSON.parse(e.data));
        fetchReports();
        eventSource.close();
        streamRef.current = null;
        jobIdRef.current = null;
      } catch (err) {
        console.error('Error parsing SSE complete payload:', err);
      }
    });

    eventSource.addEventListener('cancel', () => {
      stopPolling();
      setActiveJobId(null);
      sessionStorage.removeItem('credo_active_job_id');
      sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
      eventSource.close();
      streamRef.current = null;
      jobIdRef.current = null;
      setMode('idle');
    });

    eventSource.addEventListener('error', (e: any) => {
      try {
        if (e.data) {
          const data = JSON.parse(e.data);
          stopPolling();
          setActiveJobId(null);
          sessionStorage.removeItem('credo_active_job_id');
          sessionStorage.removeItem('credo_active_url');
          sessionStorage.removeItem('credo_scan_started_at');
          setScanStartedAt(null);
          setErrorMsg(data.message || 'Verification job failed.');
          void playScanFailedVoice(preferences.credoVoiceEnabled);
          eventSource.close();
          streamRef.current = null;
          jobIdRef.current = null;
          setMode('idle');
          return;
        }
      } catch (err) {
        console.warn('SSE parse error:', err);
      }
      console.warn('SSE connection interrupted; switching to polling fallback...');
      startJobPolling(jobId);
    });
  };

  const supersedeInFlightJob = () => {
    const inFlightJob = jobIdRef.current;
    if (!inFlightJob) return;
    streamRef.current?.close();
    streamRef.current = null;
    jobIdRef.current = null;
    setActiveJobId(null);
    fetch(`/api/v1/jobs/${inFlightJob}?reason=superseded`, { method: 'DELETE' }).catch(() => {});
  };

  const handleAnalyzeUrl = async (url: string) => {
    supersedeInFlightJob();
    setErrorMsg(null);
    setActiveUrl(url);
    setActiveScanUrl(url);
    const now = Date.now();
    setScanStartedAt(now);
    sessionStorage.setItem('credo_scan_started_at', String(now));
    sessionStorage.setItem('credo_active_url', url);
    setMode('analyzing');
    void playScanStartVoice(preferences.credoVoiceEnabled);
    setProgress({
      level: 0,
      stage: 'queued',
      message: 'Submitting verification job to Credo engine...',
      percent: 10,
    });

    try {
      const resp = await fetch('/api/v1/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_url: url,
          llm_config: llmConfig,
        }),
      });

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || 'Failed to submit verification job.');
      }

      const data = await resp.json();
      setActiveJobId(data.job_id);
      subscribeToJobStream(data.job_id);
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to initiate video verification.');
      setMode('idle');
    }
  };

  const handleUploadFile = async (file: File) => {
    supersedeInFlightJob();
    setErrorMsg(null);
    setActiveUrl(file.name);
    setActiveScanUrl(file.name);
    const now = Date.now();
    setScanStartedAt(now);
    sessionStorage.setItem('credo_scan_started_at', String(now));
    sessionStorage.setItem('credo_active_url', file.name);
    setMode('analyzing');
    void playScanStartVoice(preferences.credoVoiceEnabled);
    setProgress({
      level: 0,
      stage: 'uploading',
      message: `Uploading ${file.name} to Content Lake...`,
      percent: 15,
    });

    const formData = new FormData();
    formData.append('file', file);

    try {
      const resp = await fetch('/api/v1/upload?auto_verify=true', {
        method: 'POST',
        body: formData,
      });

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || 'File upload failed.');
      }

      const data = await resp.json();
      if (data.job_id) {
        setActiveJobId(data.job_id);
        subscribeToJobStream(data.job_id);
      } else {
        throw new Error('Upload succeeded but no verification job was returned.');
      }
    } catch (e: any) {
      setErrorMsg(e?.message || 'File upload failed.');
      setMode('idle');
    }
  };



  const openSettings = (tab: SettingsTab) => {
    setSettingsTab(tab);
    setIsSettingsOpen(true);
  };

  const handleNavSelect = (item: NavItem) => {
    if (item === 'engine') {
      setIsHistoryOpen(false);
      setIsOnboardingOpen(false);
      if (isSettingsOpen && settingsTab === 'engine') {
        setIsSettingsOpen(false);
      } else {
        openSettings('engine');
      }
      return;
    }

    if (item === 'settings') {
      setIsHistoryOpen(false);
      setIsOnboardingOpen(false);
      if (isSettingsOpen && settingsTab !== 'engine') {
        setIsSettingsOpen(false);
      } else {
        openSettings('general');
      }
      return;
    }

    if (item === 'history') {
      setIsSettingsOpen(false);
      setIsOnboardingOpen(false);
      setIsHistoryOpen((prev) => !prev);
      return;
    }

    setIsSettingsOpen(false);
    setIsHistoryOpen(false);
    setIsOnboardingOpen(false);
    selectTab(item);
  };

  const handleRestoreScan = () => {
    setIsSettingsOpen(false);
    setIsHistoryOpen(false);
    setIsOnboardingOpen(false);
    selectTab('verify');
    if (activeScanUrl) setActiveUrl(activeScanUrl);
    setMode('analyzing');
  };

  const handleNewScan = () => {
    setIsSettingsOpen(false);
    setIsHistoryOpen(false);
    setIsOnboardingOpen(false);
    selectTab('verify');
    handleReset();
  };

  return (
    <div className="min-h-screen w-full flex bg-[var(--bg-app)] text-[var(--text-primary)] transition-colors duration-200 font-sans antialiased overflow-x-hidden">
      <DockNav
        activeItem={activeNav}
        onSelectItem={handleNavSelect}
        onNewScan={handleNewScan}
        onOpenEngine={() => {
          setIsHistoryOpen(false);
          setIsOnboardingOpen(false);
          if (isSettingsOpen && settingsTab === 'engine') {
            setIsSettingsOpen(false);
          } else {
            openSettings('engine');
          }
        }}
        historyCount={reports.length}
        apiOnline={apiOnline}
      />

      <div
        key={shellToken}
        className="flex-1 flex flex-col min-w-0 min-h-screen pl-20 sm:pl-28 animate-view-in"
      >
        <TopBar
          activeTab={activeTab}
          onSelectTab={selectTab}
          onOpenSearch={openSearch}
          developerMode={preferences.developerMode}
          onToggleDeveloperMode={toggleDeveloperMode}
          theme={theme}
          onSelectTheme={setTheme}
          isRunning={mode === 'analyzing'}
          runningProgress={progress.percent}
          showLogo={activeTab !== 'verify' || mode !== 'idle'}
          title={preferences.developerMode ? 'FORENSIC AUDIT' : 'VERIFICATION'}
        />

        <main className="flex-1 px-6 sm:px-12 py-6 sm:py-8 max-w-[1500px] w-full mx-auto flex flex-col gap-8">
          {activeTab === 'verify' && mode === 'analyzing' && (
            <Subheader
              title="VERIFICATION"
              devTitle="FORENSIC AUDIT"
              onRefresh={handleReset}
              developerMode={preferences.developerMode}
            />
          )}

          <div
            key={activeTab}
            className={`flex-1 flex flex-col gap-8 ${
              tabDirection === 'forward' ? 'animate-view-forward' : 'animate-view-back'
            }`}
          >
            <ErrorBoundary key={activeTab} fallbackTitle="View encountered an unexpected error">
          {activeTab === 'monitoring' && (
            <MonitoringView
              onClearHistory={handleClearHistory}
              onOpenToolsSettings={() => {
                setSettingsTab('tools');
                setIsSettingsOpen(true);
              }}
            />
          )}

          {activeTab === 'support' && (
            <InsightsView />
          )}

          {activeTab === 'verify' && (
            <>
              {mode !== 'idle' && errorMsg && (
                <div className="w-full max-w-2xl mx-auto p-4 rounded-3xl bg-[var(--accent-danger-bg)] text-[var(--text-primary)] flex items-start gap-3.5 shadow-lg animate-fade-in mb-2">
                  <AlertCircle className="w-5 h-5 text-[var(--accent-danger)] shrink-0 mt-0.5" />
                  <div className="flex-1 text-xs">
                    <span className="font-semibold block text-sm mb-0.5 text-[var(--accent-danger)]">Verification Notice</span>
                    <p className="leading-relaxed text-[var(--text-secondary)]">{errorMsg}</p>
                  </div>
                  <button
                    onClick={() => setErrorMsg(null)}
                    className="text-xs font-semibold px-3 py-1.5 rounded-full bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer shrink-0 shadow-sm"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              <>
                  {mode === 'idle' && (
                    <div key={mode} className="flex-1 flex flex-col items-center justify-center animate-view-in gap-6 w-full max-w-4xl mx-auto py-8">
                      <div className="flex flex-col items-center justify-center animate-fade-in select-none mb-3">
                        <CredoLogo size="xl" />
                      </div>

                      <OmniInput
                        onAnalyzeUrl={handleAnalyzeUrl}
                        onUploadFile={handleUploadFile}
                        isAnalyzing={false}
                        autoAnalyzeOnPaste={preferences.autoAnalyzeOnPaste}
                      />

                      {errorMsg && (
                        <div className="w-full max-w-2xl p-4 rounded-3xl bg-[var(--accent-danger-bg)] text-[var(--text-primary)] flex items-start gap-3.5 shadow-lg animate-fade-in">
                          <AlertCircle className="w-5 h-5 text-[var(--accent-danger)] shrink-0 mt-0.5" />
                          <div className="flex-1 text-xs">
                            <span className="font-semibold block text-sm mb-0.5 text-[var(--accent-danger)]">Verification Notice</span>
                            <p className="leading-relaxed text-[var(--text-secondary)]">{errorMsg}</p>
                          </div>
                          <button
                            onClick={() => setErrorMsg(null)}
                            className="text-xs font-semibold px-3 py-1.5 rounded-full bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer shrink-0 shadow-sm"
                          >
                            Dismiss
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {mode === 'analyzing' && (
                    <div key={mode} className="w-full my-auto animate-view-in">
                      <PipelineTracker
                        sourceUrl={activeScanUrl || activeUrl}
                        progress={progress}
                        onCancel={handleCancelScan}
                        developerMode={preferences.developerMode}
                        startedAt={scanStartedAt ?? undefined}
                      />
                    </div>
                  )}

                  {mode === 'report' && scorecard && reportReveal && reportReveal !== 'report' && (
                    <div className="flex-1 flex items-center justify-center py-8">
                      <ReportReveal scorecard={scorecard} stage={reportReveal} />
                    </div>
                  )}

                  {mode === 'report' && scorecard && reportReveal === 'report' && (
                    <div key={mode} className="space-y-10 animate-view-in">
                      <div className="animate-fade-up">
                        <ScorecardHero
                          scorecard={scorecard}
                          onRerun={handleRerunReport}
                          developerMode={preferences.developerMode}
                        />
                      </div>

                      <div className="animate-fade-up stagger-1">
                        <ContentTranscript
                          scorecard={scorecard}
                          developerMode={preferences.developerMode}
                        />
                      </div>

                      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
                        <div className="lg:col-span-7 flex flex-col animate-card-in h-full">
                          <AuditTimelineCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>

                        <div className="lg:col-span-5 flex flex-col animate-card-in stagger-1 h-full">
                          <VisualRealismCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>

                        <div className="lg:col-span-5 flex flex-col animate-card-in stagger-2 h-full">
                          <AudioVoiceCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>

                        <div className="lg:col-span-7 flex flex-col animate-card-in stagger-3 h-full">
                          <CapsuleEqualizerCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>
                      </div>

                      {preferences.developerMode && (
                        <div className="space-y-10 pt-8 animate-fade-in">
                          <SectionHeading
                            icon={<Fingerprint />}
                            title="Inspectors & Attribution"
                            meta="DEEP FORENSIC ATTRIBUTION"
                            parent
                          />

                          <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-14 items-stretch">
                            <div className="lg:col-span-6 flex flex-col">
                              <ShapWaterfall attributions={scorecard.shap_attributions} />
                            </div>

                            <div className="lg:col-span-6 flex flex-col">
                              <EvidenceTrail evidence={scorecard.evidence_trail} />
                            </div>

                            <div className="lg:col-span-12 flex flex-col">
                              <ForensicInspectors scorecard={scorecard} />
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
              </>
            </>
          )}
            </ErrorBoundary>
          </div>
        </main>

        <footer className="mt-auto py-6 px-6 sm:px-12 text-center text-xs text-[var(--text-muted)] flex flex-col sm:flex-row items-center justify-between gap-3">
          <p>Credo Forensics Platform | Multimodal Media Credibility Verification</p>
          <div className="flex items-center gap-4 font-mono text-[11px]">
            <span>Hotkeys: Ctrl+K, D, H, R</span>
            {preferences.developerMode && (
              <button
                onClick={() => openSettings('logs')}
                title="Open the runtime error log in Settings"
                className="flex items-center gap-1.5 font-semibold text-[var(--accent-orange)] hover:underline cursor-pointer"
              >
                <AlertTriangle className="w-3.5 h-3.5" />
                <span>Error log</span>
              </button>
            )}
            <span className="text-[var(--accent-lime)] font-semibold">Engine Active</span>
          </div>
        </footer>
      </div>

      {Boolean(activeJobId) &&
        !isHistoryOpen &&
        !(mode === 'analyzing' && activeTab === 'verify' && !isSettingsOpen && !isOnboardingOpen) && (
        <ScanDock
          sourceUrl={activeScanUrl || activeUrl}
          progress={progress}
          developerMode={preferences.developerMode}
          onRestore={handleRestoreScan}
          onCancel={handleCancelScan}
        />
      )}

      {((updatesSummary && updatesSummary.count > 0 && !updatesDismissed) ||
        (batchProgress && (batchProgress.status === 'in_progress' || batchProgress.status === 'completed'))) &&
        !isOnboardingOpen &&
        !(isSettingsOpen && settingsTab === 'updates') && (
        <UpdateNotificationDock
          updatesCount={updatesSummary?.count || 0}
          items={updatesSummary?.items || []}
          batchProgress={batchProgress}
          isSettingsOpen={isSettingsOpen}
          isUpdatesTabActive={settingsTab === 'updates'}
          hasActiveScan={
            Boolean(activeJobId) &&
            !isHistoryOpen &&
            !(mode === 'analyzing' && activeTab === 'verify')
          }
          onOpenUpdates={() => {
            openSettings('updates');
          }}
          onDismiss={() => {
            setUpdatesDismissed(true);
            if (batchProgress?.status === 'completed') {
              setBatchProgress(null);
            }
          }}
        />
      )}

      {apiOnline === false && localStorage.getItem(ONBOARDING_SEEN_KEY) && (
        <CatastrophicOutageView
          reason="The Credo Python API service stopped responding or is unreachable on port 8000."
          errorCode="ERR_BACKEND_OFFLINE"
          errorType="backend_offline"
          ollamaBaseUrl={llmConfig.base_url}
          onOpenSettings={() => openSettings('general')}
          onRetry={checkHealth}
          onSuccess={checkHealth}
        />
      )}

      <OnboardingWizard
        isOpen={isOnboardingOpen}
        apiOnline={apiOnline}
        config={llmConfig}
        onSaveConfig={(newCfg) => saveLLMConfig(newCfg)}
        onComplete={handleOnboardingComplete}
      />

      <ErrorBoundary fallbackTitle="Settings Error">
        <SettingsModal
          isOpen={isSettingsOpen}
          openTab={settingsTab}
          onClose={() => setIsSettingsOpen(false)}
          config={llmConfig}
          onSaveConfig={(newCfg) => saveLLMConfig(newCfg)}
          theme={theme}
          onSelectTheme={setTheme}
          accent={accent}
          onSelectAccent={setAccent}
          preferences={preferences}
          onUpdatePreference={updatePreference}
          historyCount={reports.length}
          onClearHistory={handleClearHistory}
          onRunOnboarding={() => {
            setIsSettingsOpen(false);
            setIsOnboardingOpen(true);
          }}
          onOpenMonitoring={() => {
            setIsSettingsOpen(false);
            setActiveTab('monitoring');
          }}
          onBatchProgressChange={(bp) => {
            setBatchProgress(bp);
            if (bp && bp.status === 'in_progress') {
              setUpdatesDismissed(false);
            }
          }}
          onUpdatesSummaryChange={setUpdatesSummary}
        />
      </ErrorBoundary>

      <AuditDrawer
        isOpen={isHistoryOpen}
        onClose={() => setIsHistoryOpen(false)}
        reports={reports}
        isLoading={isLoadingReports}
        onSelectReport={handleSelectReport}
        onRerunReport={handleRerunReport}
        onDeleteReport={handleDeleteSingleReport}
        onClearHistory={handleClearHistory}
        focusSearchToken={searchToken}
        activeScan={
          activeJobId
            ? {
                sourceUrl: activeScanUrl || activeUrl || 'Current scan',
                progress,
                startedAt: scanStartedAt,
              }
            : null
        }
        onRestoreActiveScan={handleRestoreScan}
        onCancelActiveScan={handleCancelScan}
      />
    </div>
  );
}

export default App;
