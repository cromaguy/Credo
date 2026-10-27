import { useState, useEffect, useRef } from 'react';
import { AlertCircle, Fingerprint } from 'lucide-react';
import { DockNav, type NavView } from './components/layout/DockNav';
import { TopBar, type ActiveTab } from './components/layout/TopBar';
import { Subheader } from './components/layout/Subheader';
import { OmniInput } from './components/input/OmniInput';
import { PipelineTracker } from './components/pipeline/PipelineTracker';
import { ScorecardHero } from './components/scorecard/ScorecardHero';
import { VisualRealismCard } from './components/bento/VisualRealismCard';
import { AudioVoiceCard } from './components/bento/AudioVoiceCard';
import { CapsuleEqualizerCard } from './components/bento/CapsuleEqualizerCard';
import { AuditTimelineCard } from './components/bento/AuditTimelineCard';
import { ShapWaterfall } from './components/scorecard/ShapWaterfall';
import { EvidenceTrail } from './components/scorecard/EvidenceTrail';
import { ForensicInspectors } from './components/inspectors/ForensicInspectors';
import { SettingsModal } from './components/settings/SettingsModal';
import { OnboardingWizard } from './components/onboarding/OnboardingWizard';
import { AuditDrawer } from './components/history/AuditDrawer';
import { MonitoringView } from './components/views/MonitoringView';
import { InsightsView } from './components/views/InsightsView';
import { useTheme } from './hooks/useTheme';
import { usePreferences } from './hooks/usePreferences';
import { useLLMSettings } from './hooks/useLLMSettings';
import { DEFAULT_OLLAMA_URL, isEngineBroken } from './utils/ollama';
import type { JobProgress, ReportSummary, TrustScoreCard } from './types/credo';

/** Marks that first-run engine setup has been shown at least once. */
const ONBOARDING_SEEN_KEY = 'credo_onboarding_complete_v1';

export function App() {
  const { theme, setTheme } = useTheme();
  const { preferences, updatePreference, toggleDeveloperMode } = usePreferences();
  const { config: llmConfig, saveConfig: saveLLMConfig } = useLLMSettings();

  const [mode, setMode] = useState<'idle' | 'analyzing' | 'report'>('idle');
  const [activeTab, setActiveTab] = useState<ActiveTab>('verify');
  const [activeNavView, setActiveNavView] = useState<NavView>('dashboard');
  const [activeUrl, setActiveUrl] = useState('');
  const [platformFilter, setPlatformFilter] = useState('all');
  const [dateRange, setDateRange] = useState('now');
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
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [isOnboardingOpen, setIsOnboardingOpen] = useState(false);
  const [reports, setReports] = useState<ReportSummary[]>([]);
  // Guards the breakage probe so a dead engine opens setup at most once per session.
  const engineCheckedRef = useRef(false);

  const handleReset = () => {
    setMode('idle');
    setScorecard(null);
    setActiveUrl('');
    setErrorMsg(null);
  };

  const handleSelectReport = async (videoId: string) => {
    setErrorMsg(null);
    try {
      const resp = await fetch(`/api/v1/reports/${videoId}?_t=${Date.now()}`, { cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        setScorecard(data);
        setActiveUrl(data.source_url || '');
        setMode('report');
      } else {
        setErrorMsg(`Failed to retrieve audit report for '${videoId}'.`);
      }
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to load report.');
    }
  };

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const resp = await fetch('/health?_t=' + Date.now(), { cache: 'no-store' });
        setApiOnline(resp.ok);
      } catch {
        setApiOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 25000);
    return () => clearInterval(interval);
  }, []);

  // Open engine setup on a first visit, or once per session when the configured
  // engine is unusable (backend down, or Ollama stopped / missing the chosen model).
  useEffect(() => {
    if (engineCheckedRef.current || isOnboardingOpen) return;

    if (!localStorage.getItem(ONBOARDING_SEEN_KEY)) {
      engineCheckedRef.current = true;
      setIsOnboardingOpen(true);
      return;
    }

    if (apiOnline === false) {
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
        if (!cancelled && isEngineBroken(llmConfig.provider, llmConfig.model, status)) {
          setIsOnboardingOpen(true);
        }
      } catch {
        // /health already answered, so a failed probe here is not worth interrupting for.
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [apiOnline, llmConfig.provider, llmConfig.model, llmConfig.base_url, isOnboardingOpen]);

  const handleOnboardingComplete = () => {
    localStorage.setItem(ONBOARDING_SEEN_KEY, new Date().toISOString());
    setIsOnboardingOpen(false);
  };

  const fetchReports = async (autoLoadLatest = false) => {
    try {
      const resp = await fetch(`/api/v1/reports?_t=${Date.now()}`, { cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        const list: ReportSummary[] = data.reports || [];
        setReports(list);
        if (autoLoadLatest && list.length > 0) {
          handleSelectReport(list[0].video_id);
        }
      }
    } catch (_e) {
      console.warn('Failed to load past reports:', _e);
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
        window.scrollTo({ top: 0, behavior: 'smooth' });
        const input = document.querySelector('input[type="text"]') as HTMLInputElement;
        input?.focus();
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
  }, [preferences.shortcutsEnabled, toggleDeveloperMode]);

  const subscribeToJobStream = (jobId: string) => {
    const eventSource = new EventSource(`/api/v1/jobs/${jobId}/stream`);

    eventSource.addEventListener('status', (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data);
        if (data.progress) setProgress(data.progress);
        if (data.status === 'completed' && data.scorecard) {
          setScorecard(data.scorecard);
          setMode('report');
          fetchReports();
          eventSource.close();
        }
      } catch (err) {
        console.error('Error parsing SSE status:', err);
      }
    });

    eventSource.addEventListener('progress', (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data);
        setProgress(data);
      } catch (err) {
        console.error('Error parsing SSE progress:', err);
      }
    });

    eventSource.addEventListener('complete', (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data);
        setScorecard(data);
        setMode('report');
        fetchReports();
        eventSource.close();
      } catch (err) {
        console.error('Error parsing SSE complete payload:', err);
      }
    });

    eventSource.addEventListener('error', (e: any) => {
      try {
        if (e.data) {
          const data = JSON.parse(e.data);
          setErrorMsg(data.message || 'Verification job failed.');
        } else {
          console.warn('SSE stream closed');
        }
      } catch (err) {
        console.warn('SSE parse error:', err);
      }
      setMode('idle');
      eventSource.close();
    });
  };

  const handleAnalyzeUrl = async (url: string) => {
    setErrorMsg(null);
    setActiveUrl(url);
    setMode('analyzing');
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
      subscribeToJobStream(data.job_id);
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to initiate video verification.');
      setMode('idle');
    }
  };

  const handleUploadFile = async (file: File) => {
    setErrorMsg(null);
    setActiveUrl(file.name);
    setMode('analyzing');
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
        subscribeToJobStream(data.job_id);
      } else {
        throw new Error('Upload succeeded but no verification job was returned.');
      }
    } catch (e: any) {
      setErrorMsg(e?.message || 'File upload failed.');
      setMode('idle');
    }
  };



  const handleNavSelect = (view: NavView) => {
    setActiveNavView(view);
    if (view === 'settings') {
      setIsSettingsOpen(true);
    } else if (view === 'history') {
      setIsHistoryOpen(true);
    } else if (view === 'inspectors') {
      setActiveNavView('inspectors');
      if (mode !== 'report' && reports.length > 0) {
        handleSelectReport(reports[0].video_id);
      }
    } else if (view === 'dashboard') {
      setActiveNavView('dashboard');
    }
  };

  return (
    <div className="min-h-screen w-full flex bg-[var(--bg-app)] text-[var(--text-primary)] transition-colors duration-200 font-sans antialiased overflow-x-hidden">
      <DockNav
        activeView={activeNavView}
        onSelectView={handleNavSelect}
        onNewScan={handleReset}
        historyCount={reports.length}
        developerMode={preferences.developerMode}
      />

      <div className="flex-1 flex flex-col min-w-0 min-h-screen pl-20 sm:pl-28">
        <TopBar
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          onOpenSearch={() => {
            const input = document.querySelector('input[type="text"]') as HTMLInputElement;
            input?.focus();
          }}
          developerMode={preferences.developerMode}
          onToggleDeveloperMode={toggleDeveloperMode}
          theme={theme}
          onSelectTheme={setTheme}
          apiOnline={apiOnline}
          onOpenSettings={() => setIsSettingsOpen(true)}
          isRunning={mode === 'analyzing'}
          runningProgress={progress.percent}
        />

        <main className="flex-1 px-6 sm:px-12 py-6 sm:py-8 max-w-[1500px] w-full mx-auto space-y-8">
          <Subheader
            title={activeTab === 'monitoring' ? 'TELEMETRY' : activeTab === 'support' ? 'METHODOLOGY' : 'CHECK BOX'}
            onRefresh={handleReset}
            developerMode={preferences.developerMode}
            platformFilter={platformFilter}
            onSelectPlatformFilter={setPlatformFilter}
            dateRange={dateRange}
            onSelectDateRange={setDateRange}
          />

          {activeTab === 'monitoring' && (
            <MonitoringView onClearHistory={handleClearHistory} />
          )}

          {activeTab === 'support' && (
            <InsightsView />
          )}

          {activeTab === 'verify' && (
            <>
              {errorMsg && (
                <div className="w-full p-4 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-300 flex items-start gap-3 shadow-lg">
                  <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
                  <div className="flex-1 text-xs">
                    <span className="font-semibold block text-sm mb-0.5">Verification Notice</span>
                    <p className="leading-relaxed opacity-90">{errorMsg}</p>
                  </div>
                  <button
                    onClick={() => setErrorMsg(null)}
                    className="text-xs text-rose-400 hover:text-white px-2 py-1 rounded bg-rose-500/10 cursor-pointer"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {activeNavView === 'inspectors' ? (
                <div className="space-y-6 animate-in fade-in duration-300">
                  {scorecard ? (
                    <>
                      <ScorecardHero
                        scorecard={scorecard}
                        onReset={handleReset}
                        developerMode={true}
                      />

                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        <ShapWaterfall attributions={scorecard.shap_attributions} />
                        <EvidenceTrail evidence={scorecard.evidence_trail} />
                      </div>

                      <ForensicInspectors scorecard={scorecard} />
                    </>
                  ) : (
                    <div className="bento-card p-12 text-center space-y-4">
                      <Fingerprint className="w-12 h-12 text-[var(--accent-lime)] mx-auto stroke-[1.5]" />
                      <h3 className="text-lg font-bold font-display text-[var(--text-primary)]">
                        Forensic Inspectors Suite
                      </h3>
                      <p className="text-xs text-[var(--text-muted)] max-w-md mx-auto">
                        Inspect 2D Laplacian ELA, Mel-spectrogram frequency cutoffs, and SSIM temporal splice frames. Run a new verification from Dashboard or select a verified audit from history to begin.
                      </p>
                      {reports.length > 0 && (
                        <div className="pt-2">
                          <button
                            onClick={() => handleSelectReport(reports[0].video_id)}
                            className="px-5 py-2.5 rounded-full text-xs font-bold bg-accent-active cursor-pointer"
                          >
                            Inspect Latest Audit ({reports[0].video_id})
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : (
                <>
                  {mode === 'idle' && (
                    <div className="space-y-8 animate-in fade-in duration-300">
                      <OmniInput
                        onAnalyzeUrl={handleAnalyzeUrl}
                        onUploadFile={handleUploadFile}
                        isAnalyzing={false}
                        autoAnalyzeOnPaste={preferences.autoAnalyzeOnPaste}
                      />

                      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 sm:gap-6 pt-2">
                        <div className="lg:col-span-5 flex flex-col">
                          <AuditTimelineCard
                            scorecard={null}
                            developerMode={preferences.developerMode}
                          />
                        </div>

                        <div className="lg:col-span-7 space-y-5 sm:space-y-6 flex flex-col justify-between">
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 sm:gap-6">
                            <VisualRealismCard
                              scorecard={null}
                              developerMode={preferences.developerMode}
                            />
                            <AudioVoiceCard
                              scorecard={null}
                              developerMode={preferences.developerMode}
                            />
                          </div>

                          <CapsuleEqualizerCard
                            scorecard={null}
                            developerMode={preferences.developerMode}
                          />
                        </div>
                      </div>
                    </div>
                  )}

                  {mode === 'analyzing' && (
                    <div className="w-full my-auto animate-in fade-in duration-300">
                      <PipelineTracker
                        sourceUrl={activeUrl}
                        progress={progress}
                        developerMode={preferences.developerMode}
                      />
                    </div>
                  )}

                  {mode === 'report' && scorecard && (
                    <div className="space-y-6 animate-in fade-in duration-300">
                      <ScorecardHero
                        scorecard={scorecard}
                        onReset={handleReset}
                        developerMode={preferences.developerMode}
                      />

                      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 sm:gap-6">
                        <div className="lg:col-span-5 flex flex-col">
                          <AuditTimelineCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>

                        <div className="lg:col-span-7 space-y-5 sm:space-y-6 flex flex-col justify-between">
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 sm:gap-6">
                            <VisualRealismCard
                              scorecard={scorecard}
                              developerMode={preferences.developerMode}
                            />
                            <AudioVoiceCard
                              scorecard={scorecard}
                              developerMode={preferences.developerMode}
                            />
                          </div>
                          <CapsuleEqualizerCard
                            scorecard={scorecard}
                            developerMode={preferences.developerMode}
                          />
                        </div>
                      </div>

                      {preferences.developerMode && (
                        <div className="space-y-6 pt-6 border-t border-white/5 animate-in fade-in duration-300">
                          <div>
                            <h3 className="text-base font-bold font-display text-[var(--text-primary)]">
                              Deep Forensic Attribution & Inspectors
                            </h3>
                          </div>

                          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                            <ShapWaterfall attributions={scorecard.shap_attributions} />
                            <EvidenceTrail evidence={scorecard.evidence_trail} />
                          </div>

                          <ForensicInspectors scorecard={scorecard} />
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </main>

        <footer className="mt-auto py-6 px-6 sm:px-12 text-center text-xs text-[var(--text-muted)] flex flex-col sm:flex-row items-center justify-between gap-3 border-t border-[var(--border-subtle)]">
          <p>Credo Forensics Platform | Multimodal Media Credibility Verification</p>
          <div className="flex items-center gap-4 font-mono text-[11px]">
            <span>Hotkeys: Ctrl+K, D, H, R</span>
            <span className="text-[var(--accent-lime)] font-semibold">Engine Active</span>
          </div>
        </footer>
      </div>

      <OnboardingWizard
        isOpen={isOnboardingOpen}
        apiOnline={apiOnline}
        config={llmConfig}
        onSaveConfig={(newCfg) => saveLLMConfig(newCfg)}
        onComplete={handleOnboardingComplete}
      />

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        config={llmConfig}
        onSaveConfig={(newCfg) => saveLLMConfig(newCfg)}
        theme={theme}
        onSelectTheme={setTheme}
        preferences={preferences}
        onUpdatePreference={updatePreference}
        historyCount={reports.length}
        onClearHistory={handleClearHistory}
        onRunOnboarding={() => {
          setIsSettingsOpen(false);
          setIsOnboardingOpen(true);
        }}
      />

      <AuditDrawer
        isOpen={isHistoryOpen}
        onClose={() => setIsHistoryOpen(false)}
        reports={reports}
        onSelectReport={handleSelectReport}
        onDeleteReport={handleDeleteSingleReport}
        onClearHistory={handleClearHistory}
      />
    </div>
  );
}

export default App;
