import backendRestartedUrl from '../components/system/CredoVoice/Backend Restarted.mp3';
import backendStartedUrl from '../components/system/CredoVoice/Backend Started.mp3';
import initScanAudioUrl from '../components/system/CredoVoice/Initializing Scan.mp3';
import openingReportUrl from '../components/system/CredoVoice/Opening Report.mp3';
import recoveryModeUrl from '../components/system/CredoVoice/Recovery Mode.mp3';
import scanCompleteAudioUrl from '../components/system/CredoVoice/Scan Complete.mp3';
import scanFailedAudioUrl from '../components/system/CredoVoice/Scan Failed.mp3';
import settingsSavedUrl from '../components/system/CredoVoice/Settings Saved.mp3';
import systemOfflineUrl from '../components/system/CredoVoice/System Offline.mp3';
import updateAvailableAudioUrl from '../components/system/CredoVoice/Update Available.mp3';
import updateDownloadUrl from '../components/system/CredoVoice/Update Download.mp3';
import welcomeSetupUrl from '../components/system/CredoVoice/Welcome Setup.mp3';

export type VoiceCue =
  | 'scan_start'
  | 'scan_complete'
  | 'scan_failed'
  | 'report_open'
  | 'backend_started'
  | 'backend_restarted'
  | 'system_offline'
  | 'recovery_mode'
  | 'settings_saved'
  | 'update_available'
  | 'update_download'
  | 'welcome_setup';

const CUE_URL_MAP: Record<VoiceCue, string> = {
  scan_start: initScanAudioUrl,
  scan_complete: scanCompleteAudioUrl,
  scan_failed: scanFailedAudioUrl,
  report_open: openingReportUrl,
  backend_started: backendStartedUrl,
  backend_restarted: backendRestartedUrl,
  system_offline: systemOfflineUrl,
  recovery_mode: recoveryModeUrl,
  settings_saved: settingsSavedUrl,
  update_available: updateAvailableAudioUrl,
  update_download: updateDownloadUrl,
  welcome_setup: welcomeSetupUrl,
};

export interface VoiceCueMeta {
  id: VoiceCue;
  title: string;
  category: 'Forensics & Scans' | 'Engine & Telemetry' | 'Platform & Maintenance';
  filename: string;
  trigger: string;
}

export const ALL_VOICE_CUES: VoiceCueMeta[] = [
  {
    id: 'scan_start',
    title: 'Initializing Scan',
    category: 'Forensics & Scans',
    filename: 'Initializing Scan.mp3',
    trigger: 'Fires when video URL or uploaded media analysis starts.',
  },
  {
    id: 'scan_complete',
    title: 'Scan Complete',
    category: 'Forensics & Scans',
    filename: 'Scan Complete.mp3',
    trigger: 'Fires when multimodal forensics, models, and scoring conclude.',
  },
  {
    id: 'scan_failed',
    title: 'Scan Failed',
    category: 'Forensics & Scans',
    filename: 'Scan Failed.mp3',
    trigger: 'Fires when verification scan encounters an error or engine failure.',
  },
  {
    id: 'report_open',
    title: 'Opening Report',
    category: 'Forensics & Scans',
    filename: 'Opening Report.mp3',
    trigger: 'Fires when opening an audit report from history or direct link.',
  },
  {
    id: 'backend_started',
    title: 'Backend Started',
    category: 'Engine & Telemetry',
    filename: 'Backend Started.mp3',
    trigger: 'Fires when engine server boots and health check succeeds.',
  },
  {
    id: 'backend_restarted',
    title: 'Backend Restarted',
    category: 'Engine & Telemetry',
    filename: 'Backend Restarted.mp3',
    trigger: 'Fires when engine recovery terminates and restarts the Python daemon.',
  },
  {
    id: 'system_offline',
    title: 'System Offline',
    category: 'Engine & Telemetry',
    filename: 'System Offline.mp3',
    trigger: 'Fires when heartbeat polling detects the engine is unresponsive.',
  },
  {
    id: 'recovery_mode',
    title: 'Recovery Mode',
    category: 'Engine & Telemetry',
    filename: 'Recovery Mode.mp3',
    trigger: 'Fires when catastrophic failure occurs and recovery panel mounts.',
  },
  {
    id: 'settings_saved',
    title: 'Settings Saved',
    category: 'Platform & Maintenance',
    filename: 'Settings Saved.mp3',
    trigger: 'Fires when engine defaults or imported configuration files are saved.',
  },
  {
    id: 'update_available',
    title: 'Update Available',
    category: 'Platform & Maintenance',
    filename: 'Update Available.mp3',
    trigger: 'Fires when one or more component or dependency updates are detected.',
  },
  {
    id: 'update_download',
    title: 'Update Download',
    category: 'Platform & Maintenance',
    filename: 'Update Download.mp3',
    trigger: 'Fires when a dependency or engine component starts updating.',
  },
  {
    id: 'welcome_setup',
    title: 'Welcome Setup',
    category: 'Platform & Maintenance',
    filename: 'Welcome Setup.mp3',
    trigger: 'Fires when launching first-time setup or onboarding wizard.',
  },
];

// Tracks active audio instance to prevent simultaneous overlapping voices
let activeAudio: HTMLAudioElement | null = null;
let currentOnEnd: (() => void) | null = null;

// Debounce timestamps to prevent voice spam from polling loops (e.g. offline status checks)
const lastPlayedAt: Partial<Record<VoiceCue, number>> = {};
const MIN_COOLDOWN_MS: Record<VoiceCue, number> = {
  scan_start: 1500,
  scan_complete: 1500,
  scan_failed: 2500,
  report_open: 1500,
  backend_started: 10000,
  backend_restarted: 5000,
  system_offline: 15000,
  recovery_mode: 10000,
  settings_saved: 800,
  update_available: 15000,
  update_download: 3000,
  welcome_setup: 8000,
};

/**
 * Checks if voice feedback is enabled globally in local storage.
 */
export function isVoiceEnabled(): boolean {
  try {
    const raw = localStorage.getItem('credo_preferences');
    if (raw) {
      const parsed = JSON.parse(raw);
      if (typeof parsed.credoVoiceEnabled === 'boolean') {
        return parsed.credoVoiceEnabled;
      }
    }
  } catch {
  }
  return true;
}

/**
 * Checks if an individual voice cue is enabled.
 */
export function isCueEnabled(cue: VoiceCue): boolean {
  try {
    const raw = localStorage.getItem('credo_preferences');
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed.credoVoiceEnabled === false) return false;
      if (Array.isArray(parsed.credoVoiceMutedCues) && parsed.credoVoiceMutedCues.includes(cue)) {
        return false;
      }
      return true;
    }
  } catch {
  }
  return true;
}

/**
 * Safely plays a CredoVoice audio cue, managing concurrency, cooldowns, and browser autoplay restrictions.
 */
export function playVoiceCue(cue: VoiceCue, force = false, onEnd?: () => void): Promise<void> {
  if (!force && !isCueEnabled(cue)) {
    onEnd?.();
    return Promise.resolve();
  }

  const now = Date.now();
  const cooldown = MIN_COOLDOWN_MS[cue] || 2000;
  const lastTime = lastPlayedAt[cue] || 0;

  if (!force && now - lastTime < cooldown) {
    onEnd?.();
    return Promise.resolve();
  }

  const src = CUE_URL_MAP[cue];
  if (!src) {
    onEnd?.();
    return Promise.resolve();
  }

  try {
    // Stop any currently playing audio so voices don't overlap
    if (activeAudio) {
      activeAudio.pause();
      activeAudio.currentTime = 0;
      activeAudio = null;
    }
    if (currentOnEnd) {
      currentOnEnd();
      currentOnEnd = null;
    }

    const audio = new Audio(src);
    audio.volume = 0.85;
    activeAudio = audio;
    currentOnEnd = onEnd || null;
    lastPlayedAt[cue] = now;

    const cleanup = () => {
      if (activeAudio === audio) {
        activeAudio = null;
      }
      if (currentOnEnd === onEnd) {
        currentOnEnd = null;
      }
      onEnd?.();
    };

    audio.onended = cleanup;
    audio.onerror = cleanup;

    return audio.play().catch((err: unknown) => {
      // Browser autoplay restriction before user gesture - handled gracefully
      console.debug(`CredoVoice [${cue}] deferred:`, err);
      cleanup();
    });
  } catch (err) {
    console.debug(`CredoVoice [${cue}] error:`, err);
    onEnd?.();
    return Promise.resolve();
  }
}

export function playScanStartVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('scan_start'))) return Promise.resolve();
  return playVoiceCue('scan_start', false);
}

export function playScanCompleteVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('scan_complete'))) return Promise.resolve();
  return playVoiceCue('scan_complete', false);
}

export function playScanFailedVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('scan_failed'))) return Promise.resolve();
  return playVoiceCue('scan_failed', false);
}

export function playReportOpenVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('report_open'))) return Promise.resolve();
  return playVoiceCue('report_open', false);
}

export function playBackendStartedVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('backend_started'))) return Promise.resolve();
  return playVoiceCue('backend_started', false);
}

export function playBackendRestartedVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('backend_restarted'))) return Promise.resolve();
  return playVoiceCue('backend_restarted', false);
}

export function playSystemOfflineVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('system_offline'))) return Promise.resolve();
  return playVoiceCue('system_offline', false);
}

export function playRecoveryModeVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('recovery_mode'))) return Promise.resolve();
  return playVoiceCue('recovery_mode', false);
}

export function playSettingsSavedVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('settings_saved'))) return Promise.resolve();
  return playVoiceCue('settings_saved', false);
}

export function playUpdateAvailableVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('update_available'))) return Promise.resolve();
  return playVoiceCue('update_available', false);
}

export function playUpdateDownloadVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('update_download'))) return Promise.resolve();
  return playVoiceCue('update_download', false);
}

export function playWelcomeSetupVoice(enabled?: boolean): Promise<void> {
  if (enabled === false || (enabled === undefined && !isCueEnabled('welcome_setup'))) return Promise.resolve();
  return playVoiceCue('welcome_setup', false);
}

/**
 * Preview button tester that overrides mute for instant feedback in Settings.
 */
export function testCredoVoice(cue: VoiceCue, onEnd?: () => void): Promise<void> {
  return playVoiceCue(cue, true, onEnd);
}
