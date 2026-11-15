import { useState, useEffect } from 'react';
import type { VoiceCue } from '../utils/credoVoice';

export interface UserPreferences {
  developerMode: boolean;
  autoAnalyzeOnPaste: boolean;
  credoVoiceEnabled: boolean;
  credoVoiceMutedCues?: VoiceCue[];
  density: 'comfortable' | 'compact';
  analysisDepth: 'deep' | 'fast';
  shortcutsEnabled: boolean;
  autoExportReport: boolean;
}

const DEFAULT_PREFERENCES: UserPreferences = {
  developerMode: false,
  autoAnalyzeOnPaste: true,
  credoVoiceEnabled: true,
  credoVoiceMutedCues: [],
  density: 'comfortable',
  analysisDepth: 'deep',
  shortcutsEnabled: true,
  autoExportReport: false,
};

export function usePreferences() {
  const [preferences, setPreferences] = useState<UserPreferences>(() => {
    try {
      const saved = localStorage.getItem('credo_preferences');
      if (saved) {
        return { ...DEFAULT_PREFERENCES, ...JSON.parse(saved) };
      }
    } catch (e) {
      console.warn('Failed to parse saved preferences:', e);
    }
    return DEFAULT_PREFERENCES;
  });

  useEffect(() => {
    try {
      localStorage.setItem('credo_preferences', JSON.stringify(preferences));
    } catch (e) {
      console.warn('Failed to save preferences:', e);
    }
  }, [preferences]);

  const updatePreference = <K extends keyof UserPreferences>(
    key: K,
    value: UserPreferences[K]
  ) => {
    setPreferences((prev) => ({ ...prev, [key]: value }));
  };

  const toggleDeveloperMode = () => {
    setPreferences((prev) => ({ ...prev, developerMode: !prev.developerMode }));
  };

  return { preferences, updatePreference, toggleDeveloperMode };
}
