import React, { useState } from 'react';
import { Volume2 } from 'lucide-react';
import type { UserPreferences } from '../../hooks/usePreferences';
import { ALL_VOICE_CUES, testCredoVoice, type VoiceCue } from '../../utils/credoVoice';

interface CredoVoicePanelProps {
  preferences: UserPreferences;
  onUpdatePreference: <K extends keyof UserPreferences>(
    key: K,
    value: UserPreferences[K]
  ) => void;
}

const ToggleSwitch: React.FC<{
  checked: boolean;
  onChange: (value: boolean) => void;
  disabled?: boolean;
}> = ({ checked, onChange, disabled }) => (
  <label
    className={`relative inline-flex items-center cursor-pointer ${
      disabled ? 'opacity-40 cursor-not-allowed' : ''
    }`}
  >
    <input
      type="checkbox"
      checked={checked}
      disabled={disabled}
      onChange={(e) => onChange(e.target.checked)}
      className="sr-only peer"
    />
    <div className="w-11 h-6 bg-[var(--bg-pill)] peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-[var(--accent-lime)]"></div>
  </label>
);

export const CredoVoicePanel: React.FC<CredoVoicePanelProps> = ({
  preferences,
  onUpdatePreference,
}) => {
  const [playingCue, setPlayingCue] = useState<VoiceCue | null>(null);

  const isMasterEnabled = preferences.credoVoiceEnabled;
  const mutedCues = preferences.credoVoiceMutedCues || [];
  const activeCount = isMasterEnabled
    ? ALL_VOICE_CUES.filter((c) => !mutedCues.includes(c.id)).length
    : 0;

  const handleToggleMaster = (enabled: boolean) => {
    onUpdatePreference('credoVoiceEnabled', enabled);
  };

  const handleToggleCue = (cueId: VoiceCue) => {
    const isCurrentlyMuted = mutedCues.includes(cueId);
    const nextMuted = isCurrentlyMuted
      ? mutedCues.filter((id) => id !== cueId)
      : [...mutedCues, cueId];
    onUpdatePreference('credoVoiceMutedCues', nextMuted);
  };

  const handleEnableAll = () => {
    onUpdatePreference('credoVoiceMutedCues', []);
  };

  const handleMuteAll = () => {
    onUpdatePreference(
      'credoVoiceMutedCues',
      ALL_VOICE_CUES.map((c) => c.id)
    );
  };

  const handlePlayTest = (cueId: VoiceCue) => {
    if (playingCue === cueId) {
      setPlayingCue(null);
      return;
    }

    setPlayingCue(cueId);
    void testCredoVoice(cueId, () => {
      setPlayingCue((curr) => (curr === cueId ? null : curr));
    });
  };

  const categories = [
    {
      title: 'Forensics & Scans',
      cues: ALL_VOICE_CUES.filter((c) => c.category === 'Forensics & Scans'),
    },
    {
      title: 'Engine & Telemetry',
      cues: ALL_VOICE_CUES.filter((c) => c.category === 'Engine & Telemetry'),
    },
    {
      title: 'Platform & Maintenance',
      cues: ALL_VOICE_CUES.filter((c) => c.category === 'Platform & Maintenance'),
    },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="p-5 rounded-2xl bg-[var(--bg-app)]">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <span className="flex items-center gap-2 text-sm font-bold text-[var(--text-primary)]">
              <Volume2 className="w-4 h-4 text-[var(--accent-lime)] stroke-[2.2]" />
              Credo Voice Audio Narration
              <span
                className={`text-[10px] font-mono px-2 py-0.5 rounded-full font-bold uppercase tracking-wider ${
                  isMasterEnabled
                    ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                    : 'bg-[var(--bg-pill)] text-[var(--text-muted)]'
                }`}
              >
                {isMasterEnabled ? `${activeCount} / 10 Active` : 'Muted'}
              </span>
            </span>
            <div className="text-xs text-[var(--text-muted)] mt-1 leading-snug">
              Spoken voice cues across pipeline scans, engine health, dependency updates, and platform recovery.
            </div>
          </div>
          <div className="shrink-0">
            <ToggleSwitch
              checked={isMasterEnabled}
              onChange={handleToggleMaster}
            />
          </div>
        </div>

        {isMasterEnabled && (
          <div className="flex items-center justify-between text-xs pt-3 mt-3">
            <span className="text-[11px] font-mono text-[var(--text-muted)]">
              Volume: 85% · Concurrency cancellation · Autoplay protected
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleEnableAll}
                disabled={mutedCues.length === 0}
                className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Enable All
              </button>
              <button
                type="button"
                onClick={handleMuteAll}
                disabled={mutedCues.length === ALL_VOICE_CUES.length}
                className="px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Mute All
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="space-y-6">
        {categories.map((cat) => (
          <div key={cat.title} className="space-y-3">
            <h4 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono">
              {cat.title}
            </h4>

            <div className="space-y-2.5">
              {cat.cues.map((cue) => {
                const isCueActive = isMasterEnabled && !mutedCues.includes(cue.id);
                const isPlaying = playingCue === cue.id;

                return (
                  <div
                    key={cue.id}
                    className="p-4 rounded-2xl bg-[var(--bg-app)]"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <span className="flex items-center gap-2 text-sm font-bold text-[var(--text-primary)]">
                          <Volume2
                            className={`w-4 h-4 stroke-[2.2] shrink-0 ${
                              isPlaying
                                ? 'text-[var(--accent-lime)] animate-pulse'
                                : isCueActive
                                  ? 'text-[var(--accent-lime)]'
                                  : 'text-[var(--text-muted)]'
                            }`}
                          />
                          <span>"{cue.title}"</span>
                          <span className="text-[10px] font-mono text-[var(--text-muted)] font-normal">
                            ({cue.filename})
                          </span>
                        </span>
                        <div className="text-xs text-[var(--text-muted)] mt-1 leading-snug">
                          {cue.trigger}
                        </div>
                      </div>

                      <div className="flex items-center gap-2.5 shrink-0 pt-0.5">
                        <button
                          type="button"
                          onClick={() => handlePlayTest(cue.id)}
                          className={`px-3 py-1 rounded-full text-xs font-semibold transition-colors cursor-pointer ${
                            isPlaying
                              ? 'bg-[var(--accent-lime)] text-black font-bold'
                              : 'bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-primary)]'
                          }`}
                        >
                          {isPlaying ? 'Playing…' : 'Test'}
                        </button>

                        <ToggleSwitch
                          checked={!mutedCues.includes(cue.id)}
                          disabled={!isMasterEnabled}
                          onChange={() => handleToggleCue(cue.id)}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
