import React from 'react';
import {
  Code2,
  Sun,
  Moon,
  Laptop,
  Loader2,
} from 'lucide-react';
import { CredoLogo } from '../common/CredoLogo';
import type { ThemeMode } from '../../hooks/useTheme';

export type ActiveTab = 'verify' | 'monitoring' | 'support';

interface TopBarProps {
  activeTab?: ActiveTab;
  onSelectTab?: (tab: ActiveTab) => void;
  onOpenSearch?: () => void;
  developerMode: boolean;
  onToggleDeveloperMode: () => void;
  theme: ThemeMode;
  onSelectTheme: (theme: ThemeMode) => void;
  isRunning?: boolean;
  runningProgress?: number;
  showLogo?: boolean;
  title?: string;
}

export const TopBar: React.FC<TopBarProps> = ({
  developerMode,
  onToggleDeveloperMode,
  theme,
  onSelectTheme,
  isRunning = false,
  runningProgress,
  showLogo = true,
  title,
}) => {
  const cycleTheme = () => {
    if (theme === 'system') onSelectTheme('dark');
    else if (theme === 'dark') onSelectTheme('light');
    else onSelectTheme('system');
  };

  return (
    <header className="h-20 sm:h-24 px-6 sm:px-10 flex items-center justify-between gap-6 bg-[var(--bg-app)] select-none z-20">
      <div className="flex items-center gap-4 sm:gap-6">
        {showLogo ? (
          <div className="animate-fade-in">
            <CredoLogo size="md" />
          </div>
        ) : title ? (
          <div className="animate-fade-in select-none">
            <h1 className="text-xl sm:text-2xl font-extrabold tracking-tight font-display uppercase text-[var(--text-primary)]">
              {title}
            </h1>
          </div>
        ) : null}

        {isRunning && (
          <div className="flex items-center gap-2.5 px-4 py-2 rounded-full bg-accent-active font-bold text-xs animate-fade-in shadow-sm">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            <span>Scanning Pipeline {runningProgress !== undefined ? `${runningProgress}%` : ''}</span>
          </div>
        )}
      </div>

      <div className="flex items-center gap-3">
        {developerMode && (
          <button
            onClick={onToggleDeveloperMode}
            title="Leave developer mode"
            className="flex items-center gap-2 px-3.5 py-2 rounded-full text-xs font-semibold transition-all duration-150 cursor-pointer bg-[var(--accent-orange)] text-on-accent font-bold shadow-sm"
          >
            <Code2 className="w-3.5 h-3.5 text-on-accent" />
            <span className="font-mono text-[11px] font-bold">Dev Mode</span>
          </button>
        )}

        <button
          onClick={cycleTheme}
          title={`Theme: ${theme.toUpperCase()} (Click to toggle)`}
          aria-label="Toggle theme"
          className="w-9 h-9 rounded-full flex items-center justify-center bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer shadow-sm"
        >
          {theme === 'dark' ? (
            <Moon className="w-4 h-4 text-indigo-400" />
          ) : theme === 'light' ? (
            <Sun className="w-4 h-4 text-amber-500" />
          ) : (
            <Laptop className="w-4 h-4 text-[var(--accent-lime)]" />
          )}
        </button>
      </div>
    </header>
  );
};
