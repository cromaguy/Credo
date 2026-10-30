import React from 'react';
import {
  ShieldCheck,
  Activity,
  HelpCircle,
  Search,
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
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onOpenSearch: () => void;
  developerMode: boolean;
  onToggleDeveloperMode: () => void;
  theme: ThemeMode;
  onSelectTheme: (theme: ThemeMode) => void;
  isRunning?: boolean;
  runningProgress?: number;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  onOpenSearch,
  developerMode,
  onToggleDeveloperMode,
  theme,
  onSelectTheme,
  isRunning = false,
  runningProgress,
}) => {
  const tabs = [
    { id: 'verify' as ActiveTab, label: 'Verify', icon: ShieldCheck },
    { id: 'monitoring' as ActiveTab, label: 'Monitoring', icon: Activity },
    { id: 'support' as ActiveTab, label: 'Insights & Help', icon: HelpCircle },
  ];

  const cycleTheme = () => {
    if (theme === 'system') onSelectTheme('dark');
    else if (theme === 'dark') onSelectTheme('light');
    else onSelectTheme('system');
  };

  return (
    <header className="h-20 sm:h-24 px-6 sm:px-10 flex items-center justify-between gap-6 bg-[var(--bg-app)] select-none z-20">
      <div className="flex items-center gap-6 sm:gap-8">
        <CredoLogo size="md" />

        {isRunning ? (
          <div className="flex items-center gap-2.5 px-4 py-2 rounded-full bg-accent-active font-bold text-xs animate-fade-in">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            <span>Scanning Pipeline {runningProgress !== undefined ? `${runningProgress}%` : ''}</span>
          </div>
        ) : (
          <div className="hidden md:flex items-center gap-2 p-1.5 rounded-full bg-[var(--bg-pill)]">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => onSelectTab(tab.id)}
                  className={`flex items-center gap-2 px-4 py-2 rounded-full text-xs transition-all duration-150 cursor-pointer ${
                    isActive
                      ? 'bg-accent-active font-bold'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{tab.label}</span>
                </button>
              );
            })}

            <button
              onClick={onOpenSearch}
              title="Search audits (Ctrl+K)"
              aria-label="Search"
              className="w-8 h-8 rounded-full flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-colors cursor-pointer"
            >
              <Search className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      <div className="flex items-center gap-3">
        {developerMode && (
          <button
            onClick={onToggleDeveloperMode}
            title="Leave developer mode"
            className="flex items-center gap-2 px-3.5 py-2 rounded-full text-xs font-semibold transition-all duration-150 cursor-pointer bg-[var(--accent-orange)] text-on-accent font-bold"
          >
            <Code2 className="w-3.5 h-3.5 text-on-accent" />
            <span className="font-mono text-[11px] font-bold">Dev Mode</span>
          </button>
        )}

        <button
          onClick={cycleTheme}
          title={`Theme: ${theme.toUpperCase()} (Click to toggle)`}
          aria-label="Toggle theme"
          className="w-9 h-9 rounded-full flex items-center justify-center bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer"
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
