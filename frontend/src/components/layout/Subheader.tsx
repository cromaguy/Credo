import React, { useState } from 'react';
import { ChevronDown, RefreshCw } from 'lucide-react';

interface SubheaderProps {
  title?: string;
  devTitle?: string;
  onRefresh?: () => void;
  developerMode: boolean;
  platformFilter: string;
  onSelectPlatformFilter: (platform: string) => void;
  dateRange: string;
  onSelectDateRange: (range: string) => void;
}

export const Subheader: React.FC<SubheaderProps> = ({
  title = 'VERIFICATION',
  devTitle = 'FORENSIC AUDIT',
  onRefresh,
  developerMode,
  platformFilter,
  onSelectPlatformFilter,
  dateRange,
  onSelectDateRange,
}) => {
  const [showPlatformMenu, setShowPlatformMenu] = useState(false);
  const [showDateMenu, setShowDateMenu] = useState(false);

  const platforms = [
    { id: 'all', label: 'All Sources' },
    { id: 'youtube', label: 'YouTube Shorts' },
    { id: 'instagram', label: 'Instagram Reels' },
    { id: 'tiktok', label: 'TikTok' },
    { id: 'x', label: 'X / Twitter' },
    { id: 'upload', label: 'Local Files' },
  ];

  const dates = [
    { id: 'now', label: 'Live' },
    { id: 'today', label: 'Today' },
    { id: 'week', label: 'This Week' },
    { id: 'all_time', label: 'All History' },
  ];

  return (
    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 py-2 select-none">
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight font-display uppercase text-[var(--text-primary)]">
          {developerMode ? devTitle : title}
        </h1>
      </div>

      <div className="flex items-center flex-wrap gap-2 text-xs">
        <div className="relative">
          <button
            onClick={() => {
              setShowDateMenu(!showDateMenu);
              setShowPlatformMenu(false);
            }}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer"
          >
            <span className="text-[var(--text-muted)]">Date:</span>
            <span className="font-semibold text-[var(--text-primary)] capitalize">{dateRange}</span>
            <ChevronDown className="w-3.5 h-3.5 opacity-70" />
          </button>

          {showDateMenu && (
            <div className="absolute right-0 mt-2 w-36 p-1.5 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-xl z-40 animate-menu-in">
              {dates.map((d) => (
                <button
                  key={d.id}
                  onClick={() => {
                    onSelectDateRange(d.id);
                    setShowDateMenu(false);
                  }}
                  className={`w-full px-3 py-2 text-left text-xs transition-colors flex items-center justify-between rounded-xl ${
                    dateRange === d.id
                      ? 'bg-accent-active font-bold'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                  }`}
                >
                  {d.label}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="relative">
          <button
            onClick={() => {
              setShowPlatformMenu(!showPlatformMenu);
              setShowDateMenu(false);
            }}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer"
          >
            <span className="text-[var(--text-muted)]">Source:</span>
            <span className="font-semibold text-[var(--text-primary)] capitalize">{platformFilter}</span>
            <ChevronDown className="w-3.5 h-3.5 opacity-70" />
          </button>

          {showPlatformMenu && (
            <div className="absolute right-0 mt-2 w-44 p-1.5 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-xl z-40 animate-menu-in">
              {platforms.map((p) => (
                <button
                  key={p.id}
                  onClick={() => {
                    onSelectPlatformFilter(p.id);
                    setShowPlatformMenu(false);
                  }}
                  className={`w-full px-3 py-2 text-left text-xs transition-colors flex items-center justify-between rounded-xl ${
                    platformFilter === p.id
                      ? 'bg-accent-active font-bold'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {onRefresh && (
          <button
            onClick={onRefresh}
            title="Reset to new verification"
            aria-label="Reset"
            className="w-9 h-9 rounded-full flex items-center justify-center bg-[var(--bg-pill)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)] transition-all cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    </div>
  );
};
