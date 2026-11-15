import React from 'react';
import { Check, Loader2 } from 'lucide-react';

export const CardPill: React.FC<{ text: string; tone?: 'ok' | 'warn' | 'neutral' }> = ({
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
export const ChoiceCard: React.FC<{
  icon: React.ReactNode;
  title: string;
  hint?: string;
  status?: string;
  tone?: 'ok' | 'warn' | 'neutral';
  selected?: boolean;
  onClick: () => void;
}> = ({ icon, title, hint, status, tone = 'neutral', selected = false, onClick }) => (
  <button
    type="button"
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

export const SettingCard: React.FC<{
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

export const ToggleSwitch: React.FC<{ checked: boolean; onChange: (value: boolean) => void }> = ({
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

/**
 * One loading state for every settings surface: a larger spinner and its one-line
 * label sit side by side, centred in the pane.
 */
export const SettingsLoader: React.FC<{ label: string; compact?: boolean }> = ({
  label,
  compact = false,
}) => (
  <div
    className={`w-full flex items-center justify-center gap-3.5 px-4 ${
      compact ? 'min-h-[5.5rem]' : 'min-h-[16rem]'
    }`}
  >
    <Loader2 className="w-8 h-8 shrink-0 animate-spin text-[var(--accent-lime)]" />
    <span className="min-w-0 truncate text-sm sm:text-[15px] font-semibold text-[var(--text-secondary)]">
      {label}
    </span>
  </div>
);

/** Panel-local refresh state: same row layout as SettingsLoader, sized for dense panes. */
export const SettingsInlineLoader: React.FC<{ label: string }> = ({ label }) => (
  <div className="flex items-center gap-2.5 px-1 py-1.5">
    <Loader2 className="w-5 h-5 shrink-0 animate-spin text-[var(--accent-lime)]" />
    <span className="min-w-0 truncate text-sm font-medium text-[var(--text-secondary)]">
      {label}
    </span>
  </div>
);
