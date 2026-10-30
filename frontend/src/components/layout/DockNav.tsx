import React from 'react';
import { LayoutDashboard, History, Fingerprint, Settings, Activity } from 'lucide-react';

export type NavView = 'dashboard' | 'history' | 'inspectors' | 'settings';

interface DockNavProps {
  activeView: NavView;
  onSelectView: (view: NavView) => void;
  onOpenEngine: () => void;
  historyCount: number;
  developerMode: boolean;
  apiOnline: boolean | null;
}

export const DockNav: React.FC<DockNavProps> = ({
  activeView,
  onSelectView,
  onOpenEngine,
  historyCount,
  developerMode,
  apiOnline,
}) => {
  const navItems = [
    {
      id: 'dashboard' as NavView,
      icon: LayoutDashboard,
      label: 'Verification Dashboard',
      badge: null,
    },
    {
      id: 'inspectors' as NavView,
      icon: Fingerprint,
      label: developerMode ? 'Forensic Inspectors' : 'Forensic Insights',
      badge: developerMode ? 'DEV' : null,
    },
    {
      id: 'settings' as NavView,
      icon: Settings,
      label: 'Settings',
      badge: null,
    },
  ];

  const engineLabel =
    apiOnline === true ? 'AI Engine ready' : apiOnline === false ? 'AI Engine offline' : 'Checking AI Engine';
  const engineColor =
    apiOnline === true
      ? 'text-[var(--accent-lime)]'
      : apiOnline === false
      ? 'text-rose-500'
      : 'text-amber-500';
  const engineDot =
    apiOnline === true
      ? 'bg-[var(--accent-lime)]'
      : apiOnline === false
      ? 'bg-rose-500'
      : 'bg-amber-500';

  return (
    <aside className="fixed left-4 sm:left-5 top-5 bottom-5 w-14 sm:w-16 rounded-3xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl flex flex-col items-center justify-between py-6 z-40 select-none shadow-xl transition-all duration-200 max-h-[calc(100vh-2.5rem)]">
      <div className="relative group flex items-center justify-center">
        <button
          onClick={onOpenEngine}
          aria-label={`${engineLabel} — open AI Engine settings`}
          className="relative p-1 text-[var(--text-primary)] transition-colors cursor-pointer group flex items-center justify-center"
        >
          <Activity className={`w-6 h-6 ${engineColor} transition-transform duration-200 group-hover:scale-110`} />
          <span
            className={`absolute right-0 top-0 w-2 h-2 rounded-full ${engineDot} ring-2 ring-[var(--bg-surface-acrylic)]`}
          />
        </button>
        <div className="absolute left-14 top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[var(--text-primary)] shadow-xl opacity-0 pointer-events-none group-hover:opacity-100 transition-opacity duration-150 z-50">
          {engineLabel} · AI Engine settings
        </div>
      </div>

      <nav className="flex flex-col items-center gap-7 my-auto">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeView === item.id;

          return (
            <div key={item.id} className="relative group flex items-center justify-center">
              <button
                onClick={() => onSelectView(item.id)}
                aria-label={item.label}
                className={`relative p-2 transition-all duration-150 cursor-pointer flex items-center justify-center ${
                  isActive
                    ? 'text-[var(--accent-lime)] scale-110'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:scale-105'
                }`}
              >
                <Icon className="w-5 h-5 stroke-[2]" />

                {item.badge && (
                  <span className="absolute -top-1 -right-1 text-[9px] font-mono font-bold px-1 rounded-full bg-[var(--accent-orange)] text-on-accent">
                    {item.badge}
                  </span>
                )}
              </button>

              <div className="absolute left-14 top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[var(--text-primary)] shadow-xl opacity-0 pointer-events-none group-hover:opacity-100 group-hover:pointer-events-auto transition-opacity duration-150 z-50">
                {item.label}
              </div>
            </div>
          );
        })}
      </nav>

      <div className="relative group flex items-center justify-center">
        <button
          onClick={() => onSelectView('history')}
          aria-label="Audit History"
          title="Audit History (H)"
          className={`relative p-2 transition-all duration-150 cursor-pointer flex items-center justify-center ${
            activeView === 'history'
              ? 'text-[var(--accent-lime)] scale-110'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:scale-105'
          }`}
        >
          <History className="w-5 h-5 stroke-[2]" />
          {historyCount > 0 && (
            <span className="absolute -top-1 -right-1 text-[9px] font-mono font-bold px-1 rounded-full bg-[var(--accent-orange)] text-on-accent">
              {historyCount}
            </span>
          )}
        </button>
        <div className="absolute left-14 top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[var(--text-primary)] shadow-xl opacity-0 pointer-events-none group-hover:opacity-100 transition-opacity duration-150 z-50">
          Audit History
        </div>
      </div>
    </aside>
  );
};
