import React from 'react';
import {
  LayoutDashboard,
  History,
  Fingerprint,
  Settings,
  Plus,
  ShieldCheck,
} from 'lucide-react';

export type NavView = 'dashboard' | 'history' | 'inspectors' | 'settings';

interface DockNavProps {
  activeView: NavView;
  onSelectView: (view: NavView) => void;
  onNewScan: () => void;
  historyCount: number;
  developerMode: boolean;
}

export const DockNav: React.FC<DockNavProps> = ({
  activeView,
  onSelectView,
  onNewScan,
  historyCount,
  developerMode,
}) => {
  const navItems = [
    {
      id: 'dashboard' as NavView,
      icon: LayoutDashboard,
      label: 'Verification Dashboard',
      badge: null,
    },
    {
      id: 'history' as NavView,
      icon: History,
      label: 'Audit History',
      badge: historyCount > 0 ? String(historyCount) : null,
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

  return (
    <aside className="fixed left-4 sm:left-5 top-5 bottom-5 w-14 sm:w-16 rounded-3xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl flex flex-col items-center justify-between py-6 z-40 select-none shadow-xl transition-all duration-200 max-h-[calc(100vh-2.5rem)]">
      <button
        onClick={() => onSelectView('dashboard')}
        title="Credo Home"
        aria-label="Credo Home"
        className="text-[var(--text-primary)] hover:text-[var(--accent-lime)] transition-colors cursor-pointer group flex items-center justify-center p-1"
      >
        <ShieldCheck className="w-6 h-6 text-[var(--accent-lime)] transition-transform duration-200 group-hover:scale-110" />
      </button>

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
                  <span className="absolute -top-1 -right-1 text-[9px] font-mono font-bold px-1 rounded-full bg-[var(--accent-orange)] text-white">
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
          onClick={onNewScan}
          aria-label="New Scan"
          title="New Verification Scan"
          className="p-2 text-[var(--text-secondary)] hover:text-[var(--accent-lime)] hover:scale-115 active:scale-95 transition-all duration-150 cursor-pointer"
        >
          <Plus className="w-5 h-5 stroke-[2.2]" />
        </button>
        <div className="absolute left-14 top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap bg-[var(--bg-surface-acrylic)] backdrop-blur-xl text-[var(--text-primary)] shadow-xl opacity-0 pointer-events-none group-hover:opacity-100 transition-opacity duration-150 z-50">
          New Verification Scan
        </div>
      </div>
    </aside>
  );
};
