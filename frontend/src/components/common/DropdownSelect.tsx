import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, Download } from 'lucide-react';

export interface DropdownOption<T extends string = string> {
  id: T;
  label: string;
  hint?: string;
  group?: string;
  icon?: React.ComponentType<{ className?: string }>;
  isInstalled?: boolean;
  needsDownload?: boolean;
}

export interface DropdownSelectProps<T extends string = string> {
  value: T;
  options: DropdownOption<T>[];
  onChange: (value: T) => void;
  label?: string;
  placeholder?: string;
  className?: string;
  buttonClassName?: string;
  menuClassName?: string;
  disabled?: boolean;
}

export function DropdownSelect<T extends string = string>({
  value,
  options,
  onChange,
  label,
  placeholder = 'Select an option...',
  className = '',
  buttonClassName = '',
  menuClassName = '',
  disabled = false,
}: DropdownSelectProps<T>): React.ReactElement {
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const selectedOption = options.find((opt) => opt.id === value);
  const displayLabel = selectedOption?.label ?? placeholder;

  useEffect(() => {
    if (!isOpen) return;

    const handleClickOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setIsOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen]);

  return (
    <div className={`relative ${isOpen ? 'z-40' : ''} ${className}`} ref={containerRef}>
      {label && (
        <label className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] font-mono block mb-2">
          {label}
        </label>
      )}

      <button
        type="button"
        disabled={disabled}
        onClick={() => setIsOpen((prev) => !prev)}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        className={`w-full flex items-center justify-between gap-1.5 px-3 py-2.5 rounded-xl text-xs transition-colors cursor-pointer focus:outline-none ${
          disabled ? 'opacity-50 cursor-not-allowed' : ''
        } ${
          buttonClassName ||
          'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-[var(--border-subtle)]'
        }`}
      >
        <span className="truncate flex items-center gap-2 min-w-0">
          {selectedOption?.icon && (
            <selectedOption.icon className="w-3.5 h-3.5 shrink-0 opacity-70" />
          )}
          <span className="truncate font-medium">{displayLabel}</span>
          {selectedOption?.group && (
            <span className="shrink-0 px-2 py-0.5 rounded-full text-[10px] font-mono text-[var(--text-secondary)] bg-[var(--bg-pill)]">
              {selectedOption.group}
            </span>
          )}
          {selectedOption?.needsDownload && (
            <span
              title="Download required"
              className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-[var(--accent-orange)] bg-[var(--accent-orange-bg)] font-mono shrink-0"
            >
              <Download className="w-3 h-3 stroke-[2.2]" />
              <span>Download</span>
            </span>
          )}
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 opacity-70 shrink-0 transition-transform duration-200 ${
            isOpen ? 'rotate-180' : ''
          }`}
        />
      </button>

      {isOpen && (
        <div
          role="listbox"
          className={`absolute left-0 mt-2 w-full p-1.5 rounded-2xl bg-[var(--bg-surface)] border border-[var(--border-subtle)] shadow-xl z-50 animate-menu-in max-h-72 overflow-y-auto ${menuClassName}`}
        >
          {options.map((option, idx) => {
            const isSelected = option.id === value;
            const Icon = option.icon;
            const prevGroup = idx > 0 ? options[idx - 1].group : undefined;
            const showGroupHeader = Boolean(option.group && option.group !== prevGroup);

            return (
              <React.Fragment key={option.id}>
                {showGroupHeader && (
                  <div className="px-3 pt-2 pb-1 text-[10px] font-mono font-bold uppercase tracking-wider text-[var(--text-muted)] select-none pointer-events-none mt-1 first:mt-0">
                    {option.group}
                  </div>
                )}
                <button
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => {
                    onChange(option.id);
                    setIsOpen(false);
                  }}
                  className={`w-full px-3 py-2 text-left text-xs transition-colors rounded-xl flex items-center justify-between gap-2 cursor-pointer ${
                    isSelected
                      ? 'bg-accent-active font-bold text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-pill-hover)]'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    {Icon && <Icon className="w-3.5 h-3.5 shrink-0 opacity-70" />}
                    <span className="truncate">{option.label}</span>
                  </span>
                  <span className="flex items-center gap-1.5 shrink-0">
                    {option.needsDownload && (
                      <span
                        title="Download required"
                        className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] text-[var(--accent-orange)] bg-[var(--accent-orange-bg)] font-mono shrink-0"
                      >
                        <Download className="w-3 h-3 stroke-[2.2]" />
                        <span>Download</span>
                      </span>
                    )}
                    {option.hint && (
                      <span className="text-[10px] opacity-60 font-mono shrink-0">
                        {option.hint}
                      </span>
                    )}
                  </span>
                </button>
              </React.Fragment>
            );
          })}
        </div>
      )}
    </div>
  );
}
