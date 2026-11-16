import React from 'react';

interface CredoLogoProps {
  className?: string;
  size?: 'sm' | 'md' | 'lg' | 'xl';
  showBadge?: boolean;
}

export const CredoLogo: React.FC<CredoLogoProps> = ({
  className = '',
  size = 'md',
  showBadge = false,
}) => {
  const sizeClasses = {
    sm: 'text-lg tracking-[0.16em]',
    md: 'text-2xl sm:text-4xl tracking-[0.18em]',
    lg: 'text-3xl sm:text-4xl tracking-[0.2em]',
    xl: 'text-6xl sm:text-7xl tracking-[0.22em]',
  };

  const dotClasses = {
    sm: 'w-2 h-2',
    md: 'w-2.5 h-2.5 sm:w-3.5 sm:h-3.5',
    lg: 'w-3 h-3',
    xl: 'w-4 h-4',
  };

  return (
    <div className={`inline-flex items-center select-none font-display ${className}`}>
      <div className="flex items-center gap-2.5 group cursor-pointer">
        <span
          className={`font-extrabold uppercase transition-colors text-[var(--text-primary)] ${sizeClasses[size]}`}
        >
          CREDO
        </span>
        <span
          className={`inline-block rounded-full bg-[var(--accent-lime)] transition-transform duration-200 group-hover:scale-125 ${dotClasses[size]}`}
          title="Credo Active"
        />
      </div>
      {showBadge && (
        <span className="ml-3 px-2.5 py-0.5 rounded-full text-[10px] font-mono font-semibold uppercase tracking-wider bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]">
          Forensics
        </span>
      )}
    </div>
  );
};
