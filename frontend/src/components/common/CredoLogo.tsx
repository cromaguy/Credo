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
    sm: 'text-base tracking-[0.16em]',
    md: 'text-xl tracking-[0.18em]',
    lg: 'text-2xl sm:text-3xl tracking-[0.2em]',
    xl: 'text-5xl sm:text-6xl tracking-[0.22em]',
  };

  return (
    <div className={`inline-flex items-center select-none font-display ${className}`}>
      <div className="flex items-center gap-2 group cursor-pointer">
        <span
          className={`font-extrabold uppercase transition-colors text-[var(--text-primary)] ${sizeClasses[size]}`}
        >
          CREDO
        </span>
        <span
          className={`inline-block rounded-full bg-[var(--accent-lime)] transition-transform duration-200 group-hover:scale-125 ${
            size === 'xl' ? 'w-3.5 h-3.5' : 'w-2 h-2'
          }`}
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
