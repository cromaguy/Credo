import React from 'react';

interface SectionHeadingProps {
  icon?: React.ReactNode;
  title: string;
  meta?: string;
  right?: React.ReactNode;
  parent?: boolean;
  className?: string;
}

export const SectionHeading: React.FC<SectionHeadingProps> = ({
  icon,
  title,
  meta,
  right,
  parent = false,
  className = '',
}) => {
  if (parent) {
    return (
      <div className={`flex flex-col items-center justify-center text-center gap-2 mb-6 ${className}`}>
        <div className="flex items-center justify-center gap-2.5 min-w-0">
          {icon ? (
            <span className="shrink-0 text-[var(--accent-lime)] [&>svg]:w-3.5 [&>svg]:h-3.5">
              {icon}
            </span>
          ) : null}
          <h3 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-primary)] font-mono truncate">
            {title}
          </h3>
          {right ? <div className="shrink-0">{right}</div> : null}
        </div>
        {meta ? (
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
            {meta}
          </span>
        ) : null}
      </div>
    );
  }

  return (
    <div className={`flex items-start justify-between gap-3 mb-5 ${className}`}>
      <div className="min-w-0">
        <div className="flex items-center gap-2.5 min-w-0">
          {icon ? (
            <span className="shrink-0 text-[var(--accent-lime)] [&>svg]:w-3.5 [&>svg]:h-3.5">
              {icon}
            </span>
          ) : null}
          <h3 className="text-[13px] font-bold uppercase tracking-wider text-[var(--text-primary)] font-mono truncate">
            {title}
          </h3>
        </div>
        <div className="h-1 w-14 bg-[var(--accent-lime)] rounded-full mt-1.5" />
      </div>
      {right ? (
        <div className="shrink-0">{right}</div>
      ) : meta ? (
        <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] shrink-0">
          {meta}
        </span>
      ) : null}
    </div>
  );
};
