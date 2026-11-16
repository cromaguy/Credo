import React from 'react';
import { SectionHeading } from '../common/SectionHeading';

interface WidgetFrameProps {
  icon: React.ReactNode;
  title: string;
  meta?: string;
  children: React.ReactNode;
  className?: string;
}

export const WidgetFrame: React.FC<WidgetFrameProps> = ({
  icon,
  title,
  meta,
  children,
  className = '',
}) => (
  <section
    className={`h-full min-w-0 flex flex-col p-5 sm:p-6 rounded-3xl bg-[var(--bg-card)] ${className}`}
  >
    <SectionHeading icon={icon} title={title} meta={meta} className="mb-6" />
    <div className="flex-1 flex flex-col min-h-0">{children}</div>
  </section>
);
