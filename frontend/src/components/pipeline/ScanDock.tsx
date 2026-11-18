import React, { useEffect, useRef, useState } from 'react';
import { GripHorizontal, Loader2, Maximize2, X } from 'lucide-react';
import type { JobProgress } from '../../types/credo';

interface ScanDockProps {
  sourceUrl: string;
  progress: JobProgress;
  developerMode: boolean;
  onRestore: () => void;
  onCancel: () => void;
}

const STORAGE_KEY = 'credo_scandock_pos';
const CARD_WIDTH = 288;
const CARD_HEIGHT = 160;

export const ScanDock: React.FC<ScanDockProps> = ({
  sourceUrl,
  progress,
  developerMode,
  onRestore,
  onCancel,
}) => {
  const percent = Math.max(0, Math.min(100, Math.round(progress.percent || 0)));
  const cardRef = useRef<HTMLDivElement | null>(null);

  const [position, setPosition] = useState<{ x: number; y: number } | null>(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (typeof parsed?.x === 'number' && typeof parsed?.y === 'number') {
          return {
            x: Math.max(12, Math.min(window.innerWidth - CARD_WIDTH - 12, parsed.x)),
            y: Math.max(12, Math.min(window.innerHeight - CARD_HEIGHT - 12, parsed.y)),
          };
        }
      }
    } catch {}
    return null;
  });

  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef<{ mouseX: number; mouseY: number; cardX: number; cardY: number }>({
    mouseX: 0,
    mouseY: 0,
    cardX: 0,
    cardY: 0,
  });
  const hasMovedRef = useRef(false);

  useEffect(() => {
    const handleResize = () => {
      setPosition((prev) => {
        if (!prev) return null;
        return {
          x: Math.max(12, Math.min(window.innerWidth - CARD_WIDTH - 12, prev.x)),
          y: Math.max(12, Math.min(window.innerHeight - CARD_HEIGHT - 12, prev.y)),
        };
      });
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const handlePointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    const card = cardRef.current;
    if (!card) return;
    const rect = card.getBoundingClientRect();

    dragStartRef.current = {
      mouseX: e.clientX,
      mouseY: e.clientY,
      cardX: rect.left,
      cardY: rect.top,
    };
    hasMovedRef.current = false;
    setIsDragging(true);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartRef.current.mouseX;
    const dy = e.clientY - dragStartRef.current.mouseY;

    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
      hasMovedRef.current = true;
    }

    if (hasMovedRef.current) {
      const maxX = Math.max(12, window.innerWidth - CARD_WIDTH - 12);
      const maxY = Math.max(12, window.innerHeight - CARD_HEIGHT - 12);
      const nextX = Math.max(12, Math.min(maxX, dragStartRef.current.cardX + dx));
      const nextY = Math.max(12, Math.min(maxY, dragStartRef.current.cardY + dy));
      setPosition({ x: nextX, y: nextY });
    }
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    if (!isDragging) return;
    setIsDragging(false);
    try {
      (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    } catch {}

    if (hasMovedRef.current && position) {
      try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(position));
      } catch {}
    }
  };

  const handleRestoreClick = (e: React.MouseEvent) => {
    if (hasMovedRef.current) {
      e.preventDefault();
      e.stopPropagation();
      hasMovedRef.current = false;
      return;
    }
    onRestore();
  };

  return (
    <div
      ref={cardRef}
      style={
        position
          ? {
              left: `${position.x}px`,
              top: `${position.y}px`,
              bottom: 'auto',
              right: 'auto',
            }
          : undefined
      }
      className={`fixed z-[55] w-72 animate-dock-in select-none touch-none ${
        !position ? 'bottom-6 right-6' : ''
      }`}
    >
      <div className="rounded-2xl bg-[var(--bg-surface-acrylic)] backdrop-blur-2xl shadow-2xl border border-[var(--border-subtle)] overflow-hidden transition-shadow hover:shadow-[0_20px_40px_rgba(0,0,0,0.4)]">
        <div
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          title="Drag to move scan card"
          className={`flex items-center justify-between px-3 py-1 bg-[var(--bg-app)]/60 border-b border-[var(--border-subtle)]/50 transition-colors ${
            isDragging ? 'cursor-grabbing bg-[var(--bg-pill)]' : 'cursor-grab hover:bg-[var(--bg-pill)]'
          }`}
        >
          <div className="flex items-center gap-1.5 opacity-60 hover:opacity-100 transition-opacity">
            <GripHorizontal className="w-3.5 h-3 text-[var(--text-muted)]" />
            <span className="text-[9px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
              Move
            </span>
          </div>
          <span className="text-[9px] font-mono text-[var(--text-muted)]">
            {isDragging ? 'Dragging…' : 'Credo Scan'}
          </span>
        </div>

        <button
          onClick={handleRestoreClick}
          title="Return to the running scan"
          className="w-full text-left px-4 pt-3 pb-3 hover:bg-[var(--bg-pill)] transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-2.5">
            <Loader2 className="w-4 h-4 text-[var(--accent-lime)] animate-spin shrink-0" />
            <span className="text-xs font-bold font-display text-[var(--text-primary)] truncate">
              Scan running · {percent}%
            </span>
            <Maximize2 className="w-3.5 h-3.5 text-[var(--text-muted)] ml-auto shrink-0" />
          </div>
          <p className="text-[11px] text-[var(--text-secondary)] mt-1 truncate">
            {progress.message}
          </p>
          <p className="text-[10px] font-mono text-[var(--text-muted)] mt-0.5 truncate">
            {sourceUrl}
          </p>
        </button>

        <div className="h-1 bg-[var(--bg-pill)]">
          <div
            className="h-full bg-[var(--accent-lime)] transition-all duration-500 ease-out"
            style={{ width: `${percent}%` }}
          />
        </div>

        <div className="flex items-center justify-between gap-2 px-4 py-2 bg-[var(--bg-app)]/30">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] truncate">
            {developerMode ? progress.stage : 'Verifying'}
          </span>
          <button
            onClick={onCancel}
            title="Cancel this scan"
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] hover:opacity-80 transition-opacity cursor-pointer shrink-0"
          >
            <X className="w-3 h-3 stroke-[2.5]" />
            <span>Cancel</span>
          </button>
        </div>
      </div>
    </div>
  );
};
