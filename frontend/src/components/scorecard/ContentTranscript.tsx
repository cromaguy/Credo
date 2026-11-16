import React, { useState } from 'react';
import { Check, Copy, FileText } from 'lucide-react';
import type { TranscriptSegment, TrustScoreCard } from '../../types/credo';
import { PlatformBadge } from '../common/PlatformBadge';
import { SectionHeading } from '../common/SectionHeading';

interface ContentTranscriptProps {
  scorecard: TrustScoreCard;
  developerMode: boolean;
}

const formatDuration = (totalSeconds?: number) => {
  if (!totalSeconds || totalSeconds <= 0) return 'Not reported';
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = Math.round(totalSeconds % 60);
  return `${minutes}:${seconds.toString().padStart(2, '0')}`;
};

const formatStamp = (milliseconds: number) => {
  const total = Math.max(0, Math.floor(milliseconds / 1000));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
};

export const ContentTranscript: React.FC<ContentTranscriptProps> = ({
  scorecard,
  developerMode,
}) => {
  const [copied, setCopied] = useState(false);

  const content = scorecard.content;
  const transcript = scorecard.transcript;
  const segments: TranscriptSegment[] = transcript?.segments ?? [];
  const fullText = (transcript?.full_text || segments.map((s) => s.text).join(' ')).trim();
  const hasTranscript = fullText.length > 0;
  const wordCount = transcript?.word_count ?? (fullText ? fullText.split(/\s+/).length : 0);

  const details = [
    { label: 'Title', value: content?.title || 'Untitled media' },
    { label: 'Creator', value: content?.uploader || 'Unknown source' },
    { label: 'Duration', value: formatDuration(content?.duration_seconds) },
    { label: 'Resolution', value: content?.resolution || 'Not reported' },
    { label: 'Frame rate', value: content?.fps ? `${content.fps} fps` : 'Not reported' },
    { label: 'Words captured', value: wordCount > 0 ? String(wordCount) : 'None' },
  ];

  const copyTranscript = () => {
    if (!hasTranscript) return;
    navigator.clipboard.writeText(fullText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const rows: TranscriptSegment[] =
    segments.length > 0 ? segments : [{ text: fullText, start_ms: 0, end_ms: 0 }];

  return (
    <div className="flex flex-col flex-1 select-none">
      <SectionHeading
        icon={<FileText />}
        title={developerMode ? 'Source Content & ASR Transcript' : 'Content & Transcript'}
        right={
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-mono font-semibold ${
              hasTranscript
                ? 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]'
                : 'bg-[var(--bg-pill)] text-[var(--text-muted)]'
            }`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-current" />
            {hasTranscript ? `${segments.length} SEGMENTS` : 'NO SPEECH'}
          </span>
        }
        parent
        className="mb-6"
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-x-12 gap-y-10 items-start">
        <div className="lg:col-span-5 space-y-5">
          <div className="flex w-full items-center justify-center gap-2.5 text-[13px] font-bold font-mono uppercase tracking-wider text-[var(--text-primary)]">
            <PlatformBadge
              urlOrPath={scorecard.source_url}
              platform={scorecard.platform}
              size="sm"
            />
            <span>{scorecard.platform}</span>
          </div>

          <dl className="grid grid-cols-2 gap-x-6 gap-y-4">
            {details.map((row) => (
              <div key={row.label} className="min-w-0">
                <dt className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
                  {row.label}
                </dt>
                <dd
                  className="text-sm font-semibold text-[var(--text-primary)] truncate"
                  title={row.value}
                >
                  {row.value}
                </dd>
              </div>
            ))}
          </dl>

          {content?.description && (
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed line-clamp-4">
              {content.description}
            </p>
          )}
        </div>

        <div className="lg:col-span-7 flex flex-col">
          <div className="relative flex items-center justify-center gap-3 mb-3">
            <span className="text-[13px] font-bold font-mono uppercase tracking-wider text-[var(--text-primary)]">
              Timestamped speech
            </span>
            {hasTranscript && (
              <button
                onClick={copyTranscript}
                className="absolute right-0 flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              >
                {copied ? (
                  <Check className="w-3.5 h-3.5 text-[var(--accent-lime)]" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            )}
          </div>

          {hasTranscript ? (
            <div className="max-h-64 overflow-y-auto pr-1 space-y-3.5">
              {rows.map((segment, index) => (
                <div key={`${segment.start_ms}-${index}`} className="flex gap-3">
                  <span className="text-[10px] font-mono text-[var(--text-muted)] pt-0.5 shrink-0">
                    {formatStamp(segment.start_ms)}
                  </span>
                  <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                    {segment.text}
                  </p>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              No speech transcript is available for this audit. When audio cannot be transcribed,
              the claim verifier falls back to the title and description text shown on the left.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
