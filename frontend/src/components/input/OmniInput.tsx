import React, { useState, useRef } from 'react';
import { Search, UploadCloud, ArrowRight, Loader2 } from 'lucide-react';
import { PlatformBadge } from '../common/PlatformBadge';
import { detectPlatform } from '../../utils/platform';

interface OmniInputProps {
  onAnalyzeUrl: (url: string) => void;
  onUploadFile: (file: File) => void;
  isAnalyzing: boolean;
  autoAnalyzeOnPaste?: boolean;
}

export const OmniInput: React.FC<OmniInputProps> = ({
  onAnalyzeUrl,
  onUploadFile,
  isAnalyzing,
  autoAnalyzeOnPaste = true,
}) => {
  const [inputVal, setInputVal] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const submittingRef = useRef(false);

  const detected = detectPlatform(inputVal);
  const isRecognizedPlatform = detected.platform !== 'unknown';

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const clean = inputVal.trim();
    if (!clean || isAnalyzing || submittingRef.current) return;
    submittingRef.current = true;
    setTimeout(() => { submittingRef.current = false; }, 800);
    onAnalyzeUrl(clean);
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLInputElement>) => {
    const pasted = e.clipboardData.getData('text').trim();
    if (autoAnalyzeOnPaste && pasted.startsWith('http') && !isAnalyzing && !submittingRef.current) {
      submittingRef.current = true;
      setTimeout(() => { submittingRef.current = false; }, 800);
      setInputVal(pasted);
      setTimeout(() => {
        onAnalyzeUrl(pasted);
      }, 150);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (isAnalyzing) return;
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (isAnalyzing) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      if (file.type.startsWith('video/') || /\.(mp4|webm|mov|mkv)$/i.test(file.name)) {
        onUploadFile(file);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (isAnalyzing) return;
    if (e.target.files && e.target.files.length > 0) {
      onUploadFile(e.target.files[0]);
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto space-y-4 select-none">
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`rounded-3xl p-2 sm:p-2.5 bento-card transition-colors ${
          isDragging
            ? 'border-[var(--accent-lime)] bg-[var(--bg-card-hover)]'
            : 'border-[var(--border-card)]'
        }`}
      >
        <form onSubmit={handleSubmit} className="relative flex items-center">
          <div className="pl-4 pr-3 text-[var(--text-muted)] flex items-center justify-center">
            <Search className="w-5 h-5" />
          </div>

          <input
            type="text"
            value={inputVal}
            onChange={(e) => setInputVal(e.target.value)}
            onPaste={handlePaste}
            disabled={isAnalyzing}
            placeholder="Paste video URL (YouTube, Instagram, X) or drop video..."
            className="w-full py-3.5 bg-transparent text-sm sm:text-base text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none pr-36 font-medium"
          />

          <div className="absolute right-2 flex items-center gap-2">
            {isRecognizedPlatform && (
              <div className="hidden sm:block">
                <PlatformBadge platform={detected.platform} size="sm" />
              </div>
            )}

            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="video/*,.mp4,.mov,.webm"
              className="hidden"
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isAnalyzing}
              title="Upload local video file"
              aria-label="Upload video file"
              className="p-2.5 rounded-full bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <UploadCloud className="w-4 h-4" />
            </button>

            <button
              type="submit"
              disabled={!inputVal.trim() || isAnalyzing}
              className={`px-5 py-2.5 rounded-full text-xs font-bold font-display uppercase tracking-wider flex items-center gap-2 transition-all duration-150 cursor-pointer ${
                inputVal.trim() && !isAnalyzing
                  ? 'bg-accent-active font-bold hover:opacity-95'
                  : 'bg-[var(--bg-pill)] text-[var(--text-muted)] cursor-not-allowed opacity-60'
              }`}
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin stroke-[2.5]" />
                  <span>Scanning</span>
                </>
              ) : (
                <>
                  <span>Verify</span>
                  <ArrowRight className="w-3.5 h-3.5 stroke-[2.5]" />
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      <div className="flex flex-col items-center justify-center gap-2 pt-2">
        <span className="text-[10px] sm:text-[11px] font-mono font-bold uppercase tracking-wider text-[var(--text-muted)]">
          Supported
        </span>
        <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-sm font-semibold text-[var(--text-secondary)]">
          {[
            { key: 'youtube', label: 'YouTube', sample: 'https://youtube.com/watch?v=0' },
            { key: 'instagram', label: 'Instagram Reels', sample: 'https://instagram.com/reel/0' },
            { key: 'x', label: 'X', sample: 'https://x.com/0/status/0' },
            { key: 'local', label: 'MP4 & WebM', sample: 'clip.mp4' },
          ].map((platform, index) => (
            <React.Fragment key={platform.key}>
              {index > 0 && (
                <span
                  className="hidden sm:inline-block h-4 w-px bg-[var(--border-subtle)]"
                  aria-hidden="true"
                />
              )}
              <span className="flex items-center gap-2 hover:text-[var(--text-primary)] transition-colors">
                <PlatformBadge urlOrPath={platform.sample} size="md" />
                <span>{platform.label}</span>
              </span>
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );
};
