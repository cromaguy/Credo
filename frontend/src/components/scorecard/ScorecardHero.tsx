import React, { useState } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Copy,
  ExternalLink,
  Check,
  FileCode,
  FileText,
  Fingerprint,
  RotateCw,
} from 'lucide-react';
import type { CredibilityVerdict, TrustScoreCard } from '../../types/credo';
import { PlatformBadge } from '../common/PlatformBadge';

interface ScorecardHeroProps {
  scorecard: TrustScoreCard;
  onRerun?: (videoId: string) => void;
  developerMode?: boolean;
}

export const ScorecardHero: React.FC<ScorecardHeroProps> = ({
  scorecard,
  onRerun,
  developerMode = false,
}) => {
  const [copied, setCopied] = useState(false);

  const { credibility_score, verdict, confidence_level, video_id, source_url, generated_at, manipulation_class } =
    scorecard;

  const scorePct = Math.round(credibility_score * 100);

  const getVerdictTheme = (v: CredibilityVerdict, cls?: string) => {
    switch (v) {
      case 'CREDIBLE':
        return {
          title: developerMode ? 'DETECTOR CONSENSUS: CREDIBLE' : 'Likely Authentic & Real',
          subtitle: developerMode
            ? 'High detector agreement across the measured multimodal signals'
            : cls === 'Flagged_Artifacts'
              ? 'No authenticity failure found, but one or more detectors flagged artifacts for manual review.'
              : 'No authenticity failure found in the measured visual, audio, splice, and claim signals.',
          badgeBg:
            cls === 'Flagged_Artifacts'
              ? 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]'
              : 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)]',
          strokeColor: cls === 'Flagged_Artifacts' ? 'var(--accent-orange)' : 'var(--accent-lime)',
          advice:
            cls === 'Flagged_Artifacts'
              ? 'Review flagged artifacts before sharing.'
              : 'Safe to trust and share.',
          icon: cls === 'Flagged_Artifacts' ? AlertTriangle : ShieldCheck,
        };
      case 'SUSPICIOUS':
        return {
          title: developerMode ? 'ANOMALOUS DEVIATION DETECTED' : 'Needs Caution — Anomalies Found',
          subtitle: developerMode
            ? 'Forensic variance exceeds baseline threshold — human audit recommended'
            : 'Minor inconsistencies detected in audio frequencies or frame cuts. Review carefully.',
          badgeBg: 'bg-[var(--accent-orange-bg)] text-[var(--accent-orange)]',
          strokeColor: 'var(--accent-orange)',
          advice: 'Exercise caution before reposting.',
          icon: AlertTriangle,
        };
      case 'HIGH_RISK_MANIPULATED':
      default:
        return {
          title: developerMode ? 'SYNTHETIC / DEEPFAKE FLAGGED' : 'Manipulated / AI Deepfake Detected',
          subtitle: developerMode
            ? 'Synthetic GAN frequency peak, neural vocoder signature, or SSIM cut splice'
            : 'Evidence of AI generation, synthetic voice cloning, or hidden frame splices.',
          badgeBg: 'bg-[var(--accent-danger-bg)] text-[var(--accent-danger)]',
          strokeColor: 'var(--accent-danger)',
          advice: 'High likelihood of misleading synthetic media.',
          icon: ShieldAlert,
        };
    }
  };

  const getManipulationBadge = (cls?: string) => {
    if (!cls || cls === 'Authentic') {
      return {
        label: 'Authentic Media',
        className: 'bg-[var(--accent-lime-bg)] text-[var(--accent-lime)] border-[var(--accent-lime)]/30',
      };
    }
    switch (cls) {
      case 'FaceSwap':
        return {
          label: 'Face-Swap Detected',
          className: 'bg-purple-500/15 text-purple-400 border-purple-500/30',
        };
      case 'VoiceClone':
        return {
          label: 'Voice Clone / Vocoder',
          className: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
        };
      case 'Flagged_Artifacts':
        return {
          label: 'Artifacts Flagged for Review',
          className: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
        };
      case 'VisualArtifacts':
        return {
          label: 'Visual Compression Artifacts',
          className: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
        };
      case 'FullSyntheticDiffusion':
        return {
          label: 'Full Synthetic / AI Diffusion',
          className: 'bg-cyan-500/15 text-cyan-400 border-cyan-500/30',
        };
      case 'ContextMisattribution':
        return {
          label: 'Context Misattribution',
          className: 'bg-rose-500/15 text-rose-400 border-rose-500/30',
        };
      case 'CheapfakeSplice':
        return {
          label: 'Splice / Speed Manipulation',
          className: 'bg-orange-500/15 text-orange-400 border-orange-500/30',
        };
      default:
        return {
          label: cls,
          className: 'bg-[var(--bg-pill)] text-[var(--text-secondary)] border-[var(--border-subtle)]',
        };
    }
  };

  const manipBadge = getManipulationBadge(manipulation_class);

  const theme = getVerdictTheme(verdict, manipulation_class);
  const VerdictIcon = theme.icon;

  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (scorePct / 100) * circumference;

  const handleCopySummary = () => {
    const text = `Credo Media Verification Report
ID: ${video_id}
Verdict: ${verdict}
Score: ${(credibility_score * 100).toFixed(1)}% Real
Detector agreement: ${(confidence_level * 100).toFixed(1)}%
Source: ${source_url}`;

    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownloadJson = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(scorecard, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `credo_audit_${video_id}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <div className="space-y-6 select-none">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-2">
        <div className="flex flex-wrap items-center gap-3.5">
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight font-display uppercase text-[var(--text-primary)]">
            {developerMode ? 'FORENSIC AUDIT' : 'VERIFICATION'}
          </h1>
          <div className="flex items-center gap-2.5">
            <PlatformBadge urlOrPath={source_url} platform={scorecard.platform} size="md" />
            <span className="font-mono text-xs text-[var(--text-primary)] font-semibold">
              {video_id}
            </span>
            <span className="text-xs text-[var(--text-muted)]">
              {new Date(generated_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}, {new Date(generated_at).toLocaleDateString()}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {source_url.startsWith('http') && (
            <a
              href={source_url}
              target="_blank"
              rel="noopener noreferrer"
              className="p-2 rounded-full bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
              title="Open source video"
              aria-label="Open source"
            >
              <ExternalLink className="w-4 h-4" />
            </a>
          )}

          <button
            onClick={handleCopySummary}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-[var(--accent-lime)]" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copied ? 'Copied' : 'Share'}</span>
          </button>

          <a
            href={`/api/v1/reports/${encodeURIComponent(video_id)}/markdown`}
            download
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
            title="Download the audit as a Markdown report"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Report</span>
          </a>

          {developerMode && (
            <button
              onClick={handleDownloadJson}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold bg-[var(--bg-pill)] hover:bg-[var(--bg-pill-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              title="Export Full JSON Telemetry"
            >
              <FileCode className="w-3.5 h-3.5 text-[var(--accent-orange)]" />
              <span className="font-mono">JSON</span>
            </button>
          )}

          {onRerun && (
            <button
              onClick={() => onRerun(video_id)}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-bold font-display uppercase tracking-wider bg-[var(--accent-lime)] text-on-accent hover:opacity-90 transition-opacity cursor-pointer"
            >
              <RotateCw className="w-3.5 h-3.5" />
              <span>Run Again</span>
            </button>
          )}

        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
        <div className="md:col-span-4 flex items-center justify-center">
          <div className="relative flex items-center justify-center">
            <svg className="w-36 h-36 transform -rotate-90">
              <circle
                cx="72"
                cy="72"
                r={radius}
                className="stroke-[var(--border-subtle)]"
                strokeWidth="10"
                fill="transparent"
              />
              <circle
                cx="72"
                cy="72"
                r={radius}
                stroke={theme.strokeColor}
                strokeWidth="10"
                fill="transparent"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                strokeLinecap="round"
                className="transition-all duration-700 ease-out"
              />
            </svg>

            <div className="absolute flex flex-col items-center justify-center text-center">
              <span className="text-3xl sm:text-4xl font-extrabold text-[var(--text-primary)] font-display tracking-tight">
                {scorePct}%
              </span>
              <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
                {developerMode ? 'Credibility' : 'Authenticity'}
              </span>
            </div>
          </div>
        </div>

        <div className="md:col-span-8 space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <div className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-xs font-bold font-display tracking-wide uppercase ${theme.badgeBg}`}>
              <VerdictIcon className="w-4 h-4" />
              <span>{theme.title}</span>
            </div>
            {manipulation_class && (
              <div className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold font-mono border ${manipBadge.className}`}>
                <Fingerprint className="w-3.5 h-3.5" />
                <span>{manipBadge.label}</span>
              </div>
            )}
          </div>

          <p className="text-sm sm:text-base text-[var(--text-primary)] leading-relaxed font-medium">
            {theme.subtitle}
          </p>

          <div className="flex flex-wrap items-center gap-5 pt-1 text-xs text-[var(--text-secondary)]">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-[var(--accent-lime)]" />
              <span>Advice: <strong className="text-[var(--text-primary)]">{theme.advice}</strong></span>
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--text-muted)]">
              <span>Detector agreement: {(confidence_level * 100).toFixed(0)}%</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
