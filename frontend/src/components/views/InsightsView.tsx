import React from 'react';
import { Eye, Volume2, Scissors, MessageSquare, Keyboard, GitBranch, SlidersHorizontal } from 'lucide-react';

export const InsightsView: React.FC = () => {
  return (
    <div className="space-y-8 select-none animate-fade-in">
      <div>
        <h2 className="text-2xl sm:text-3xl font-extrabold font-display uppercase tracking-tight text-[var(--text-primary)]">
          Credo Methodology & Verification Guide
        </h2>
      </div>

      <section className="space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <div className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-2">
            <div className="flex items-center gap-2.5">
              <Eye className="w-5 h-5 text-[var(--accent-lime)]" />
              <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
                1. Visual Realism & Generative Artifacts
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Samples 6–120 frames with FFmpeg, then measures FFT periodic peaks, Error Level
              Analysis, Laplacian sharpness, high-frequency ratio, blockiness, noise uniformity and
              chroma smoothness. Animation, CGI, standup and gaming capture are format-calibrated:
              the still-image classifier is excluded rather than calling drawn frames synthetic. When
              the optional Hugging Face classifier or the local FaceForensics++ Random Forest is
              active on camera footage, the report records which heads ran and whether their scores
              were corroborated.
            </p>
          </div>

          <div className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-2">
            <div className="flex items-center gap-2.5">
              <Volume2 className="w-5 h-5 text-[var(--accent-orange)]" />
              <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
                2. Acoustic Forensics & Spectral Cutoff
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Analyses the native-rate audio track: STFT high-band energy, the 6–7.8 kHz decay
              ratio and normalized spectral-flux variance. Neural vocoders often leave a cutoff or
              unnaturally stable flux there. The trained Mel-ResNet34 (0.829 accuracy, 0.988
              ROC-AUC) and AASIST (0.955, 0.990) heads run beside those heuristics on the current
              validation split; a codec-band-limited track is reported as inconclusive rather than
              flagged as a vocoder.
            </p>
          </div>

          <div className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-2">
            <div className="flex items-center gap-2.5">
              <Scissors className="w-5 h-5 text-[var(--accent-orange)]" />
              <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
                3. Temporal Splice & A/V Sync
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Frame-to-frame SSIM drops flag hidden cuts and seam transitions, while cross-correlating
              the audio envelope against frame motion yields a sync offset in milliseconds. Deepfake
              swaps commonly surface as boundary flicker or lip/audio lag here.
            </p>
          </div>

          <div className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-2">
            <div className="flex items-center gap-2.5">
              <MessageSquare className="w-5 h-5 text-[var(--accent-lime)]" />
              <h3 className="text-sm font-bold text-[var(--text-primary)] font-display">
                4. Claim & Intent Verification
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Transcribes the speech (faster-whisper locally, OpenAI Whisper, or embedded VTT),
              translates non-English speech to English, and asks a language model whether the
              spoken claims hold up, passing it the measured detector numbers. The title and channel
              are treated as authoritative, so the summary cannot attribute the clip to an unrelated
              show. Choose a local Ollama model, OpenAI,
              Anthropic, or the deterministic offline rule engine. Google Fact Check supplies
              ClaimReview evidence when keyed, and an attributed Wikipedia lookup adds series/channel
              context without being presented as a primary fact-check.
            </p>
          </div>
        </div>
      </section>

      <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-5">
        <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-[var(--accent-lime)]" />
          How a Verdict Is Formed
        </h3>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-x-8 gap-y-5">
          {[
            {
              level: 'Level 0',
              title: 'Ingestion',
              body: 'yt-dlp + ffprobe into the content lake, with duration and size limits enforced before and after download. Local files and uploads bypass those limits.',
            },
            {
              level: 'Level 1',
              title: 'Preprocessing',
              body: 'Keyframes, 16 kHz mono speech, the native-rate audio track, an STFT spectrogram, a 128-band log-mel tensor and the transcript.',
            },
            {
              level: 'Level 2',
              title: 'Detectors',
              body: 'Visual, audio and splice detectors run in a thread pool, then the claim verifier reads the transcript alongside their measured numbers.',
            },
            {
              level: 'Level 3',
              title: 'Fusion',
              body: 'The XGBoost meta-learner (Random Forest fallback) fuses the four signals; the weighted-rule guard takes over when audio coverage is under 50%, splice is unmeasured, the model saturates, or the model disagrees with the rules. Feature contributions explain the result.',
            },
          ].map((step) => (
            <div key={step.level} className="space-y-1">
              <span className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
                {step.level}
              </span>
              <p className="text-sm font-bold text-[var(--text-primary)]">{step.title}</p>
              <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">{step.body}</p>
            </div>
          ))}
        </div>

        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span className="px-2.5 py-1 rounded-full bg-[var(--accent-danger-bg)] text-[var(--accent-danger)] font-semibold">
              HIGH_RISK_MANIPULATED &lt; 0.40
            </span>
            <span className="px-2.5 py-1 rounded-full bg-[var(--accent-orange-bg)] text-[var(--accent-orange)] font-semibold">
              SUSPICIOUS 0.40 – 0.70
            </span>
            <span className="px-2.5 py-1 rounded-full bg-[var(--accent-lime-bg)] text-[var(--accent-lime)] font-semibold">
              CREDIBLE ≥ 0.70
            </span>
          </div>
          <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
            The rule combiner clamps the score to 0.39 when a single modality reports an anomaly of
            0.85 or more, so one strong signal cannot be averaged away.
          </p>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-4">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-[var(--accent-lime)]" />
            What You Can Tune
          </h3>
          <ul className="space-y-2.5 text-xs text-[var(--text-secondary)] leading-relaxed">
            <li>
              <span className="text-[var(--text-primary)] font-semibold">Frame depth</span> — 12,
              30 or 60 sampled frames (6–120 accepted); deeper audits cost more time per scan.
            </li>
            <li>
              <span className="text-[var(--text-primary)] font-semibold">Speech coverage</span> —
              transcribe the first capped window, sample start/middle/end, or the whole track, in
              native script or translated to English.
            </li>
            <li>
              <span className="text-[var(--text-primary)] font-semibold">Ingestion limits</span> —
              maximum duration and download size for remote URLs; set either to unlimited.
            </li>
            <li>
              <span className="text-[var(--text-primary)] font-semibold">Engine and keys</span> —
              local Ollama, OpenAI, Anthropic or offline rules; provider keys are optional and
              stored server-side.
            </li>
            <li>
              <span className="text-[var(--text-primary)] font-semibold">Retention</span> — lake
              media is pruned after 72 hours by default; transcripts, metadata and reports stay.
            </li>
          </ul>
        </section>

        <section className="p-6 rounded-2xl bg-[var(--bg-card)] space-y-4">
          <h3 className="text-sm font-bold text-[var(--text-primary)] uppercase tracking-wider font-mono flex items-center gap-2">
            <Keyboard className="w-4 h-4 text-[var(--accent-lime)]" />
            Keyboard Shortcuts
          </h3>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-3">
            {[
              { label: 'Search / history search', keys: 'Ctrl+K' },
              { label: 'Toggle developer mode', keys: 'D' },
              { label: 'Toggle audit history', keys: 'H' },
              { label: 'Reset to new scan', keys: 'R' },
            ].map((row) => (
              <div key={row.label} className="flex items-center justify-between gap-2">
                <span className="text-xs text-[var(--text-secondary)] font-medium">{row.label}</span>
                <kbd className="shrink-0 px-2.5 py-1 rounded-lg bg-[var(--bg-pill)] text-xs font-mono font-bold text-[var(--text-primary)]">
                  {row.keys}
                </kbd>
              </div>
            ))}
          </div>

          <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
            Shortcuts can be disabled in Settings → Productivity. Esc closes Settings or History,
            or blurs the focused field.
          </p>
        </section>
      </div>

      <p className="text-[11px] text-[var(--text-muted)] leading-relaxed">
        Not yet wired: SyncNet inference, WhisperX forced alignment, a persistent vector index over
        fact-check corpora, and distributed multi-node queueing (the API runs a three-worker local
        pool). STFT median-filter source separation runs, but Demucs is not wired. The Mel-ResNet34,
        AASIST and local visual Random Forest heads now carry measured validation scores; the fusion
        meta-learner and calibrator are still trained on synthetic data, so the fused score is
        descriptive rather than a certified probability.
      </p>
    </div>
  );
};
