export type PlatformSource = 'youtube' | 'instagram' | 'tiktok' | 'x' | 'unknown';

export type CredibilityVerdict = 'CREDIBLE' | 'SUSPICIOUS' | 'HIGH_RISK_MANIPULATED';

export interface EvidenceItem {
  timestamp_start_s?: number | null;
  timestamp_end_s?: number | null;
  modality: 'visual' | 'audio' | 'text_claim' | 'temporal_splice' | string;
  confidence: number;
  score_label?: string;
  description: string;
}

export interface ClaimVerifierResult {
  claim_confidence: number;
  veracity_label: 'Supported' | 'Refuted' | 'Unrelated' | string;
  content_type?: string;
  is_satire_or_entertainment?: boolean;
  content_summary?: string;
  retrieved_evidence: string[];
  reasoning_trace: string;
  matched_historical_events: string[];
}

export interface FrameInspection {
  index: number;
  filename?: string;
  timestamp_s?: number | null;
  fake_probability: number;
  heuristic_score?: number;
  model_fake_probability?: number | null;
  model_label?: string | null;
  fft_anomaly?: number;
  ela_score?: number;
  compression_rate?: number;
  sharpness?: number;
  high_frequency_ratio?: number;
  chroma_smoothness?: number;
  noise_uniformity?: number;
  blockiness?: number;
  verdict?: string;
  reasons?: string[];
}

export interface VisualDetectorResult {
  visual_fake_score: number;
  forgery_type: 'Real' | 'FaceSwap' | 'Diffusion_Generated' | 'GAN_Artifact' | string;
  manipulation_mask_paths: string[];
  compression_rate: number;
  suspicious_frame_indices: number[];
  mode?: 'heuristic' | 'hybrid_model' | string;
  model_id?: string | null;
  model_fake_probability?: number | null;
  model_error?: string | null;
  frame_inspections?: FrameInspection[];
  signal_summary?: Record<string, number>;
}

export interface AudioDetectorResult {
  audio_fake_score: number;
  voice_clone_label: number;
  vocoder_type: string | null;
  spectral_anomaly_freq_khz: number | null;
  mode?: string;
  model_id?: string | null;
  model_fake_probability?: number | null;
  vocals_audio_path?: string | null;
  background_audio_path?: string | null;
  metrics?: Record<string, number>;
  reasons?: string[];
}

export interface SpliceDetectorResult {
  sync_error_rate: number;
  sync_offset_ms: number;
  sync_measurable?: boolean;
  cuts_measurable?: boolean | null;
  ssim_drop_flag: boolean;
  cut_timestamps_seconds: number[];
}

export interface DetectorBreakdown {
  claim_verifier: ClaimVerifierResult;
  visual_detector: VisualDetectorResult;
  audio_detector: AudioDetectorResult;
  splice_detector: SpliceDetectorResult;
}

export interface ContentMetadata {
  title?: string | null;
  uploader?: string | null;
  description?: string | null;
  duration_seconds?: number;
  resolution?: string | null;
  fps?: number;
  platform?: PlatformSource;
}

export interface TranscriptPhoneme {
  phoneme: string;
  start_ms: number;
  end_ms: number;
  score?: number;
}

export interface TranscriptWord {
  word: string;
  start_ms: number;
  end_ms: number;
  score?: number;
  phonemes?: TranscriptPhoneme[];
}

export interface TranscriptSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  words?: TranscriptWord[];
}

export interface TranscriptPayload {
  language?: string | null;
  source?: string;
  segments: TranscriptSegment[];
  full_text?: string;
  word_count?: number;
}

export interface TrustScoreCard {
  video_id: string;
  source_url: string;
  credibility_score: number;
  verdict: CredibilityVerdict;
  confidence_level: number;
  shap_attributions: Record<string, number>;
  detector_breakdown: DetectorBreakdown;
  evidence_trail: EvidenceItem[];
  platform: PlatformSource;
  generated_at: string;
  manipulation_class?: string;
  content?: ContentMetadata | null;
  transcript?: TranscriptPayload | null;
}

export interface ReportSummary {
  video_id: string;
  title?: string | null;
  source_url: string;
  platform: PlatformSource;
  credibility_score: number;
  verdict: CredibilityVerdict;
  confidence_level: number;
  generated_at: string;
}

export interface JobProgress {
  level: number;
  stage: string;
  message: string;
  percent: number;
  video_id?: string;
}

export interface VerificationJob {
  job_id: string;
  source_url: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  created_at: string;
  updated_at: string;
  progress: JobProgress;
  scorecard: TrustScoreCard | null;
  error: string | null;
}

export interface LLMConfig {
  provider: 'ollama' | 'offline' | 'openai' | 'anthropic' | 'custom_openai';
  model?: string;
  base_url?: string;
  api_key?: string;
  /** Per-provider credentials so OpenAI and Anthropic do not share one key. */
  cloud_api_keys?: Partial<Record<'openai' | 'anthropic', string>>;
  /** Per-provider model choice, kept separately for the same reason. */
  cloud_models?: Partial<Record<'openai' | 'anthropic', string>>;
  /** Hugging Face Local on-device model target */
  hf_model?: string;
  auto_fallback?: boolean;
}

export interface OllamaStatus {
  status: 'running' | 'stopped' | 'error';
  running: boolean;
  base_url: string;
  version: string | null;
  models: string[];
  model_count?: number;
  message: string;
}

/** One background model download tracked by the backend. */
export interface OllamaPull {
  model: string;
  state: 'pulling' | 'success' | 'error' | 'cancelled';
  status?: string | null;
  percent?: number | null;
  completed?: number;
  total?: number;
  message?: string | null;
  started_at?: string;
  updated_at?: string;
}

/** Real model names from the public Ollama library. */
export interface OllamaCatalog {
  status: 'ok' | 'error';
  models: string[];
  matched: number;
  library_size: number;
  source: string;
  message: string;
}

export interface ToolRunHistoryItem {
  at: string;
  ok: boolean;
  message?: string | null;
}

/** Real run outcomes recorded by the pipeline, not just an import check. */
export interface ToolRunStatus {
  tool?: string;
  status: 'never_run' | 'working' | 'failing';
  runs: number;
  successes: number;
  failures: number;
  last_run_at: string | null;
  last_ok_at: string | null;
  last_ok: boolean | null;
  last_error: string | null;
  last_message: string | null;
  history?: ToolRunHistoryItem[];
}

export interface FFmpegToolTelemetry {
  name: string;
  available: boolean;
  version: string | null;
  path: string | null;
  ffprobe_path: string | null;
  is_custom: boolean;
  configured_path: string | null;
  configured?: boolean;
  status?: 'ready' | 'misconfigured' | 'missing' | string;
  message?: string;
  source: 'custom_path' | 'portable_local' | 'system_path' | 'auto_discovered' | 'missing' | string;
  last_run?: ToolRunStatus;
  ffprobe_last_run?: ToolRunStatus;
  capabilities: string[];
}

export interface YtDlpToolTelemetry {
  name: string;
  available: boolean;
  configured?: boolean;
  status: 'ready' | 'missing' | string;
  version: string | null;
  message?: string;
  max_duration_seconds: number;
  max_download_size_mb: number;
  has_youtube_api_key: boolean;
  last_run?: ToolRunStatus;
  capabilities: string[];
}

export interface SupportedLanguageItem {
  code: string;
  name: string;
}

export interface TranscriptionConfig {
  enabled: boolean;
  provider: 'faster-whisper' | 'openai' | 'subtitles';
  model: string;
  language: string;
  task: 'transcribe' | 'translate';
  auto_fallback: boolean;
  fallback_provider: 'openai' | 'subtitles' | 'none';
  duration_mode?: 'capped' | 'smart_sample' | 'full';
  max_duration_seconds?: number;
  available_duration_modes?: string[];
  available_models?: string[];
  available_providers?: string[];
  available_tasks?: string[];
  supported_languages?: SupportedLanguageItem[];
}

export interface TranslationConfig {
  enabled: boolean;
  provider: 'indictrans2' | 'google-translate' | 'local-model' | 'whisper' | 'none' | string;
  source_language: string;
  target_language: string;
  auto_fallback: boolean;
  fallback_provider: 'google-translate' | 'whisper' | 'none' | string;
  smart_multilingual?: boolean;
  available_providers?: string[];
  available_fallback_providers?: string[];
  supported_languages?: SupportedLanguageItem[];
}

export interface WhisperToolTelemetry {
  name: string;
  available: boolean;
  configured?: boolean;
  status: 'ready' | 'disabled' | 'missing' | 'misconfigured' | string;
  version: string | null;
  message?: string;
  asr_enabled: boolean;
  asr_provider?: string;
  asr_model: string;
  asr_language?: string;
  asr_task?: string;
  auto_fallback?: boolean;
  fallback_provider?: string;
  compute_type: string;
  device: string;
  available_models: string[];
  last_run?: ToolRunStatus;
  capabilities: string[];
}

export interface VisionModelTelemetry {
  enabled: boolean;
  installed: boolean;
  model_id: string;
  model_cached: boolean;
  torch_version?: string | null;
  transformers_version?: string | null;
  mode: 'heuristic' | 'hybrid_model' | string;
  message: string;
}

export interface CVForensicsToolTelemetry {
  name: string;
  available: boolean;
  configured?: boolean;
  status: 'ready' | 'error' | string;
  scipy_version?: string;
  pillow_version?: string;
  numpy_version?: string;
  frame_sample_count?: number;
  vision_model?: VisionModelTelemetry;
  last_run?: ToolRunStatus;
  capabilities: string[];
}

export interface SystemToolsTelemetry {
  ffmpeg: FFmpegToolTelemetry;
  ytdlp: YtDlpToolTelemetry;
  whisper: WhisperToolTelemetry;
  cv_forensics: CVForensicsToolTelemetry;
}

export type LogLevel = 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' | 'CRITICAL';

export interface RuntimeLogEntry {
  id: number;
  timestamp: string;
  level: LogLevel;
  logger: string;
  message: string;
  module?: string;
  line?: number;
  thread?: string;
  traceback?: string | null;
  source?: 'backend' | 'browser';
}

export interface RuntimeLogsResponse {
  entries: RuntimeLogEntry[];
  total: number;
  matched: number;
  latest_id: number;
  counts: Record<string, number>;
}

export type DependencyStatus =
  | 'up_to_date'
  | 'update_available'
  | 'missing'
  | 'queued'
  | 'downloading'
  | 'installing'
  | 'failed'
  | 'success';

export interface DependencyItem {
  id: string;
  name: string;
  category: string;
  category_label: string;
  origin: string;
  importance: 'critical' | 'recommended' | 'optional';
  description: string;
  homepage: string;
  installed_version: string | null;
  latest_version: string;
  status: DependencyStatus;
  status_message: string;
  can_update: boolean;
}

export interface UpdatesSummary {
  total: number;
  up_to_date: number;
  updates_available: number;
  missing: number;
  in_progress: number;
}

export interface BatchProgress {
  status: 'idle' | 'in_progress' | 'completed' | 'error';
  current_step: number;
  total_steps: number;
  active_id?: string | null;
  active_name?: string | null;
  active_percent: number;
  overall_percent: number;
  message?: string;
  completed_items?: string[];
  failed_items?: string[];
}

export interface UpdatesResponse {
  status: string;
  last_checked: string;
  summary: UpdatesSummary;
  items: DependencyItem[];
  batch_progress?: BatchProgress;
}
