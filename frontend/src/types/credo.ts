export type PlatformSource = 'youtube' | 'instagram' | 'tiktok' | 'x' | 'unknown';

export type CredibilityVerdict = 'CREDIBLE' | 'SUSPICIOUS' | 'HIGH_RISK_MANIPULATED';

export interface EvidenceItem {
  timestamp_start_s?: number | null;
  timestamp_end_s?: number | null;
  modality: 'visual' | 'audio' | 'text_claim' | 'temporal_splice' | string;
  confidence: number;
  description: string;
}

export interface ClaimVerifierResult {
  claim_confidence: number;
  veracity_label: 'Supported' | 'Refuted' | 'Unrelated' | string;
  retrieved_evidence: string[];
  reasoning_trace: string;
  matched_historical_events: string[];
}

export interface VisualDetectorResult {
  visual_fake_score: number;
  forgery_type: 'Real' | 'FaceSwap' | 'Diffusion_Generated' | 'GAN_Artifact' | string;
  manipulation_mask_paths: string[];
  compression_rate: number;
  suspicious_frame_indices: number[];
}

export interface AudioDetectorResult {
  audio_fake_score: number;
  voice_clone_label: number;
  vocoder_type: string | null;
  spectral_anomaly_freq_khz: number | null;
}

export interface SpliceDetectorResult {
  sync_error_rate: number;
  sync_offset_ms: number;
  sync_measurable?: boolean;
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

export interface TranscriptWord {
  word: string;
  start_ms: number;
  end_ms: number;
  score?: number;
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

export interface FFmpegToolTelemetry {
  name: string;
  available: boolean;
  version: string | null;
  path: string | null;
  ffprobe_path: string | null;
  is_custom: boolean;
  configured_path: string | null;
  source: 'custom_path' | 'portable_local' | 'system_path' | 'auto_discovered' | 'missing' | string;
  capabilities: string[];
}

export interface YtDlpToolTelemetry {
  name: string;
  available: boolean;
  status: 'ready' | 'missing' | string;
  version: string | null;
  max_duration_seconds: number;
  max_download_size_mb: number;
  has_youtube_api_key: boolean;
  capabilities: string[];
}

export interface WhisperToolTelemetry {
  name: string;
  available: boolean;
  status: 'ready' | 'disabled' | 'missing' | string;
  version: string | null;
  asr_enabled: boolean;
  asr_model: string;
  compute_type: string;
  device: string;
  available_models: string[];
  capabilities: string[];
}

export interface OllamaToolTelemetry {
  name: string;
  available: boolean;
  status: 'online' | 'offline_rule_engine' | 'unreachable' | string;
  version: string | null;
  provider: string;
  model: string;
  base_url: string;
  capabilities: string[];
}

export interface CVForensicsToolTelemetry {
  name: string;
  available: boolean;
  status: 'ready' | 'error' | string;
  scipy_version?: string;
  pillow_version?: string;
  numpy_version?: string;
  frame_sample_count?: number;
  capabilities: string[];
}

export interface MLFusionToolTelemetry {
  name: string;
  available: boolean;
  status: 'ready' | 'calibrated_heuristics' | 'error' | string;
  xgboost_version?: string;
  shap_version?: string;
  sklearn_version?: string;
  weights_exist?: boolean;
  weights_path?: string;
  capabilities: string[];
}

export interface SystemToolsTelemetry {
  ffmpeg: FFmpegToolTelemetry;
  ytdlp: YtDlpToolTelemetry;
  whisper: WhisperToolTelemetry;
  ollama: OllamaToolTelemetry;
  cv_forensics: CVForensicsToolTelemetry;
  ml_fusion: MLFusionToolTelemetry;
}
