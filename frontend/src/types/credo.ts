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
