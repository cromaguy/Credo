"""Pydantic data schemas defining data contracts across Credo pipeline levels."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PlatformSource(str, Enum):
    YOUTUBE = "youtube"
    INSTAGRAM = "instagram"
    TIKTOK = "tiktok"
    X = "x"
    UNKNOWN = "unknown"


class CredibilityVerdict(str, Enum):
    CREDIBLE = "CREDIBLE"
    SUSPICIOUS = "SUSPICIOUS"
    HIGH_RISK_MANIPULATED = "HIGH_RISK_MANIPULATED"


class IngestionResult(BaseModel):
    """Level 0: Output from the Multimodal Ingestion Broker."""

    video_id: str
    source_url: str
    platform: PlatformSource
    local_video_path: str
    title: str | None = None
    description: str | None = None
    upload_timestamp: str | None = None
    uploader: str | None = None
    duration_seconds: float = 0.0
    resolution: str | None = None
    fps: float = 30.0
    bitrate_kbps: float | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptWord(BaseModel):
    word: str
    start_ms: int
    end_ms: int
    score: float = 1.0
    phonemes: list[dict[str, Any]] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    text: str
    start_ms: int
    end_ms: int
    words: list[TranscriptWord] = Field(default_factory=list)
    language: str | None = None


class PreprocessedFeatures(BaseModel):
    """Level 1: Output from Preprocessing & Feature Engineering."""

    video_id: str
    enhanced_frame_paths: list[str] = Field(default_factory=list)
    conditioned_audio_path: str | None = None
    native_audio_path: str | None = None
    mel_spectrogram_path: str | None = None
    mel_filterbank_path: str | None = None
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)
    full_transcript_text: str = ""
    transcript_source: str = "asr"
    clip_embeddings_path: str | None = None
    vocals_audio_path: str | None = None
    background_audio_path: str | None = None
    frame_count: int = 0
    fps: float = 30.0
    sampling_fps: float = 2.0


class ClaimVerifierResult(BaseModel):
    """Level 2.1: Claim & Intent Verifier output."""

    claim_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="1.0 = verified credible, 0.0 = refuted"
    )
    veracity_label: str = Field(
        ..., description="Supported, Refuted, Unrelated, or Not applicable for fiction"
    )
    content_type: str = Field(
        default="factual_claim",
        description=(
            "Detected format, e.g. animation_entertainment, standup_entertainment, "
            "satire_or_parody, comedy_entertainment, film_entertainment, music_entertainment, "
            "gaming_entertainment, sports_entertainment, factual_news_or_claim, "
            "educational_content, podcast_interview, vlog, tech_review, reaction_video, "
            "commentary, diy_tutorial, fitness_content, food_content, dance_performance, "
            "fashion_beauty, trailer, advertisement, malicious_deception, or general_video"
        ),
    )
    is_satire_or_entertainment: bool = Field(
        default=False,
        description=(
            "True if the content is creative entertainment or performance (animation, "
            "standup, satire, comedy, film, music, gaming, dance or trailer)"
        ),
    )
    content_summary: str = Field(
        default="",
        description="Human-readable explanation of video content, creator intent, and narrative",
    )
    retrieved_evidence: list[str] = Field(default_factory=list)
    reasoning_trace: str = ""
    matched_historical_events: list[str] = Field(default_factory=list)


class FrameInspection(BaseModel):
    """Per-frame record of what the visual detector measured and decided."""

    index: int
    filename: str = ""
    timestamp_s: float | None = None
    fake_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    heuristic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    model_fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    model_label: str | None = None
    fft_anomaly: float = 0.0
    ela_score: float = 0.0
    compression_rate: float = 0.0
    sharpness: float = 0.0
    high_frequency_ratio: float = 0.0
    chroma_smoothness: float = 0.0
    noise_uniformity: float = 0.0
    blockiness: float = 0.0
    verdict: str = Field(
        default="inconclusive", description="natural, inconclusive, suspicious or synthetic"
    )
    reasons: list[str] = Field(default_factory=list)


class VisualDetectorResult(BaseModel):
    """Level 2.2: Visual Forgeries Detector output."""

    visual_fake_score: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of synthetic generation"
    )
    forgery_type: str = Field(
        default="Real",
        description=(
            "Real, Compression_Inconsistency, Diffusion_Generated, GAN_Artifact, "
            "Animated_Medium, or Inconclusive when the still-image classifier is not corroborated"
        ),
    )
    manipulation_mask_paths: list[str] = Field(default_factory=list)
    compression_rate: float = 0.0
    suspicious_frame_indices: list[int] = Field(default_factory=list)
    # How the score was produced, so a heuristic-only run is never presented as
    # a model verdict. ``mode`` is "hybrid_model" only when the learned
    # classifier actually scored every usable frame.
    mode: str = "heuristic"
    model_id: str | None = None
    model_error: str | None = None
    frame_inspections: list[FrameInspection] = Field(default_factory=list)
    signal_summary: dict[str, float] = Field(default_factory=dict)


class AudioDetectorResult(BaseModel):
    """Level 2.3: Audio Forgeries Detector output."""

    audio_fake_score: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of voice clone or synthetic speech"
    )
    voice_clone_label: int = Field(default=0, description="0 = Genuine human, 1 = Cloned/Synthetic")
    vocoder_type: str | None = None
    spectral_anomaly_freq_khz: float | None = None
    mode: str = "heuristic"
    model_id: str | None = None
    model_fake_probability: float | None = None
    vocals_audio_path: str | None = None
    background_audio_path: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class SpliceDetectorResult(BaseModel):
    """Level 2.4: Temporal & Spatial Splice Detector output."""

    sync_error_rate: float = Field(
        ..., ge=0.0, le=1.0, description="Severity of audio-video desync"
    )
    sync_offset_ms: int = Field(
        default=0, description="Measured temporal lag between audio and visual speech"
    )
    sync_measurable: bool = Field(
        default=True, description="False when frame sampling is too sparse to resolve a lag"
    )
    cuts_measurable: bool = Field(
        default=True, description="False when frame sampling is too sparse to detect cuts"
    )
    ssim_drop_flag: bool = Field(
        default=False, description="True if sharp spatial cuts were detected"
    )
    cut_timestamps_seconds: list[float] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DetectorResults(BaseModel):
    """Level 2: Aggregated results across all 4 forensic branches."""

    claim: ClaimVerifierResult
    visual: VisualDetectorResult
    audio: AudioDetectorResult
    splice: SpliceDetectorResult


class EvidenceItem(BaseModel):
    """Itemized forensic evidence trail component."""

    timestamp_start_s: float | None = None
    timestamp_end_s: float | None = None
    modality: str  # "visual", "audio", "text_claim", "temporal_splice"
    confidence: float
    score_label: str = "confidence"
    description: str


class ContentMetadata(BaseModel):
    """Source content details captured during ingestion."""

    title: str | None = None
    uploader: str | None = None
    description: str | None = None
    duration_seconds: float = 0.0
    resolution: str | None = None
    fps: float = 30.0
    platform: PlatformSource = PlatformSource.UNKNOWN


class TranscriptPayload(BaseModel):
    """Speech transcript produced for the audited video."""

    language: str | None = None
    source: str = "asr"
    segments: list[TranscriptSegment] = Field(default_factory=list)
    full_text: str = ""
    word_count: int = 0


class TrustScoreCard(BaseModel):
    """Level 3: Final Synthesis & Interpretation Report."""

    video_id: str
    source_url: str
    credibility_score: float = Field(
        ..., ge=0.0, le=1.0, description="1.0 = Highly Credible, 0.0 = Manipulated/Fake"
    )
    verdict: CredibilityVerdict
    confidence_level: float = Field(..., ge=0.0, le=1.0)
    shap_attributions: dict[str, float] = Field(default_factory=dict)
    detector_breakdown: dict[str, Any] = Field(default_factory=dict)
    evidence_trail: list[EvidenceItem] = Field(default_factory=list)
    platform: PlatformSource = PlatformSource.UNKNOWN
    manipulation_class: str | None = None
    generated_at: str
    run_id: str | None = None
    content: ContentMetadata | None = None
    transcript: TranscriptPayload | None = None
