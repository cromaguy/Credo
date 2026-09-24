"""Level 1: Preprocessing & Feature Engineering Pipeline."""

import logging

from credo.ingestion.content_lake import ContentLake
from credo.schemas import (
    IngestionResult,
    PreprocessedFeatures,
)

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """Repairs compression damage, isolates speech, and extracts multimodal features."""

    def __init__(self, content_lake: ContentLake | None = None):
        self.content_lake = content_lake or ContentLake()

    def process(self, ingestion: IngestionResult) -> PreprocessedFeatures:
        """Executes full Level 1 feature engineering flow."""
        video_dir = self.content_lake.get_video_dir(ingestion.video_id)
        frames_dir = video_dir / "frames"
        audio_dir = video_dir / "audio"
        frames_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)

        audio_wav_path = audio_dir / "speech_conditioned_16k.wav"
        mel_spec_path = audio_dir / "mel_spectrogram.npy"

        # 1. Conditioned Audio & Frame Generation (real extraction with graceful fallback)
        from credo.preprocessing.media_splitter import extract_conditioned_audio, extract_frames
        from credo.preprocessing.spectrogram import compute_stft_spectrogram

        enhanced_frames = extract_frames(
            video_path=ingestion.local_video_path,
            output_dir=frames_dir,
            fps=2.0,
            max_frames=30,
        )

        extract_conditioned_audio(
            video_path=ingestion.local_video_path,
            output_wav_path=audio_wav_path,
            sample_rate=16000,
        )

        mel_img_path = audio_dir / "mel_spectrogram.png"
        compute_stft_spectrogram(
            wav_path=str(audio_wav_path),
            output_npy_path=str(mel_spec_path),
            output_img_path=str(mel_img_path),
        )

        # 2. Real Transcription (Whisper, VTT subtitles, or segmented metadata text)
        from credo.preprocessing.transcriber import extract_transcript

        transcript_segments, full_text = extract_transcript(
            wav_path=str(audio_wav_path),
            video_dir=video_dir,
            title=ingestion.title or "",
            description=ingestion.description or "",
            duration_s=ingestion.duration_seconds or 30.0,
        )

        return PreprocessedFeatures(
            video_id=ingestion.video_id,
            enhanced_frame_paths=enhanced_frames,
            conditioned_audio_path=str(audio_wav_path),
            mel_spectrogram_path=str(mel_spec_path),
            transcript_segments=transcript_segments,
            full_transcript_text=full_text,
            frame_count=len(enhanced_frames),
            fps=ingestion.fps,
        )
