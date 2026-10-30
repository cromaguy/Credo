"""Level 1: Preprocessing & Feature Engineering Pipeline."""

import json
import logging

from credo.config import settings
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

        from credo.preprocessing.media_splitter import extract_conditioned_audio, extract_frames
        from credo.preprocessing.spectrogram import compute_stft_spectrogram

        frame_budget = max(6, min(120, settings.frame_sample_count))
        duration_s = float(ingestion.duration_seconds or 0.0)
        sampling_fps = min(2.0, frame_budget / duration_s) if duration_s > 0 else 2.0

        enhanced_frames = extract_frames(
            video_path=ingestion.local_video_path,
            output_dir=frames_dir,
            fps=sampling_fps,
            max_frames=frame_budget,
            duration_s=duration_s or None,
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

        from credo.preprocessing.transcriber import extract_transcript

        transcript_segments, full_text, transcript_source = extract_transcript(
            wav_path=str(audio_wav_path),
            video_dir=video_dir,
            title=ingestion.title or "",
            description=ingestion.description or "",
            duration_s=ingestion.duration_seconds or 30.0,
        )

        try:
            (video_dir / "transcript.json").write_text(
                json.dumps(
                    {
                        "source": transcript_source,
                        "full_text": full_text,
                        "segments": [segment.model_dump() for segment in transcript_segments],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"Could not persist transcript for {ingestion.video_id}: {e}")

        return PreprocessedFeatures(
            video_id=ingestion.video_id,
            enhanced_frame_paths=enhanced_frames,
            conditioned_audio_path=str(audio_wav_path),
            mel_spectrogram_path=str(mel_spec_path),
            transcript_segments=transcript_segments,
            full_transcript_text=full_text,
            transcript_source=transcript_source,
            frame_count=len(enhanced_frames),
            fps=ingestion.fps,
            sampling_fps=round(sampling_fps, 6),
        )
