"""Level 1: Preprocessing & Feature Engineering Pipeline."""

import json
import logging
from typing import Callable, Optional

from credo.config import TranscriptionRuntimeConfig, settings
from credo.ingestion.content_lake import ContentLake
from credo.schemas import (
    IngestionResult,
    PreprocessedFeatures,
)

logger = logging.getLogger(__name__)


class ScanCancelledException(Exception):
    """Raised when an active verification scan has been cancelled by the user."""

    pass


class PreprocessingPipeline:
    """Repairs compression damage, isolates speech, and extracts multimodal features."""

    def __init__(self, content_lake: ContentLake | None = None):
        self.content_lake = content_lake or ContentLake()

    def process(
        self,
        ingestion: IngestionResult,
        notify_fn: Optional[Callable[[int, str, str, int], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        asr_config: Optional[TranscriptionRuntimeConfig] = None,
    ) -> PreprocessedFeatures:
        """Executes full Level 1 feature engineering flow with sub-level progress events."""
        if is_cancelled and is_cancelled():
            raise ScanCancelledException("Verification job cancelled before Level 1 processing.")

        video_dir = self.content_lake.get_video_dir(ingestion.video_id)
        frames_dir = video_dir / "frames"
        audio_dir = video_dir / "audio"
        frames_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)

        audio_wav_path = audio_dir / "speech_conditioned_16k.wav"
        native_wav_path = audio_dir / "forensic_native.wav"
        mel_spec_path = audio_dir / "mel_spectrogram.npy"

        from credo.preprocessing.media_splitter import (
            extract_conditioned_audio,
            extract_frames,
            extract_native_audio,
        )
        from credo.preprocessing.mel_filterbank import compute_and_save_mel_filterbank
        from credo.preprocessing.spectrogram import compute_stft_spectrogram

        frame_budget = max(6, min(120, settings.frame_sample_count))
        duration_s = float(ingestion.duration_seconds or 0.0)
        sampling_fps = min(2.0, frame_budget / duration_s) if duration_s > 0 else 2.0

        if notify_fn:
            notify_fn(1, "preprocessing", "Extracting keyframes across video duration...", 20)

        enhanced_frames = extract_frames(
            video_path=ingestion.local_video_path,
            output_dir=frames_dir,
            fps=sampling_fps,
            max_frames=frame_budget,
            duration_s=duration_s or None,
        )

        if is_cancelled and is_cancelled():
            raise ScanCancelledException("Verification job cancelled during frame extraction.")

        asr_cfg = asr_config
        if asr_cfg is None:
            from credo.config import snapshot_transcription_config

            asr_cfg = snapshot_transcription_config()

        duration_mode = getattr(asr_cfg, "duration_mode", "capped")
        if duration_mode in ("full", "smart_sample"):
            audio_max_duration_s = None
        else:
            cap_limit = getattr(asr_cfg, "max_duration_seconds", 120) or 120
            audio_max_duration_s = float(max(60, cap_limit))

        if notify_fn:
            notify_fn(1, "preprocessing", "Conditioning and isolating 16kHz speech audio...", 25)

        extract_conditioned_audio(
            video_path=ingestion.local_video_path,
            output_wav_path=audio_wav_path,
            sample_rate=16000,
            max_duration_s=audio_max_duration_s,
        )

        if is_cancelled and is_cancelled():
            raise ScanCancelledException("Verification job cancelled during audio conditioning.")

        # The 16 kHz track above is for ASR. Steganalysis needs the decoder's own
        # output, because resampling to 16 kHz erases the evidence above 8 kHz.
        extract_native_audio(
            video_path=ingestion.local_video_path,
            output_wav_path=native_wav_path,
            max_duration_s=audio_max_duration_s,
        )

        if notify_fn:
            notify_fn(
                1,
                "preprocessing",
                "Computing STFT mel-spectrogram & frequency power spectrum...",
                30,
            )

        mel_img_path = audio_dir / "mel_spectrogram.png"
        compute_stft_spectrogram(
            wav_path=str(audio_wav_path),
            output_npy_path=str(mel_spec_path),
            output_img_path=str(mel_img_path),
        )

        # The heuristic detector reads the STFT view above; this tensor is the input
        # convention a learned audio head expects, so it is extracted once per scan
        # and cached rather than recomputed when one is added.
        mel_bank_path = audio_dir / "mel_filterbank_128.npy"
        compute_and_save_mel_filterbank(
            wav_path=str(audio_wav_path),
            output_path=mel_bank_path,
        )

        if is_cancelled and is_cancelled():
            raise ScanCancelledException(
                "Verification job cancelled during spectrogram generation."
            )

        if notify_fn:
            notify_fn(1, "preprocessing", "Running speech transcription & alignment...", 35)

        from credo.preprocessing.transcriber import extract_transcript

        transcript_segments, full_text, transcript_source = extract_transcript(
            wav_path=str(audio_wav_path),
            video_dir=video_dir,
            title=ingestion.title or "",
            description=ingestion.description or "",
            duration_s=ingestion.duration_seconds or 30.0,
            config=asr_cfg,
        )

        if is_cancelled and is_cancelled():
            raise ScanCancelledException("Verification job cancelled during transcription.")

        # Level 1.5: Multilingual Normalization & Translation to English
        if getattr(settings, "translation_enabled", True) and full_text.strip():
            if notify_fn:
                notify_fn(1, "preprocessing", "Translating transcript to English...", 38)
            try:
                from credo.preprocessing.translator import TranslationDispatcher

                dispatcher = TranslationDispatcher(
                    provider=getattr(settings, "translation_provider", "google-translate"),
                    source_lang=getattr(settings, "translation_source_language", "auto"),
                    target_lang=getattr(settings, "translation_target_language", "en"),
                    auto_fallback=bool(getattr(settings, "translation_auto_fallback", True)),
                    fallback_provider=getattr(settings, "translation_fallback_provider", "whisper"),
                )
                detected_lang = getattr(asr_cfg, "language", "auto")
                if not getattr(settings, "translation_smart_multilingual", True):
                    if (not detected_lang or detected_lang in ("auto", "none")) and transcript_segments:
                        seg_lang = getattr(transcript_segments[0], "language", None)
                        if seg_lang:
                            detected_lang = seg_lang
                trans_segments, trans_text, trans_source = dispatcher.translate(
                    segments=transcript_segments,
                    full_text=full_text,
                    detected_language=detected_lang,
                )
                if trans_text and trans_source not in ("none", "degraded_passthrough"):
                    full_text = trans_text
                    transcript_segments = trans_segments
                    transcript_source = f"{transcript_source}+{trans_source}"
            except Exception as trans_err:
                logger.warning(f"Translation stage encountered error: {trans_err}; keeping original text.")

        if is_cancelled and is_cancelled():
            raise ScanCancelledException("Verification job cancelled after translation.")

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

        vocals_path = None
        bg_path = None
        try:
            from credo.preprocessing.media_splitter import separate_speech_sources

            v_wav = audio_dir / "vocals.wav"
            b_wav = audio_dir / "background.wav"
            if not (v_wav.exists() and b_wav.exists() and v_wav.stat().st_size > 1024 and b_wav.stat().st_size > 1024):
                separate_speech_sources(str(audio_wav_path), v_wav, b_wav)
            vocals_path = str(v_wav)
            bg_path = str(b_wav)
        except Exception as sep_err:
            logger.debug("Source separation skipped: %s", sep_err)

        emb_path = None
        try:
            from credo.detectors.rag.multimodal_embeddings import get_multimodal_embedder

            embedder = get_multimodal_embedder()
            saved_emb = embedder.save_embeddings(
                output_dir=video_dir,
                text=full_text or ingestion.title or "",
                frame_paths=enhanced_frames,
            )
            if saved_emb:
                emb_path = str(saved_emb)
        except Exception as emb_err:
            logger.debug("Embeddings save skipped: %s", emb_err)

        return PreprocessedFeatures(
            video_id=ingestion.video_id,
            enhanced_frame_paths=enhanced_frames,
            conditioned_audio_path=str(audio_wav_path),
            native_audio_path=str(native_wav_path),
            mel_spectrogram_path=str(mel_spec_path),
            mel_filterbank_path=str(mel_bank_path),
            transcript_segments=transcript_segments,
            full_transcript_text=full_text,
            transcript_source=transcript_source,
            clip_embeddings_path=emb_path,
            vocals_audio_path=vocals_path,
            background_audio_path=bg_path,
            frame_count=len(enhanced_frames),
            fps=ingestion.fps,
            sampling_fps=round(sampling_fps, 6),
        )
