"""Real transcription engine supporting faster-whisper, Whisper, VTT subtitles, and metadata parsing."""

import logging
import re
from pathlib import Path
from typing import Any, List, Tuple

from credo.config import settings
from credo.errors import PipelineToolError
from credo.schemas import TranscriptSegment, TranscriptWord
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def parse_vtt_subtitles(vtt_path: Path) -> List[TranscriptSegment]:
    """Parses WebVTT subtitle files into timestamped TranscriptSegments."""
    if not vtt_path.exists():
        return []
    segments: List[TranscriptSegment] = []
    lines = vtt_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    timestamp_pattern = re.compile(
        r"(\d{2}:\d{2}:\d{2}\.\d{3}|\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3}|\d{2}:\d{2}\.\d{3})"
    )

    def parse_time(ts_str: str) -> int:
        parts = ts_str.strip().split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(float(h) * 3600000 + float(m) * 60000 + float(s) * 1000)
        elif len(parts) == 2:
            m, s = parts
            return int(float(m) * 60000 + float(s) * 1000)
        return 0

    curr_start, curr_end = 0, 0
    curr_text: List[str] = []

    for line in lines:
        line = line.strip()
        match = timestamp_pattern.search(line)
        if match:
            if curr_text and curr_end > curr_start:
                text_content = " ".join(curr_text).strip()
                words = [
                    TranscriptWord(word=w, start_ms=curr_start, end_ms=curr_end)
                    for w in text_content.split()
                ]
                segments.append(
                    TranscriptSegment(
                        text=text_content, start_ms=curr_start, end_ms=curr_end, words=words
                    )
                )
                curr_text = []
            curr_start = parse_time(match.group(1))
            curr_end = parse_time(match.group(2))
        elif line and not line.startswith("WEBVTT") and not line.isdigit():
            clean_line = re.sub(r"<[^>]+>", "", line)
            if clean_line:
                curr_text.append(clean_line)

    if curr_text and curr_end > curr_start:
        text_content = " ".join(curr_text).strip()
        words = [
            TranscriptWord(word=w, start_ms=curr_start, end_ms=curr_end)
            for w in text_content.split()
        ]
        segments.append(
            TranscriptSegment(text=text_content, start_ms=curr_start, end_ms=curr_end, words=words)
        )

    return segments


def synthesize_transcript(
    title: str = "", description: str = "", duration_s: float = 30.0
) -> Tuple[List[TranscriptSegment], str]:
    """Builds a timestamped transcript from metadata text when no speech audio can be read."""
    text_source = f"{title}. {description}".strip()
    if not text_source or text_source == ".":
        text_source = "Uncaptioned media recording."

    sentences = [s.strip() for s in re.split(r"[.!?]+", text_source) if s.strip()]
    if not sentences:
        sentences = [text_source]

    duration_ms = int(max(1.0, duration_s) * 1000)
    step_ms = duration_ms // len(sentences)
    segments: List[TranscriptSegment] = []

    for idx, sentence in enumerate(sentences):
        seg_start = idx * step_ms
        seg_end = min(duration_ms, (idx + 1) * step_ms)
        words_list = sentence.split()
        word_step = (seg_end - seg_start) // max(1, len(words_list))

        words = [
            TranscriptWord(
                word=w,
                start_ms=seg_start + w_i * word_step,
                end_ms=seg_start + (w_i + 1) * word_step,
            )
            for w_i, w in enumerate(words_list)
        ]
        segments.append(
            TranscriptSegment(text=sentence, start_ms=seg_start, end_ms=seg_end, words=words)
        )

    full_text = " ".join(s.text for s in segments)
    return segments, full_text


def _load_faster_whisper(model_size: str, compute_type: str, device: str) -> Any:
    """Loads one CTranslate2 model per process and reuses it across scans."""
    if device == "cpu" and model_size in ("medium", "large", "large-v2", "large-v3"):
        logger.warning(
            f"Model size '{model_size}' is too heavy for CPU execution. Calibrating to 'base'."
        )
        model_size = "base"

    key = (model_size, compute_type, device)
    if key not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        logger.info(f"Loading faster-whisper model '{model_size}' ({compute_type} on {device})...")
        _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[key]


MAX_ASR_AUDIO_DURATION_S = 120.0  # Cap speech transcription to the first 2 minutes for speed


def transcribe_with_faster_whisper(
    wav_path: str, model_size: str = "base", compute_type: str = "int8", device: str = "cpu"
) -> List[TranscriptSegment]:
    """Transcribes 16kHz speech with a local faster-whisper model, including word timings."""
    import numpy as np
    import scipy.io.wavfile as wavfile

    sample_rate, audio = wavfile.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    max_samples = int(sample_rate * MAX_ASR_AUDIO_DURATION_S)
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    audio = audio.astype(np.float32) / 32768.0

    model = _load_faster_whisper(model_size, compute_type, device)
    segment_iter, _info = model.transcribe(
        audio, beam_size=1, vad_filter=True, word_timestamps=True
    )

    segments: List[TranscriptSegment] = []
    for segment in segment_iter:
        text = segment.text.strip()
        if not text:
            continue
        words = [
            TranscriptWord(
                word=word.word.strip(),
                start_ms=int(word.start * 1000),
                end_ms=int(word.end * 1000),
                score=round(float(word.probability), 3),
            )
            for word in (segment.words or [])
            if word.word.strip()
        ]
        segments.append(
            TranscriptSegment(
                text=text,
                start_ms=int(segment.start * 1000),
                end_ms=int(segment.end * 1000),
                words=words,
            )
        )

    return segments


def extract_transcript(
    wav_path: str, video_dir: Path, title: str = "", description: str = "", duration_s: float = 30.0
) -> Tuple[List[TranscriptSegment], str, str]:
    """
    Extracts speech transcripts from local VTT subtitles, a local faster-whisper model,
    or metadata statements, returning the segments, full text and the source used.
    Enforces a strict 40s timeout so downloads or slow inference never stall the scan.
    """
    vtt_files = list(video_dir.glob("*.vtt"))
    if vtt_files:
        segments = parse_vtt_subtitles(vtt_files[0])
        if segments:
            full_text = " ".join(s.text for s in segments)
            return segments, full_text, "vtt"

    if not settings.asr_enabled:
        segments, full_text = synthesize_transcript(title, description, duration_s)
        return segments, full_text, "metadata"

    import concurrent.futures

    try:
        logger.info(f"Running local ASR on {wav_path} ({settings.asr_model})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                transcribe_with_faster_whisper,
                wav_path,
                model_size=settings.asr_model,
                compute_type=settings.asr_compute_type,
            )
            segments = future.result(timeout=40.0)
    except concurrent.futures.TimeoutError as e:
        record_tool_run("whisper", False, "ASR timed out after 40s")
        raise PipelineToolError(
            "faster-whisper",
            "Speech transcription timed out after 40s. Use a smaller model or turn off "
            "local speech-to-text in Settings -> Analysis.",
            stage="level_1_preprocessing",
        ) from e
    except Exception as e:
        record_tool_run("whisper", False, f"ASR unavailable: {e}")
        raise PipelineToolError(
            "faster-whisper",
            f"Speech transcription failed: {e}. Check the transcription model in "
            "Settings -> Analysis.",
            stage="level_1_preprocessing",
        ) from e

    if not segments:
        logger.warning(f"No speech detected by local ASR in {wav_path}.")
        record_tool_run("whisper", True, "ASR ran but detected no speech")
        return [], "", "none"

    full_text = " ".join(s.text for s in segments)
    record_tool_run("whisper", True, f"Transcribed {len(segments)} speech segments")
    return segments, full_text, "asr"
