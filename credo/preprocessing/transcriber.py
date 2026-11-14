"""Real transcription engine supporting faster-whisper, OpenAI Cloud Whisper, VTT subtitles, and metadata parsing."""

import concurrent.futures
import logging
import re
from pathlib import Path
from typing import Any, List, Tuple

from credo.config import TranscriptionRuntimeConfig, settings
from credo.errors import PipelineToolError
from credo.schemas import TranscriptSegment, TranscriptWord
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
MAX_ASR_AUDIO_DURATION_S = 120.0  # Cap speech transcription to the first 2 minutes for speed


def resolve_auto_asr_model(
    device: str = "cpu", duration_s: float = 30.0, compute_type: str = "int8"
) -> str:
    """Determines the optimal Whisper model dynamically based on hardware and audio duration."""
    import os

    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if vram_gb >= 5.5:
                    return "turbo"
                elif vram_gb >= 2.5:
                    return "small"
                return "base"
        except Exception as e:
            logger.debug(f"CUDA VRAM probe failed ({e}); defaulting to turbo.")
            return "turbo"

    cpu_cores = os.cpu_count() or 4
    if cpu_cores >= 8 and duration_s <= 180.0:
        return "turbo"
    elif cpu_cores >= 4:
        return "small"
    return "base"


def _describe_error(error: BaseException) -> str:
    """Returns a non-empty reason, since TimeoutError and friends stringify to ''."""
    message = str(error).strip()
    if message:
        return message
    if isinstance(error, concurrent.futures.TimeoutError):
        return "timed out"
    return type(error).__name__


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
    if model_size == "auto":
        model_size = resolve_auto_asr_model(device=device, duration_s=60.0, compute_type=compute_type)

    # Calibrate heavy models if on CPU, but keep turbo/small/base/tiny
    if device == "cpu" and model_size in ("large", "large-v1", "large-v2"):
        logger.warning(
            f"Model size '{model_size}' is too heavy for CPU execution. Calibrating to 'turbo'."
        )
        model_size = "turbo"

    key = (model_size, compute_type, device)
    if key not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        logger.info(f"Loading faster-whisper model '{model_size}' ({compute_type} on {device})...")
        _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[key]


def transcribe_with_faster_whisper(
    wav_path: str,
    model_size: str = "turbo",
    compute_type: str = "int8",
    device: str = "cpu",
    language: str = "auto",
    task: str = "transcribe",
    duration_mode: str = "capped",
    max_duration_seconds: float = 120.0,
) -> List[TranscriptSegment]:
    """Transcribes speech with local faster-whisper, supporting Hindi and 99+ languages.
    Supports duration_mode: 'full' (unlimited), 'smart_sample' (multi-window), or 'capped'.
    """
    import numpy as np
    import scipy.io.wavfile as wavfile

    sample_rate, audio = wavfile.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    total_audio_s = len(audio) / float(sample_rate)

    audio_chunks: List[Tuple[int, np.ndarray]] = []

    if duration_mode == "full":
        audio_chunks.append((0, audio))
    elif duration_mode == "smart_sample":
        if total_audio_s <= 180.0:
            audio_chunks.append((0, audio))
        else:
            win_len_s = 60.0
            audio_chunks.append((0, audio[: int(win_len_s * sample_rate)]))

            mid_s = total_audio_s / 2.0
            mid_start_s = max(win_len_s, mid_s - win_len_s / 2.0)
            mid_end_s = min(total_audio_s - win_len_s, mid_s + win_len_s / 2.0)
            if mid_end_s > mid_start_s:
                w2 = audio[int(mid_start_s * sample_rate) : int(mid_end_s * sample_rate)]
                audio_chunks.append((int(mid_start_s * 1000), w2))

            end_start_s = max(0.0, total_audio_s - win_len_s)
            w3 = audio[int(end_start_s * sample_rate) :]
            audio_chunks.append((int(end_start_s * 1000), w3))
    else:  # "capped"
        cap_s = max(10.0, float(max_duration_seconds or MAX_ASR_AUDIO_DURATION_S))
        max_samples = int(sample_rate * cap_s)
        audio_chunks.append((0, audio[:max_samples]))

    if model_size == "auto":
        model_size = resolve_auto_asr_model(
            device=device, duration_s=total_audio_s, compute_type=compute_type
        )
        logger.info(f"Resolved auto Whisper model to '{model_size}' for {total_audio_s:.1f}s audio.")

    model = _load_faster_whisper(model_size, compute_type, device)

    lang_param = (
        None if (not language or language.lower() in ("auto", "none")) else language.strip().lower()
    )
    task_param = task if task in ("transcribe", "translate") else "transcribe"

    segments: List[TranscriptSegment] = []

    for offset_ms, chunk in audio_chunks:
        if len(chunk) == 0:
            continue
        chunk_f32 = chunk.astype(np.float32) / 32768.0

        segment_iter, info = model.transcribe(
            chunk_f32,
            beam_size=1,
            vad_filter=True,
            word_timestamps=True,
            language=lang_param,
            task=task_param,
        )

        detected_lang = getattr(info, "language", language)
        logger.info(
            f"faster-whisper transcribed audio (offset={offset_ms}ms, language={detected_lang}, task={task_param})"
        )

        for segment in segment_iter:
            text = segment.text.strip()
            if not text:
                continue
            seg_start_ms = int(segment.start * 1000) + offset_ms
            seg_end_ms = int(segment.end * 1000) + offset_ms
            words = [
                TranscriptWord(
                    word=word.word.strip(),
                    start_ms=int(word.start * 1000) + offset_ms,
                    end_ms=int(word.end * 1000) + offset_ms,
                    score=round(float(word.probability), 3),
                )
                for word in (segment.words or [])
                if word.word.strip()
            ]
            segments.append(
                TranscriptSegment(
                    text=text,
                    start_ms=seg_start_ms,
                    end_ms=seg_end_ms,
                    words=words,
                )
            )

    segments.sort(key=lambda s: s.start_ms)
    return segments


def transcribe_with_openai_whisper(
    wav_path: str,
    api_key: str | None = None,
    language: str = "auto",
    task: str = "transcribe",
) -> List[TranscriptSegment]:
    """Transcribes audio using OpenAI Cloud Whisper API (whisper-1)."""
    import requests

    key = api_key or getattr(settings, "openai_api_key", None)
    if not key:
        raise ValueError("OpenAI API key is missing. Add one in Settings -> AI Engine -> OpenAI.")

    endpoint = (
        "https://api.openai.com/v1/audio/translations"
        if task == "translate"
        else "https://api.openai.com/v1/audio/transcriptions"
    )
    headers = {"Authorization": f"Bearer {key}"}

    data: dict[str, Any] = {
        "model": getattr(settings, "openai_whisper_model", "whisper-1"),
        "response_format": "verbose_json",
        "timestamp_granularities": ["word", "segment"],
    }
    if language and language.lower() not in ("auto", "none"):
        data["language"] = language.strip().lower()

    with open(wav_path, "rb") as f:
        files = {"file": (Path(wav_path).name, f, "audio/wav")}
        resp = requests.post(endpoint, headers=headers, data=data, files=files, timeout=35.0)

    if resp.status_code != 200:
        raise RuntimeError(f"OpenAI Whisper API returned {resp.status_code}: {resp.text[:300]}")

    payload = resp.json()
    segments: List[TranscriptSegment] = []

    for seg in payload.get("segments", []):
        text = seg.get("text", "").strip()
        if not text:
            continue
        start_ms = int(seg.get("start", 0) * 1000)
        end_ms = int(seg.get("end", 0) * 1000)
        words = [
            TranscriptWord(
                word=w.get("word", "").strip(),
                start_ms=int(w.get("start", start_ms / 1000) * 1000),
                end_ms=int(w.get("end", end_ms / 1000) * 1000),
            )
            for w in seg.get("words", [])
            if w.get("word", "").strip()
        ]
        segments.append(TranscriptSegment(text=text, start_ms=start_ms, end_ms=end_ms, words=words))

    if not segments and payload.get("text"):
        full = payload["text"].strip()
        words = [TranscriptWord(word=w, start_ms=0, end_ms=1000) for w in full.split()]
        segments.append(TranscriptSegment(text=full, start_ms=0, end_ms=1000, words=words))

    return segments


def align_transcript_with_whisperx(
    wav_path: str,
    segments: List[TranscriptSegment],
    language_code: str = "en",
    device: str = "cpu",
) -> List[TranscriptSegment]:
    """Applies wav2vec2 forced phoneme alignment via WhisperX if available."""
    if not segments or not Path(wav_path).exists():
        return segments
    try:
        import whisperx

        audio = whisperx.load_audio(wav_path)
        lang = language_code if language_code and language_code != "auto" else "en"
        align_model, align_metadata = whisperx.load_align_model(language_code=lang, device=device)
        whisper_segments = [
            {
                "start": s.start_ms / 1000.0,
                "end": s.end_ms / 1000.0,
                "text": s.text,
            }
            for s in segments
        ]
        aligned_result = whisperx.align(
            whisper_segments,
            align_model,
            align_metadata,
            audio,
            device,
            return_char_alignments=False,
        )
        new_segments: List[TranscriptSegment] = []
        for seg in aligned_result.get("segments", []):
            words = []
            for w in seg.get("words", []):
                w_start = int(w.get("start", 0) * 1000)
                w_end = int(w.get("end", 0) * 1000)
                w_score = float(w.get("score", 1.0))
                phonemes = [
                    {
                        "phoneme": ph.get("phoneme", ""),
                        "start_ms": int(ph.get("start", 0) * 1000),
                        "end_ms": int(ph.get("end", 0) * 1000),
                        "score": float(ph.get("score", 1.0)),
                    }
                    for ph in w.get("phonemes", [])
                ]
                words.append(
                    TranscriptWord(
                        word=w.get("word", ""),
                        start_ms=w_start,
                        end_ms=w_end,
                        score=w_score,
                        phonemes=phonemes,
                    )
                )
            new_segments.append(
                TranscriptSegment(
                    text=seg.get("text", "").strip(),
                    start_ms=int(seg.get("start", 0) * 1000),
                    end_ms=int(seg.get("end", 0) * 1000),
                    words=words,
                )
            )
        return new_segments if new_segments else segments
    except Exception as e:
        logger.debug("WhisperX forced alignment unavailable: %s", e)
        return segments


def extract_transcript(
    wav_path: str,
    video_dir: Path,
    title: str = "",
    description: str = "",
    duration_s: float = 30.0,
    config: TranscriptionRuntimeConfig | None = None,
) -> Tuple[List[TranscriptSegment], str, str]:
    """
    Extracts speech transcripts supporting faster-whisper, OpenAI Whisper API,
    VTT subtitles, and structured fallback execution.

    ``config`` is the per-job snapshot; when omitted the current settings are used.
    """
    if config is None:
        from credo.config import snapshot_transcription_config

        config = snapshot_transcription_config()
    # 1. Check for subtitles if available or preferred
    vtt_files = list(video_dir.glob("*.vtt"))
    if vtt_files:
        chosen_vtt = vtt_files[0]
        if config and config.language and config.language not in ("auto", "none"):
            lang_match = [
                f
                for f in vtt_files
                if f".{config.language.lower()}." in f.name.lower()
                or f.name.lower().endswith(f".{config.language.lower()}.vtt")
            ]
            if lang_match:
                chosen_vtt = lang_match[0]
        segments: List[TranscriptSegment] = parse_vtt_subtitles(chosen_vtt)
        if segments:
            full_text = " ".join(s.text for s in segments)
            record_tool_run(
                "whisper",
                True,
                f"Parsed {len(segments)} segments from VTT subtitles ({chosen_vtt.name})",
            )
            return segments, full_text, "vtt"

    if not config.enabled:
        segments, full_text = synthesize_transcript(title, description, duration_s)
        return segments, full_text, "metadata"

    provider = config.provider
    auto_fallback = config.auto_fallback
    fallback_provider = config.fallback_provider
    language = config.language
    task = config.task
    model_name = config.model

    segments = []
    primary_error: Exception | None = None

    # 2. Execute Primary Transcription Engine
    try:
        if provider == "openai":
            logger.info(f"Running OpenAI Cloud Whisper on {wav_path} (language={language})...")
            segments = transcribe_with_openai_whisper(wav_path, language=language, task=task)
            source_tag = "openai_whisper"
        elif provider == "subtitles":
            # Subtitles only mode: if VTT was missing, synthesize or trigger fallback
            raise FileNotFoundError("No VTT subtitle files found for media.")
        else:
            # Default: faster-whisper
            duration_mode = getattr(config, "duration_mode", "capped")
            max_duration_seconds = getattr(config, "max_duration_seconds", 120) or 120
            resolved_for_log = (
                resolve_auto_asr_model(device=config.device, duration_s=duration_s, compute_type=config.compute_type)
                if model_name == "auto"
                else model_name
            )
            logger.info(
                f"Running local faster-whisper on {wav_path} (model={model_name} -> {resolved_for_log}, lang={language}, "
                f"task={task}, mode={duration_mode}, cap={max_duration_seconds}s)..."
            )
            asr_timeout_s = config.timeout_seconds
            if duration_mode == "full":
                asr_timeout_s = max(config.timeout_seconds, max(600.0, float(duration_s) * 2.5))
            elif duration_mode == "smart_sample":
                asr_timeout_s = max(config.timeout_seconds, 600.0)

            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(
                    transcribe_with_faster_whisper,
                    wav_path,
                    model_size=model_name,
                    compute_type=config.compute_type,
                    device=config.device,
                    language=language,
                    task=task,
                    duration_mode=duration_mode,
                    max_duration_seconds=max_duration_seconds,
                )
                try:
                    segments = future.result(timeout=asr_timeout_s)
                except concurrent.futures.TimeoutError as timeout_error:
                    future.cancel()
                    raise TimeoutError(
                        f"ASR did not finish within {asr_timeout_s:.0f}s on {config.device} "
                        f"(model={model_name}, compute_type={config.compute_type}); "
                        "choose a smaller model or raise the ASR timeout."
                    ) from timeout_error
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            source_tag = "faster_whisper"

        if segments:
            full_text = " ".join(s.text for s in segments)
            record_tool_run(
                "whisper",
                True,
                f"Transcribed {len(segments)} segments via {source_tag} ({language}/{task})",
            )
            return segments, full_text, "asr"
        else:
            logger.warning(f"No speech detected by primary transcription in {wav_path}.")
            record_tool_run("whisper", True, "ASR ran but detected no speech")
            return [], "", "none"

    except Exception as e:
        primary_error = e
        logger.warning(f"Primary transcription ({provider}) failed: {_describe_error(e)}")

    # 3. Handle Fallback Execution if Primary Failed
    if primary_error:
        error_detail = _describe_error(primary_error)
        record_tool_run("whisper", False, f"Primary ASR ({provider}) failed: {error_detail}")

        if not auto_fallback:
            raise PipelineToolError(
                "transcription",
                f"Speech transcription failed with primary engine '{provider}': {error_detail}. "
                "Enable Auto-Fallback in Settings -> Tools -> Transcription or adjust model.",
                stage="level_1_preprocessing",
            ) from primary_error

        logger.info(
            f"Auto-fallback active. Attempting fallback transcription: '{fallback_provider}'..."
        )

        # Attempt Cloud OpenAI if primary was local
        if fallback_provider == "openai" and provider != "openai":
            try:
                segments = transcribe_with_openai_whisper(wav_path, language=language, task=task)
                if segments:
                    full_text = " ".join(s.text for s in segments)
                    record_tool_run(
                        "whisper",
                        True,
                        f"Fallback OpenAI Whisper transcribed {len(segments)} segments",
                    )
                    return segments, full_text, "asr_fallback_openai"
            except Exception as fb_err:
                logger.warning(f"Fallback OpenAI Whisper also failed: {_describe_error(fb_err)}")

        # Metadata synthesis is a deliberate choice, never an implicit safety net:
        # inventing speech from the title would hide a failed ASR and hand the
        # detectors a transcript of content that was never heard.
        if fallback_provider == "metadata":
            segments, full_text = synthesize_transcript(title, description, duration_s)
            return segments, full_text, "metadata"

        # 'subtitles' can only fall back to real VTT tracks, and the VTT pass above
        # already found none; 'none' means fail loudly. Both end here.
        raise PipelineToolError(
            "transcription",
            f"Speech transcription failed with primary engine '{provider}': {error_detail}. "
            f"No fallback transcript was available ('{fallback_provider}').",
            stage="level_1_preprocessing",
        ) from primary_error

    return [], "", "none"
