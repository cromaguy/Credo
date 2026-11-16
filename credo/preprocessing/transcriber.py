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


from credo.system.hardware import resolve_optimal_whisper_config


def resolve_auto_asr_model(
    device: str = "cpu", duration_s: float = 30.0, compute_type: str = "int8"
) -> str:
    """Determines the optimal Whisper model dynamically based on hardware and audio duration."""
    resolved = resolve_optimal_whisper_config(
        duration_s=duration_s,
        requested_device=device,
        requested_model="auto",
        requested_compute_type=compute_type,
    )
    return str(resolved["model_size"])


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
        elif (
            line
            and not line.startswith("WEBVTT")
            and not line.upper().startswith("NOTE")
            and not line.isdigit()
            and not line.lower().startswith("kind:")
            and not line.lower().startswith("language:")
        ):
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


def sanitize_transcript_text(text: str) -> str:
    """Sanitizes transcribed text by stripping degenerate repetition loops and corrupted tokens."""
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"(\S)\1{2,}", r"\1\1", cleaned)
    cleaned = re.sub(r"([A-Za-z\u0600-\u06FF\u0900-\u097F]{2,12}?)\1{3,}", r"\1\1", cleaned)
    cleaned = re.sub(r"\b([\w\'-]+)\b(?:\s+\1\b){2,}", r"\1 \1", cleaned, flags=re.IGNORECASE)
    return cleaned.replace("\ufffd", "").strip()


def is_degenerate_segment(text: str) -> bool:
    """Detects degenerate hallucination segments that have low information entropy or high repetition."""
    s = (text or "").strip()
    if not s:
        return True
    chars = [c for c in s if not c.isspace() and c not in ".,!?;:()[]{}'\"-"]
    if not chars:
        return True
    if len(chars) >= 12:
        unique_ratio = len(set(chars)) / len(chars)
        if unique_ratio < 0.20:
            return True
    return False


def _load_faster_whisper(model_size: str, compute_type: str, device: str) -> Any:
    """Loads one CTranslate2 model per process and reuses it across scans with CUDA-to-CPU fallback."""
    from faster_whisper import WhisperModel

    resolved = resolve_optimal_whisper_config(
        duration_s=60.0,
        requested_device=device,
        requested_model=model_size,
        requested_compute_type=compute_type,
    )
    eff_model = resolved["model_size"]
    eff_dev = resolved["device"]
    eff_compute = resolved["compute_type"]

    key = (eff_model, eff_compute, eff_dev)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if eff_dev == "cuda":
        try:
            logger.info(f"Loading faster-whisper model '{eff_model}' ({eff_compute} on {eff_dev})...")
            _MODEL_CACHE[key] = WhisperModel(eff_model, device="cuda", compute_type=eff_compute)
            return _MODEL_CACHE[key]
        except Exception as e:
            logger.warning(
                f"Failed to load faster-whisper on CUDA ({e}). Gracefully falling back to CPU execution."
            )
            eff_dev = "cpu"
            eff_compute = "int8"
            if eff_model in ("large", "large-v1", "large-v2", "large-v3"):
                eff_model = "turbo"
            cpu_key = (eff_model, eff_compute, eff_dev)
            if cpu_key not in _MODEL_CACHE:
                _MODEL_CACHE[cpu_key] = WhisperModel(eff_model, device="cpu", compute_type=eff_compute)
            return _MODEL_CACHE[cpu_key]

    logger.info(f"Loading faster-whisper model '{eff_model}' ({eff_compute} on {eff_dev})...")
    _MODEL_CACHE[key] = WhisperModel(eff_model, device=eff_dev, compute_type=eff_compute)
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
    initial_prompt: str | None = None,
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

    resolved = resolve_optimal_whisper_config(
        duration_s=total_audio_s,
        requested_device=device,
        requested_model=model_size,
        requested_compute_type=compute_type,
    )
    effective_model = resolved["model_size"]
    effective_device = resolved["device"]
    effective_compute = resolved["compute_type"]

    logger.info(
        f"Whisper configuration: model='{effective_model}', device='{effective_device}', compute='{effective_compute}' "
        f"for {total_audio_s:.1f}s audio ({resolved.get('reason', '')})."
    )

    try:
        model = _load_faster_whisper(effective_model, effective_compute, effective_device)
    except Exception as exc:
        logger.warning(f"Initial model load on {effective_device} failed ({exc}). Retrying on CPU...")
        model = _load_faster_whisper(effective_model, "int8", "cpu")

    lang_param = (
        None if (not language or language.lower() in ("auto", "none")) else language.strip().lower()
    )
    task_param = task if task in ("transcribe", "translate") else "transcribe"
    eff_prompt = initial_prompt
    if lang_param == "hi" and not eff_prompt:
        eff_prompt = "यह हिंदी भाषा में वार्तालाप है।"

    transcribe_kwargs: dict[str, Any] = {
        "beam_size": 1,
        "vad_filter": True,
        "vad_parameters": dict(min_silence_duration_ms=500, threshold=0.5),
        "word_timestamps": True,
        "language": lang_param,
        "task": task_param,
        "condition_on_previous_text": False,
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 3,
        "hallucination_silence_threshold": 2.0,
    }
    if eff_prompt:
        transcribe_kwargs["initial_prompt"] = eff_prompt

    segments: List[TranscriptSegment] = []

    for offset_ms, chunk in audio_chunks:
        if len(chunk) == 0:
            continue
        chunk_f32 = chunk.astype(np.float32) / 32768.0

        try:
            segment_iter, info = model.transcribe(chunk_f32, **transcribe_kwargs)
            raw_segments = list(segment_iter)
        except Exception as oom_err:
            err_str = str(oom_err).lower()
            if "out of memory" in err_str or "cuda" in err_str:
                logger.warning(
                    f"CUDA execution failed during transcription ({oom_err}). Dynamically switching to CPU execution."
                )
                model = _load_faster_whisper(
                    "small" if effective_model == "turbo" else effective_model, "int8", "cpu"
                )
                segment_iter, info = model.transcribe(chunk_f32, **transcribe_kwargs)
                raw_segments = list(segment_iter)
            else:
                raise

        detected_lang = getattr(info, "language", language)
        logger.info(
            f"faster-whisper transcribed audio (offset={offset_ms}ms, language={detected_lang}, task={task_param})"
        )

        for segment in raw_segments:
            raw_text = segment.text.strip()
            if not raw_text:
                continue
            clean_text = sanitize_transcript_text(raw_text)
            if not clean_text or is_degenerate_segment(clean_text):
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
                    text=clean_text,
                    start_ms=seg_start_ms,
                    end_ms=seg_end_ms,
                    words=words,
                    language=detected_lang,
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

    transcript_cache = video_dir / "transcript.json"
    if transcript_cache.exists():
        try:
            cached_data = json.loads(transcript_cache.read_text(encoding="utf-8"))
            cached_text = str(cached_data.get("full_text") or "").strip()
            if cached_text:
                cached_segments = [
                    TranscriptSegment(**seg) for seg in cached_data.get("segments", [])
                ]
                logger.info(
                    "Reusing existing transcript for %s (%d segments, %d chars).",
                    video_dir.name,
                    len(cached_segments),
                    len(cached_text),
                )
                return cached_segments, cached_text, cached_data.get("source") or "cache"
        except Exception as e:
            logger.debug("Failed loading cached transcript: %s", e)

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
        logger.info("Speech transcription is disabled; returning no transcript.")
        return [], "", "disabled"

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

            # Detect language hints from title/description if language is 'auto'
            eff_lang = language
            init_prompt = None
            if not eff_lang or eff_lang in ("auto", "none"):
                meta_text = f"{title} {description}".lower()
                has_devanagari = bool(re.search(r"[\u0900-\u097F]", meta_text))
                hindi_signals = [
                    "bb ki vines", "bhuvan", "hindi", "hindustani", "ka hakkar",
                    "pyaar", "dosti", "sameer", "bancho", "winzo",
                ]
                if has_devanagari or any(sig in meta_text for sig in hindi_signals):
                    eff_lang = "hi"
                    init_prompt = "यह हिंदी भाषा में वार्तालाप है।"
                    logger.info("Auto-detected Hindi context from video metadata; setting language='hi'.")

            logger.info(
                f"Running local faster-whisper on {wav_path} (model={model_name} -> {resolved_for_log}, lang={eff_lang}, "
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
                    language=eff_lang,
                    task=task,
                    duration_mode=duration_mode,
                    max_duration_seconds=max_duration_seconds,
                    initial_prompt=init_prompt,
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
            full_text = sanitize_transcript_text(" ".join(s.text for s in segments))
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

        raise PipelineToolError(
            "transcription",
            f"Speech transcription failed with primary engine '{provider}': {error_detail}. "
            f"No fallback transcript was available ('{fallback_provider}').",
            stage="level_1_preprocessing",
        ) from primary_error

    return [], "", "none"
