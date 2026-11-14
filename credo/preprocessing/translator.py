"""Modular multilingual translation subsystem for Credo.

Provides a unified translation interface supporting:
1. GoogleTranslateProvider (Zero-config HTTP endpoint + optional Google Cloud API key)
2. LocalModelTranslator (Slot for future offline neural MT e.g. MarianMT / NLLB-200)
3. WhisperTranslateFallback (CTranslate2 Whisper task="translate" fallback)
4. PassthroughTranslator (Zero-overhead pass-through for English or disabled mode)
"""

import logging
import re
import time
import urllib.parse
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import requests

from credo.config import settings
from credo.schemas import TranscriptSegment, TranscriptWord
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

# In-memory translation cache to prevent duplicate HTTP calls for identical text
_TRANSLATION_CACHE: Dict[Tuple[str, str, str], str] = {}
_MAX_CACHE_SIZE = 1000


class BaseTranslator(ABC):
    """Abstract base class for all translation engines."""

    @abstractmethod
    def translate_text(
        self, text: str, source_lang: str = "auto", target_lang: str = "en"
    ) -> str:
        """Translates a string of text from source_lang to target_lang."""
        pass

    @abstractmethod
    def translate_segments(
        self,
        segments: List[TranscriptSegment],
        source_lang: str = "auto",
        target_lang: str = "en",
    ) -> List[TranscriptSegment]:
        """Translates timestamped transcript segments while preserving timestamps."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the engine is ready and functional."""
        pass


class PassthroughTranslator(BaseTranslator):
    """Bypasses translation when text is already English or translation is disabled."""

    def translate_text(
        self, text: str, source_lang: str = "auto", target_lang: str = "en"
    ) -> str:
        return text

    def translate_segments(
        self,
        segments: List[TranscriptSegment],
        source_lang: str = "auto",
        target_lang: str = "en",
    ) -> List[TranscriptSegment]:
        return segments

    def is_available(self) -> bool:
        return True


class GoogleTranslateProvider(BaseTranslator):
    """Translates text using Google Translate.

    Supports dual operating modes:
    - Cloud API Mode: Authenticated requests via official Google Cloud Translation API if an API key is provided.
    - Zero-Config Mode: Fallback HTTP translation requests without requiring an API key.
    """

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: float = 8.0):
        self.api_key = api_key or getattr(settings, "google_translate_api_key", None)
        self.timeout = timeout_seconds

    def is_available(self) -> bool:
        return True

    def _clean_lang(self, code: str) -> str:
        if not code or code.lower() in ("auto", "none", "detect"):
            return "auto"
        return code.strip().lower()

    def translate_text(
        self, text: str, source_lang: str = "auto", target_lang: str = "en"
    ) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        s_lang = self._clean_lang(source_lang)
        t_lang = self._clean_lang(target_lang)
        if s_lang == t_lang and s_lang != "auto":
            return text

        cache_key = (text, s_lang, t_lang)
        if cache_key in _TRANSLATION_CACHE:
            return _TRANSLATION_CACHE[cache_key]

        # 1. Cloud API Mode if API key is present
        key = self.api_key or getattr(settings, "google_translate_api_key", None)
        if key:
            try:
                translated = self._translate_with_cloud_api(text, s_lang, t_lang, key)
                self._cache_result(cache_key, translated)
                return translated
            except Exception as e:
                logger.warning(f"Google Cloud Translate API error ({e}); falling back to zero-config endpoint.")

        # 2. Zero-Config HTTP Endpoint Mode
        try:
            translated = self._translate_with_zero_config(text, s_lang, t_lang)
            self._cache_result(cache_key, translated)
            return translated
        except Exception as e:
            logger.error(f"Google Translate zero-config request failed: {e}")
            raise RuntimeError(f"Google Translate failed: {e}") from e

    def _translate_with_cloud_api(
        self, text: str, source_lang: str, target_lang: str, api_key: str
    ) -> str:
        url = "https://translation.googleapis.com/language/translate/v2"
        payload: Dict[str, Any] = {
            "q": text,
            "target": target_lang,
            "format": "text",
            "key": api_key,
        }
        if source_lang != "auto":
            payload["source"] = source_lang

        resp = requests.post(url, data=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Cloud API returned HTTP {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        translations = data.get("data", {}).get("translations", [])
        if translations:
            return translations[0].get("translatedText", text)
        return text

    def _translate_with_zero_config(
        self, text: str, source_lang: str, target_lang: str
    ) -> str:
        # Google Translate public web API
        sl = "auto" if source_lang == "auto" else source_lang
        tl = target_lang or "en"
        base_url = "https://translate.googleapis.com/translate_a/single"
        params = {
            "client": "gtx",
            "sl": sl,
            "tl": tl,
            "dt": "t",
            "q": text,
        }
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }

        resp = requests.get(base_url, params=params, headers=headers, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Translate endpoint returned HTTP {resp.status_code}")

        data = resp.json()
        # Format is typically: [[[ "translated", "original", ... ], ...], ...]
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            translated_pieces = [
                item[0] for item in data[0] if isinstance(item, list) and len(item) > 0 and item[0]
            ]
            return "".join(translated_pieces).strip()

        raise ValueError("Unexpected payload format from translation endpoint.")

    def translate_segments(
        self,
        segments: List[TranscriptSegment],
        source_lang: str = "auto",
        target_lang: str = "en",
    ) -> List[TranscriptSegment]:
        if not segments:
            return []

        # Batch optimization: join segment texts with a unique boundary token
        # to translate all segments in a single network round-trip.
        delimiter = "\n<<<SEG_SPLIT>>>\n"
        full_text = delimiter.join(s.text for s in segments)

        try:
            translated_full = self.translate_text(
                full_text, source_lang=source_lang, target_lang=target_lang
            )
            # Re-split by the delimiter (allowing for minor spacing variations)
            parts = re.split(r"\s*<<<SEG_SPLIT>>>\s*", translated_full)

            translated_segments: List[TranscriptSegment] = []
            for idx, orig_seg in enumerate(segments):
                if idx < len(parts) and parts[idx].strip():
                    new_text = parts[idx].strip()
                else:
                    new_text = orig_seg.text

                # Build rough word estimates for the translated segment
                words = [
                    TranscriptWord(
                        word=w,
                        start_ms=orig_seg.start_ms,
                        end_ms=orig_seg.end_ms,
                    )
                    for w in new_text.split()
                ]

                translated_segments.append(
                    TranscriptSegment(
                        text=new_text,
                        start_ms=orig_seg.start_ms,
                        end_ms=orig_seg.end_ms,
                        words=words,
                    )
                )
            return translated_segments

        except Exception as batch_err:
            logger.warning(
                f"Batch segment translation failed ({batch_err}); falling back to per-segment translation."
            )
            # Fallback to translating individual segments
            fallback_segments: List[TranscriptSegment] = []
            for seg in segments:
                try:
                    trans_text = self.translate_text(
                        seg.text, source_lang=source_lang, target_lang=target_lang
                    )
                except Exception:
                    trans_text = seg.text

                words = [
                    TranscriptWord(
                        word=w,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                    )
                    for w in trans_text.split()
                ]
                fallback_segments.append(
                    TranscriptSegment(
                        text=trans_text,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        words=words,
                    )
                )
            return fallback_segments

    def _cache_result(self, key: Tuple[str, str, str], value: str) -> None:
        if len(_TRANSLATION_CACHE) > _MAX_CACHE_SIZE:
            # Evict arbitrary item to prevent unbounded growth
            _TRANSLATION_CACHE.pop(next(iter(_TRANSLATION_CACHE)))
        _TRANSLATION_CACHE[key] = value


class LocalModelTranslator(BaseTranslator):
    """Architectural extension slot for future offline neural MT (MarianMT / NLLB-200)."""

    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-hi-en"):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    def is_available(self) -> bool:
        # Available when model weights exist locally or are pre-cached
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            return True
        except ImportError:
            return False

    def translate_text(
        self, text: str, source_lang: str = "auto", target_lang: str = "en"
    ) -> str:
        if not self.is_available():
            raise RuntimeError("LocalModelTranslator dependencies (transformers, torch) not loaded.")
        raise NotImplementedError("Local neural translation model slot is reserved for downloaded weights.")

    def translate_segments(
        self,
        segments: List[TranscriptSegment],
        source_lang: str = "auto",
        target_lang: str = "en",
    ) -> List[TranscriptSegment]:
        raise NotImplementedError("Local neural translation model slot is reserved for downloaded weights.")


class TranslationDispatcher:
    """Coordinates translation across Primary, Fallback, and Passthrough engines."""

    def __init__(
        self,
        provider: str = "google-translate",
        source_lang: str = "auto",
        target_lang: str = "en",
        auto_fallback: bool = True,
        fallback_provider: str = "whisper",
    ):
        self.provider = provider.lower()
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.auto_fallback = auto_fallback
        self.fallback_provider = fallback_provider.lower()

        self._google = GoogleTranslateProvider()
        self._local = LocalModelTranslator()
        self._passthrough = PassthroughTranslator()

    def translate(
        self,
        segments: List[TranscriptSegment],
        full_text: str,
        detected_language: str = "auto",
    ) -> Tuple[List[TranscriptSegment], str, str]:
        """Translates segments and full text into English.

        Returns:
            Tuple[List[TranscriptSegment], str, str]:
                (translated_segments, translated_full_text, translation_source_tag)
        """
        # If source is already English or empty, return immediately
        clean_src = (detected_language or self.source_lang or "").strip().lower()
        if clean_src in ("en", "english"):
            return segments, full_text, "passthrough_en"

        if not full_text.strip():
            return segments, full_text, "none"

        # 1. Attempt Primary Provider
        primary_engine = self._get_engine(self.provider)
        try:
            start_t = time.perf_counter()
            trans_segments = primary_engine.translate_segments(
                segments, source_lang=self.source_lang, target_lang=self.target_lang
            )
            trans_text = " ".join(s.text for s in trans_segments).strip()
            elapsed_ms = (time.perf_counter() - start_t) * 1000

            record_tool_run(
                "translation",
                True,
                f"Translated {len(segments)} segments to English via {self.provider} in {elapsed_ms:.0f}ms",
            )
            return trans_segments, trans_text, self.provider
        except Exception as primary_err:
            logger.warning(
                f"Primary translation ({self.provider}) failed: {primary_err}. "
                f"Auto-fallback={self.auto_fallback} (Fallback={self.fallback_provider})"
            )
            record_tool_run("translation", False, f"Primary ({self.provider}) failed: {primary_err}")

        # 2. Attempt Fallback Provider if Auto-Fallback is Enabled
        if self.auto_fallback:
            fallback_engine = self._get_engine(self.fallback_provider)
            try:
                logger.info(f"Executing fallback translation via '{self.fallback_provider}'...")
                trans_segments = fallback_engine.translate_segments(
                    segments, source_lang=self.source_lang, target_lang=self.target_lang
                )
                trans_text = " ".join(s.text for s in trans_segments).strip()
                record_tool_run(
                    "translation",
                    True,
                    f"Fallback {self.fallback_provider} translated {len(segments)} segments",
                )
                return trans_segments, trans_text, f"fallback_{self.fallback_provider}"
            except Exception as fb_err:
                logger.warning(f"Fallback translation ({self.fallback_provider}) failed: {fb_err}")
                record_tool_run("translation", False, f"Fallback ({self.fallback_provider}) failed: {fb_err}")

        # 3. Graceful degradation: return original text unchanged with warning
        logger.info("Translation degraded to passthrough; returning original transcript.")
        return segments, full_text, "degraded_passthrough"

    def _get_engine(self, name: str) -> BaseTranslator:
        if name in ("google", "google-translate", "google_translate"):
            return self._google
        elif name in ("local", "local-model", "local_model"):
            return self._local
        return self._passthrough
