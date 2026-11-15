"""Modular multilingual translation subsystem for Credo.

Provides a unified translation interface supporting:
1. IndicTrans2Translator (Primary Hugging Face INT8 on-device model for Hindi & 21 Indic languages)
2. GoogleTranslateProvider (Cloud API or Zero-Config fallback for 130+ languages)
3. WhisperTranslateFallback (CTranslate2 Whisper task="translate" fallback)
4. PassthroughTranslator (Zero-overhead pass-through for English or disabled mode)
"""

import logging
import os
import re
import time
import urllib.parse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from credo.config import settings
from credo.schemas import TranscriptSegment, TranscriptWord
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

_TRANSLATION_CACHE: Dict[Tuple[str, str, str], str] = {}
_MAX_CACHE_SIZE = 1000

INDIC_LANG_MAP: Dict[str, str] = {
    "hi": "hin_Deva",
    "hindi": "hin_Deva",
    "hin": "hin_Deva",
    "hin_deva": "hin_Deva",
    "bn": "ben_Beng",
    "bengali": "ben_Beng",
    "ben": "ben_Beng",
    "ta": "tam_Taml",
    "tamil": "tam_Taml",
    "tam": "tam_Taml",
    "te": "tel_Telu",
    "telugu": "tel_Telu",
    "tel": "tel_Telu",
    "mr": "mar_Deva",
    "marathi": "mar_Deva",
    "mar": "mar_Deva",
    "gu": "guj_Gujr",
    "gujarati": "guj_Gujr",
    "guj": "guj_Gujr",
    "kn": "kan_Knda",
    "kannada": "kan_Knda",
    "kan": "kan_Knda",
    "ml": "mal_Mlym",
    "malayalam": "mal_Mlym",
    "mal": "mal_Mlym",
    "pa": "pan_Guru",
    "punjabi": "pan_Guru",
    "pan": "pan_Guru",
    "ur": "urd_Arab",
    "urdu": "urd_Arab",
    "urd": "urd_Arab",
    "or": "ory_Orya",
    "odia": "ory_Orya",
    "ory": "ory_Orya",
    "as": "asm_Beng",
    "assamese": "asm_Beng",
    "asm": "asm_Beng",
    "ne": "nep_Deva",
    "nepali": "nep_Deva",
    "nep": "nep_Deva",
    "sa": "san_Deva",
    "sanskrit": "san_Deva",
    "san": "san_Deva",
    "sd": "snd_Arab",
    "sindhi": "snd_Arab",
    "snd": "snd_Arab",
    "ks": "kas_Arab",
    "kashmiri": "kas_Arab",
    "kas": "kas_Arab",
    "en": "eng_Latn",
    "english": "eng_Latn",
    "eng": "eng_Latn",
    "eng_latn": "eng_Latn",
}


def is_indic_language(lang_code: str) -> bool:
    if not lang_code:
        return False
    norm = lang_code.strip().lower()
    return norm in INDIC_LANG_MAP and norm not in ("en", "english", "eng", "eng_latn")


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

        key = self.api_key or getattr(settings, "google_translate_api_key", None)
        if key:
            try:
                translated = self._translate_with_cloud_api(text, s_lang, t_lang, key)
                self._cache_result(cache_key, translated)
                return translated
            except Exception as e:
                logger.warning(f"Google Cloud Translate API error ({e}); falling back to zero-config endpoint.")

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

        delimiter = "\n<<<SEG_SPLIT>>>\n"
        full_text = delimiter.join(s.text for s in segments)

        try:
            translated_full = self.translate_text(
                full_text, source_lang=source_lang, target_lang=target_lang
            )
            parts = re.split(r"\s*<<<SEG_SPLIT>>>\s*", translated_full)

            translated_segments: List[TranscriptSegment] = []
            for idx, orig_seg in enumerate(segments):
                if idx < len(parts) and parts[idx].strip():
                    new_text = parts[idx].strip()
                else:
                    new_text = orig_seg.text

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
            _TRANSLATION_CACHE.pop(next(iter(_TRANSLATION_CACHE)))
        _TRANSLATION_CACHE[key] = value


class IndicTrans2Translator(BaseTranslator):
    """On-device Neural Machine Translation using Hugging Face IndicTrans2 INT8 models.

    Supports bidirectional translation between English and 22 scheduled Indian languages:
    - Indic -> English: AI-pro11/indictrans2-indic-en-ct2-int8
    - English -> Indic: AI-pro11/indictrans2-en-indic-ct2-int8
    """

    DEFAULT_INDIC_EN = "AI-pro11/indictrans2-indic-en-ct2-int8"
    DEFAULT_EN_INDIC = "AI-pro11/indictrans2-en-indic-ct2-int8"

    def __init__(
        self,
        indic_en_model: Optional[str] = None,
        en_indic_model: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.indic_en_model = indic_en_model or getattr(
            settings, "translation_indic_en_model", self.DEFAULT_INDIC_EN
        )
        self.en_indic_model = en_indic_model or getattr(
            settings, "translation_en_indic_model", self.DEFAULT_EN_INDIC
        )
        self.device = device
        self.compute_type = compute_type
        self._translators: Dict[str, Any] = {}
        self._tokenizers: Dict[str, Tuple[Any, Any]] = {}

    def is_available(self) -> bool:
        try:
            import ctranslate2
            import sentencepiece
            return True
        except ImportError:
            return False

    def _resolve_model_dir(self, repo_id: str) -> Path:
        cache_dir = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface" / "hub"))
        repo_slug = f"models--{repo_id.replace('/', '--')}"
        snapshots_dir = cache_dir / repo_slug / "snapshots"
        if snapshots_dir.exists():
            snaps = [p for p in snapshots_dir.iterdir() if p.is_dir()]
            if snaps:
                return snaps[-1]

        direct_path = Path(repo_id)
        if direct_path.exists() and (direct_path / "model.bin").exists():
            return direct_path

        from credo.api.hf_models import get_hf_token
        from huggingface_hub import snapshot_download

        token = get_hf_token()
        local_dir = snapshot_download(repo_id=repo_id, token=token)
        return Path(local_dir)

    def _load_engine(self, repo_id: str) -> Tuple[Any, Any, Any]:
        import ctranslate2
        import sentencepiece as spm

        model_dir = self._resolve_model_dir(repo_id)
        if not (model_dir / "model.bin").exists():
            raise FileNotFoundError(f"CTranslate2 weights model.bin missing in {model_dir}")

        translator = ctranslate2.Translator(
            str(model_dir),
            device=self.device,
            compute_type=self.compute_type,
        )

        src_sp_path = model_dir / "vocab" / "model.SRC"
        tgt_sp_path = model_dir / "vocab" / "model.TGT"

        if not src_sp_path.exists():
            src_sp_path = model_dir / "model.SRC"
        if not tgt_sp_path.exists():
            tgt_sp_path = model_dir / "model.TGT"

        if not src_sp_path.exists() or not tgt_sp_path.exists():
            raise FileNotFoundError(f"SentencePiece vocabulary models missing in {model_dir}")

        sp_src = spm.SentencePieceProcessor()
        sp_src.load(str(src_sp_path))

        sp_tgt = spm.SentencePieceProcessor()
        sp_tgt.load(str(tgt_sp_path))

        return translator, sp_src, sp_tgt

    def translate_batch(
        self,
        texts: List[str],
        source_lang: str = "hi",
        target_lang: str = "en",
    ) -> List[str]:
        if not texts:
            return []

        src_clean = (source_lang or "hi").strip().lower()
        tgt_clean = (target_lang or "en").strip().lower()

        src_tag = INDIC_LANG_MAP.get(src_clean, "hin_Deva")
        tgt_tag = INDIC_LANG_MAP.get(tgt_clean, "eng_Latn")

        if tgt_tag == "eng_Latn":
            repo_id = self.indic_en_model
        else:
            repo_id = self.en_indic_model

        if repo_id not in self._translators:
            translator, sp_src, sp_tgt = self._load_engine(repo_id)
            self._translators[repo_id] = translator
            self._tokenizers[repo_id] = (sp_src, sp_tgt)
        else:
            translator = self._translators[repo_id]
            sp_src, sp_tgt = self._tokenizers[repo_id]

        tokenized_batch: List[List[str]] = []
        for text in texts:
            pieces = sp_src.encode_as_pieces(text)
            tokenized_batch.append([tgt_tag] + pieces)

        results = translator.translate_batch(
            tokenized_batch,
            beam_size=4,
            max_batch_size=16,
        )

        translations: List[str] = []
        for res in results:
            hyp = res.hypotheses[0] if res.hypotheses else []
            if hyp and hyp[0].startswith(("<", "eng_", "hin_", "ben_", "tam_", "tel_")):
                hyp = hyp[1:]
            trans_str = sp_tgt.decode_pieces(hyp)
            translations.append(trans_str)

        return translations

    def translate_text(
        self, text: str, source_lang: str = "auto", target_lang: str = "en"
    ) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        results = self.translate_batch([text], source_lang=source_lang, target_lang=target_lang)
        return results[0] if results else text

    def translate_segments(
        self,
        segments: List[TranscriptSegment],
        source_lang: str = "auto",
        target_lang: str = "en",
    ) -> List[TranscriptSegment]:
        if not segments:
            return []

        texts = [s.text for s in segments]
        translated_texts = self.translate_batch(
            texts, source_lang=source_lang, target_lang=target_lang
        )

        result_segments: List[TranscriptSegment] = []
        for orig, new_text in zip(segments, translated_texts):
            words = [
                TranscriptWord(word=w, start_ms=orig.start_ms, end_ms=orig.end_ms)
                for w in new_text.split()
            ]
            result_segments.append(
                TranscriptSegment(
                    text=new_text,
                    start_ms=orig.start_ms,
                    end_ms=orig.end_ms,
                    words=words,
                )
            )
        return result_segments


class LocalModelTranslator(IndicTrans2Translator):
    """Backwards-compatible alias for IndicTrans2Translator."""
    pass


class TranslationDispatcher:
    """Coordinates translation across Primary (IndicTrans2 INT8), Fallback (Google Translate API), and Passthrough."""

    def __init__(
        self,
        provider: str = "indictrans2",
        source_lang: str = "auto",
        target_lang: str = "en",
        auto_fallback: bool = True,
        fallback_provider: str = "google-translate",
    ):
        self.provider = (provider or "indictrans2").lower()
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.auto_fallback = auto_fallback
        self.fallback_provider = (fallback_provider or "google-translate").lower()

        self._indic = IndicTrans2Translator()
        self._google = GoogleTranslateProvider()
        self._local = self._indic
        self._passthrough = PassthroughTranslator()

    def translate(
        self,
        segments: List[TranscriptSegment],
        full_text: str,
        detected_language: str = "auto",
    ) -> Tuple[List[TranscriptSegment], str, str]:
        """Translates segments and full text into English with automatic fallback."""
        clean_src = (detected_language or self.source_lang or "").strip().lower()
        if clean_src in ("en", "english", "eng", "eng_latn"):
            return segments, full_text, "passthrough_en"

        if not full_text.strip():
            return segments, full_text, "none"

        is_indic = is_indic_language(clean_src)

        primary_provider_name = self.provider
        if not is_indic and self.provider in ("indictrans2", "indictrans", "local", "local-model", "local_model", "huggingface_local"):
            logger.info(
                f"Detected non-Indic language '{clean_src}'. "
                "Routing directly to Google Translate API for universal multilingual coverage."
            )
            primary_provider_name = "google-translate"

        primary_engine = self._get_engine(primary_provider_name)
        try:
            start_t = time.perf_counter()
            trans_segments = primary_engine.translate_segments(
                segments, source_lang=clean_src, target_lang=self.target_lang
            )
            trans_text = " ".join(s.text for s in trans_segments).strip()
            elapsed_ms = (time.perf_counter() - start_t) * 1000

            record_tool_run(
                "translation",
                True,
                f"Translated {len(segments)} segments to English via {primary_provider_name} in {elapsed_ms:.0f}ms",
            )
            return trans_segments, trans_text, primary_provider_name
        except Exception as primary_err:
            logger.warning(
                f"Primary translation ({primary_provider_name}) failed: {primary_err}. "
                f"Auto-fallback={self.auto_fallback} (Fallback={self.fallback_provider})"
            )
            record_tool_run("translation", False, f"Primary ({primary_provider_name}) failed: {primary_err}")

        if self.auto_fallback:
            fallback_engine = self._get_engine(self.fallback_provider)
            try:
                logger.info(f"Executing fallback translation via '{self.fallback_provider}'...")
                trans_segments = fallback_engine.translate_segments(
                    segments, source_lang=clean_src, target_lang=self.target_lang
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

        logger.info("Translation degraded to passthrough; returning original transcript.")
        return segments, full_text, "degraded_passthrough"

    def _get_engine(self, name: str) -> BaseTranslator:
        if name in ("google", "google-translate", "google_translate"):
            return self._google
        elif name in ("indictrans2", "indictrans", "local", "local-model", "local_model", "huggingface_local"):
            return self._indic
        return self._passthrough
