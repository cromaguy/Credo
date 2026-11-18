"""Modular multilingual translation subsystem for Credo.

Provides a unified translation interface supporting:
1. IndicTrans2Translator:
   - Primary: Community ONNX INT8 (hari31416/indictrans2-*-dist-200M-ONNX-int8) for lightweight, ungated ~320MB on-device inference.
   - Official PyTorch: ai4bharat/indictrans2-*-dist-200M (Transformers Seq2Seq).
   - Legacy CTranslate2 fallback if existing model.bin is detected.
2. GoogleTranslateProvider: Cloud API or Zero-Config auto-detect endpoint for 130+ languages and Hinglish.
3. SmartMultilingualRouter: Detects code-switched, mixed-language segments (English + Hindi + Hinglish + other languages)
   in a single video and routes each segment to its optimal translation engine.
4. PassthroughTranslator: Zero-overhead pass-through for English or disabled mode.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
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

# Language code mapping for IndicTrans2 BCP-47 tags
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

INDIC_SCRIPT_RANGES: List[Tuple[str, str, str]] = [
    ("\u0900", "\u097F", "hin_Deva"),  # Devanagari (Hindi, Marathi, Nepali, Sanskrit, Maithili)
    ("\u0980", "\u09FF", "ben_Beng"),  # Bengali / Assamese
    ("\u0A00", "\u0A7F", "pan_Guru"),  # Gurmukhi (Punjabi)
    ("\u0A80", "\u0AFF", "guj_Gujr"),  # Gujarati
    ("\u0B00", "\u0B7F", "ory_Orya"),  # Odia
    ("\u0B80", "\u0BFF", "tam_Taml"),  # Tamil
    ("\u0C00", "\u0C7F", "tel_Telu"),  # Telugu
    ("\u0C80", "\u0CFF", "kan_Knda"),  # Kannada
    ("\u0D00", "\u0D7F", "mal_Mlym"),  # Malayalam
    ("\u0600", "\u06FF", "urd_Arab"),  # Urdu / Arabic
]

CORE_ENGLISH_FUNCTION_WORDS = {
    "the", "is", "are", "was", "were", "and", "that", "this", "have", "has", "had",
    "with", "for", "from", "they", "we", "you", "it", "its", "their", "our", "what",
    "which", "who", "when", "where", "why", "how", "been", "would", "could", "should",
    "there", "here", "these", "those", "an", "at", "by", "in", "of", "on", "to", "will",
    "can", "about", "just", "not", "as", "but", "or", "if", "so", "my", "your", "be",
}

COMMON_ENGLISH_WORDS = {
    "hello", "world", "news", "report", "video", "authentic", "breaking", "claim",
    "fake", "real", "check", "speech", "fact", "series", "police", "minister",
    "government", "election", "court", "today", "people", "good", "morning", "afternoon",
    "clip", "audio", "image", "source", "evidence", "analysis", "verified", "watch",
    "genuine", "deepfake", "manipulated", "altered", "ai", "original", "true", "false",
    "statement", "official", "media", "press", "interview", "footage", "broadcast", "channel",
    "camera", "cctv",
}

COMMON_HINGLISH_WORDS = {
    "hai", "hain", "hote", "hoti", "hota", "mein", "ki", "ke", "ka",
    "aur", "kya", "kyun", "nahi", "nahin", "yeh", "woh", "bhi", "toh",
    "kare", "karein", "karna", "karte", "karta", "kiya", "gaya", "gayi", "gaye", "raha",
    "rahe", "rahi", "tha", "thi", "baat", "apne", "apna", "hum", "tum", "aap",
    "bohot", "bahut", "achha", "accha", "sahi", "galat", "aisa", "waise",
    "dekho", "kuch", "matlab", "ab", "jab", "tab", "kaise", "aise", "unka", "inka", "mera",
    "paas", "wale", "wali", "kisi", "sabse", "lekin", "magar",
}


def interpolate_word_timestamps(
    words: List[str], start_ms: int, end_ms: int
) -> List[TranscriptWord]:
    """Generates monotonically increasing, interpolated word timestamps within a segment window."""
    if not words:
        return []
    n = len(words)
    total_duration = max(0, end_ms - start_ms)
    if n == 1 or total_duration == 0:
        return [TranscriptWord(word=w, start_ms=start_ms, end_ms=end_ms) for w in words]

    duration_per_word = total_duration / n
    result: List[TranscriptWord] = []
    for i, w in enumerate(words):
        w_start = int(start_ms + i * duration_per_word)
        w_end = int(start_ms + (i + 1) * duration_per_word) if i < n - 1 else end_ms
        result.append(TranscriptWord(word=w, start_ms=w_start, end_ms=max(w_start, w_end)))
    return result


def _ensure_indic_toolkit_compat() -> None:
    """Ensures transformers.tokenization_utils compatibility with IndicTransToolkit."""
    import sys
    try:
        import transformers.tokenization_utils_base as tub
        if "transformers.tokenization_utils" not in sys.modules:
            sys.modules["transformers.tokenization_utils"] = tub
    except Exception:
        pass


def is_indic_language(lang_code: str) -> bool:
    """True if the given language code or name represents an Indic language."""
    if not lang_code:
        return False
    norm = lang_code.strip().lower()
    return norm in INDIC_LANG_MAP and norm not in ("en", "english", "eng", "eng_latn")


def detect_indic_script(text: str) -> Optional[str]:
    """Detects if text contains characters from any Indic script block and returns its BCP-47 tag."""
    if not text:
        return None
    for start, end, code in INDIC_SCRIPT_RANGES:
        if any(start <= ch <= end for ch in text):
            return code
    return None


def classify_segment_routing(text: str, default_lang: str = "auto") -> Tuple[str, str]:
    """Classifies a transcript segment into routing targets.

    Returns:
        Tuple of (target, lang_code) where:
        - target is 'indic', 'passthrough', or 'google'
        - lang_code is the detected BCP-47 code or 'auto'
    """
    if not text or not text.strip():
        return ("passthrough", "eng_Latn")

    indic_lang = detect_indic_script(text)
    if indic_lang:
        return ("indic", indic_lang)

    if not any(c.isalpha() for c in text):
        return ("passthrough", "eng_Latn")

    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    if not words:
        return ("passthrough", "eng_Latn")

    hinglish_count = sum(1 for w in words if w in COMMON_HINGLISH_WORDS)
    if hinglish_count > 0:
        return ("google", "auto")

    clean_def = (default_lang or "").strip().lower()
    if clean_def in ("en", "english", "eng", "eng_latn"):
        return ("passthrough", "eng_Latn")

    if clean_def not in ("auto", "none", "") and not is_indic_language(clean_def):
        return ("google", clean_def)

    english_func_count = sum(1 for w in words if w in CORE_ENGLISH_FUNCTION_WORDS)
    if english_func_count > 0 or any(w in COMMON_ENGLISH_WORDS for w in words):
        return ("passthrough", "eng_Latn")

    return ("google", "auto")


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
    - Cloud API Mode: Authenticated requests via official Google Cloud Translation API if key is set.
    - Zero-Config Mode: Fallback HTTP translation requests with automatic language detection (sl=auto).
    """

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: float = 8.0):
        self.api_key = api_key or getattr(settings, "google_translate_api_key", None)
        self.timeout = timeout_seconds

    def is_available(self) -> bool:
        return True

    def _clean_lang(self, code: str) -> str:
        if not code or code.lower() in ("auto", "none", "detect"):
            return "auto"
        norm = code.strip().lower()
        if norm.startswith("hin_") or norm == "hin":
            return "hi"
        if norm.startswith("eng_") or norm == "eng":
            return "en"
        return norm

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
                translated = html.unescape(translated).strip()
                self._cache_result(cache_key, translated)
                return translated
            except Exception as e:
                logger.warning(f"Google Cloud Translate API error ({e}); falling back to zero-config.")

        try:
            translated = self._translate_with_zero_config(text, s_lang, t_lang)
            translated = html.unescape(translated).strip()
            self._cache_result(cache_key, translated)
            return translated
        except Exception as e:
            logger.warning(f"Google Translate zero-config request failed: {e}")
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
            parts = re.split(r"\s*<+\s*SEG_SPLIT\s*>+\s*", translated_full, flags=re.IGNORECASE)
            if len(parts) != len(segments):
                raise ValueError(
                    f"Batch delimiter count mismatch: expected {len(segments)} parts, got {len(parts)}"
                )

            translated_segments: List[TranscriptSegment] = []
            for idx, orig_seg in enumerate(segments):
                new_text = parts[idx].strip() if parts[idx].strip() else orig_seg.text
                words = interpolate_word_timestamps(
                    new_text.split(), orig_seg.start_ms, orig_seg.end_ms
                )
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

                words = interpolate_word_timestamps(
                    trans_text.split(), seg.start_ms, seg.end_ms
                )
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


class IndicTransONNXRunner:
    """Self-contained inference runner for hari31416 IndicTrans2 ONNX INT8 models."""

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        _ensure_indic_toolkit_compat()
        try:
            from IndicTransToolkit.processor import IndicProcessor
            self._ip = IndicProcessor(inference=True)
        except Exception:
            self._ip = None

        self._src_tok = Tokenizer.from_file(str(model_dir / "tokenizer_src.json"))
        self._tgt_tok = Tokenizer.from_file(str(model_dir / "tokenizer_tgt.json"))
        self._meta: dict = json.loads((model_dir / "tokenizer_meta.json").read_text(encoding="utf-8"))

        gen_cfg_path = model_dir / "generation_config.json"
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}
        self._decoder_start_id: int = int(gen_cfg.get("decoder_start_token_id", 2))
        self._eos_id: int = int(gen_cfg.get("eos_token_id", 2))

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 2
        sess_opts.intra_op_num_threads = 4

        self._enc = ort.InferenceSession(str(model_dir / "encoder_model.onnx"), sess_opts, providers=providers)
        self._dec = ort.InferenceSession(str(model_dir / "decoder_model.onnx"), sess_opts, providers=providers)
        self._dec_past = ort.InferenceSession(
            str(model_dir / "decoder_with_past_model.onnx"), sess_opts, providers=providers
        )
        self._num_layers: int = (len(self._dec.get_outputs()) - 1) // 4

    def translate_single(
        self, text: str, src_lang: str, tgt_lang: str, max_new_tokens: int = 128
    ) -> str:
        import numpy as np

        if self._ip:
            if hasattr(self._ip, "_placeholder_entity_maps"):
                self._ip._placeholder_entity_maps.queue.clear()
            prefixed = self._ip.preprocess_batch([text], src_lang=src_lang, tgt_lang=tgt_lang)[0]
        else:
            prefixed = f"{src_lang} {tgt_lang} {text}"

        encoded = self._src_tok.encode(prefixed)
        input_ids = np.array(
            [[i if i < self._meta["src_dict_size"] else self._meta["unk_id"] for i in encoded.ids]],
            dtype=np.int64,
        )
        attn_mask = np.array([encoded.attention_mask], dtype=np.int64)

        enc_out = self._enc.run(["last_hidden_state"], {"input_ids": input_ids, "attention_mask": attn_mask})[0]

        decoder_input_ids = np.array([[self._decoder_start_id]], dtype=np.int64)
        output_ids: List[int] = [self._decoder_start_id]
        past_outputs: Optional[List[np.ndarray]] = None

        for step in range(max_new_tokens):
            if step == 0:
                dec_out = self._dec.run(
                    None,
                    {
                        "input_ids": decoder_input_ids,
                        "encoder_hidden_states": enc_out,
                        "encoder_attention_mask": attn_mask,
                    },
                )
            else:
                feed: Dict[str, np.ndarray] = {
                    "input_ids": decoder_input_ids,
                    "encoder_attention_mask": attn_mask,
                }
                for i in range(self._num_layers):
                    base = i * 4
                    feed[f"past_key_values.{i}.decoder.key"] = past_outputs[base]
                    feed[f"past_key_values.{i}.decoder.value"] = past_outputs[base + 1]
                    feed[f"past_key_values.{i}.encoder.key"] = past_outputs[base + 2]
                    feed[f"past_key_values.{i}.encoder.value"] = past_outputs[base + 3]
                dec_out = self._dec_past.run(None, feed)

            logits = dec_out[0]
            past_outputs = list(dec_out[1:])
            next_id = int(np.argmax(logits[0, -1, :]))
            output_ids.append(next_id)
            if next_id == self._eos_id:
                break
            decoder_input_ids = np.array([[next_id]], dtype=np.int64)

        safe_ids = [i if i < self._meta["tgt_dict_size"] else self._meta["unk_id"] for i in output_ids]
        raw_decoded = self._tgt_tok.decode(safe_ids, skip_special_tokens=True)
        if self._ip:
            post = self._ip.postprocess_batch([raw_decoded], lang=tgt_lang)
            return post[0]
        return raw_decoded


class IndicTransPyTorchRunner:
    """Inference runner for official ai4bharat/indictrans2 PyTorch models."""

    def __init__(self, repo_id_or_dir: Path | str, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        _ensure_indic_toolkit_compat()
        try:
            from IndicTransToolkit.processor import IndicProcessor
            self._ip = IndicProcessor(inference=True)
        except Exception:
            self._ip = None

        from credo.api.hf_models import get_hf_token
        token = get_hf_token()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(repo_id_or_dir), trust_remote_code=True, token=token)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(repo_id_or_dir),
            trust_remote_code=True,
            token=token,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()

    def translate_batch(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        import torch

        if self._ip:
            if hasattr(self._ip, "_placeholder_entity_maps"):
                self._ip._placeholder_entity_maps.queue.clear()
            prefixed = self._ip.preprocess_batch(texts, src_lang=src_lang, tgt_lang=tgt_lang)
        else:
            prefixed = [f"{src_lang} {tgt_lang} {t}" for t in texts]

        inputs = self.tokenizer(prefixed, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=256, num_beams=4)
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        if self._ip:
            return self._ip.postprocess_batch(decoded, lang=tgt_lang)
        return decoded


class IndicTrans2Translator(BaseTranslator):
    """Bidirectional on-device Neural Machine Translation using AI4Bharat IndicTrans2.

    Supports:
    - Community ONNX INT8: hari31416/indictrans2-*-dist-200M-ONNX-int8 (~320MB, ungated, onnxruntime)
    - Official PyTorch: ai4bharat/indictrans2-*-dist-200M (gated, transformers seq2seq)
    - Legacy CTranslate2: AI-pro11/indictrans2-*-ct2-int8
    """

    DEFAULT_INDIC_EN = "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"
    DEFAULT_EN_INDIC = "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8"
    OFFICIAL_INDIC_EN = "ai4bharat/indictrans2-indic-en-dist-200M"
    OFFICIAL_EN_INDIC = "ai4bharat/indictrans2-en-indic-dist-200M"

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
        self._runners: Dict[str, Any] = {}

    def is_available(self) -> bool:
        try:
            import onnxruntime
            return True
        except ImportError:
            try:
                import torch
                import transformers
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
        if direct_path.exists():
            return direct_path

        from credo.api.hf_models import get_hf_token
        from huggingface_hub import snapshot_download

        token = get_hf_token()
        local_dir = snapshot_download(repo_id=repo_id, token=token)
        return Path(local_dir)

    def _load_engine(self, repo_id: str) -> Any:
        model_dir = self._resolve_model_dir(repo_id)

        if (model_dir / "encoder_model.onnx").exists():
            return IndicTransONNXRunner(model_dir, device=self.device)

        if (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists() or (model_dir / "config.json").exists():
            return IndicTransPyTorchRunner(model_dir, device=self.device)

        if (model_dir / "model.bin").exists():
            import ctranslate2
            import sentencepiece as spm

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

            sp_src = spm.SentencePieceProcessor()
            sp_src.load(str(src_sp_path))
            sp_tgt = spm.SentencePieceProcessor()
            sp_tgt.load(str(tgt_sp_path))
            return ("ctranslate2", translator, sp_src, sp_tgt)

        raise FileNotFoundError(f"No compatible ONNX, PyTorch, or CTranslate2 model found in {model_dir}")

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

        repo_id = self.indic_en_model if tgt_tag == "eng_Latn" else self.en_indic_model

        if repo_id not in self._runners:
            runner = self._load_engine(repo_id)
            self._runners[repo_id] = runner
        else:
            runner = self._runners[repo_id]

        if isinstance(runner, IndicTransONNXRunner):
            return [runner.translate_single(t, src_lang=src_tag, tgt_lang=tgt_tag) for t in texts]

        if isinstance(runner, IndicTransPyTorchRunner):
            return runner.translate_batch(texts, src_lang=src_tag, tgt_lang=tgt_tag)

        if isinstance(runner, tuple) and runner[0] == "ctranslate2":
            _, translator, sp_src, sp_tgt = runner
            tokenized = []
            for t in texts:
                pieces = sp_src.encode_as_pieces(t)
                tokenized.append([tgt_tag] + pieces)
            results = translator.translate_batch(tokenized, beam_size=4, max_batch_size=16)
            out = []
            for res in results:
                hyp = res.hypotheses[0] if res.hypotheses else []
                if hyp and hyp[0].startswith(("<", "eng_", "hin_", "ben_", "tam_", "tel_")):
                    hyp = hyp[1:]
                out.append(sp_tgt.decode_pieces(hyp))
            return out

        return texts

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
            words = interpolate_word_timestamps(
                new_text.split(), orig.start_ms, orig.end_ms
            )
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
    """Coordinates translation across Primary (IndicTrans2 ONNX/PyTorch), Fallback (Google Translate API), and Passthrough."""

    def __init__(
        self,
        provider: str = "indictrans2",
        source_lang: str = "auto",
        target_lang: str = "en",
        auto_fallback: bool = True,
        fallback_provider: str = "google-translate",
        smart_multilingual: Optional[bool] = None,
    ):
        self.provider = (provider or "indictrans2").lower()
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.auto_fallback = auto_fallback
        self.fallback_provider = (fallback_provider or "google-translate").lower()
        self.smart_multilingual = (
            smart_multilingual
            if smart_multilingual is not None
            else bool(getattr(settings, "translation_smart_multilingual", True))
        )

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
        """Translates segments and full text into English with smart multilingual detection."""
        if not full_text.strip():
            return segments, full_text, "none"

        clean_src = (detected_language or self.source_lang or "").strip().lower()

        if not segments and full_text.strip():
            target, lang_tag = classify_segment_routing(full_text, default_lang=clean_src)
            if target == "passthrough":
                return [], full_text, "passthrough_en"
            engine = self._indic if target == "indic" else self._google
            try:
                src_l = lang_tag if target == "indic" else "auto"
                trans_text = engine.translate_text(
                    full_text, source_lang=src_l, target_lang=self.target_lang
                )
                tag = "indictrans2" if target == "indic" else "google-translate"
                return [], trans_text, tag
            except Exception as e:
                logger.warning(f"Translation of full_text without segments failed: {e}")
                if self.auto_fallback:
                    fb_engine = self._google if target == "indic" else self._indic
                    try:
                        trans_text = fb_engine.translate_text(
                            full_text, source_lang="auto", target_lang=self.target_lang
                        )
                        return [], trans_text, f"fallback_{self.fallback_provider}"
                    except Exception:
                        pass
                return [], full_text, "degraded_passthrough"

        if clean_src in ("en", "english", "eng", "eng_latn"):
            has_non_en = any(
                detect_indic_script(s.text)
                or any(w in COMMON_HINGLISH_WORDS for w in re.findall(r"[A-Za-z]+", s.text.lower()))
                for s in segments
            )
            if not has_non_en:
                return segments, full_text, "passthrough_en"

        if self.smart_multilingual and segments:
            classifications = [classify_segment_routing(s.text, default_lang=clean_src) for s in segments]
            all_passthrough = all(target == "passthrough" for target, _ in classifications)

            if all_passthrough:
                return segments, full_text, "passthrough_en"

            all_indic = all(target in ("indic", "passthrough") for target, _ in classifications)

            groups: List[Tuple[str, str, List[Tuple[int, TranscriptSegment]]]] = []
            for idx, (seg, (target, lang_tag)) in enumerate(zip(segments, classifications)):
                if groups and groups[-1][0] == target and groups[-1][1] == lang_tag:
                    groups[-1][2].append((idx, seg))
                else:
                    groups.append((target, lang_tag, [(idx, seg)]))

            result_segments: List[Optional[TranscriptSegment]] = [None] * len(segments)
            has_indic_translated = False
            has_google_translated = False

            for target, lang_tag, indexed_segs in groups:
                batch_segs = [s for _, s in indexed_segs]
                batch_indices = [i for i, _ in indexed_segs]

                if target == "passthrough":
                    for idx, seg in zip(batch_indices, batch_segs):
                        result_segments[idx] = seg

                elif target == "indic":
                    try:
                        trans_batch = self._indic.translate_segments(
                            batch_segs, source_lang=lang_tag, target_lang=self.target_lang
                        )
                        for idx, seg in zip(batch_indices, trans_batch):
                            result_segments[idx] = seg
                        has_indic_translated = True
                    except Exception as indic_err:
                        logger.warning(f"IndicTrans2 segment translation failed: {indic_err}; trying fallback.")
                        if self.auto_fallback:
                            try:
                                fb_batch = self._google.translate_segments(
                                    batch_segs, source_lang=lang_tag, target_lang=self.target_lang
                                )
                                for idx, seg in zip(batch_indices, fb_batch):
                                    result_segments[idx] = seg
                                has_google_translated = True
                                continue
                            except Exception as fb_err:
                                logger.warning(f"Fallback Google translation failed: {fb_err}")
                        for idx, seg in zip(batch_indices, batch_segs):
                            result_segments[idx] = seg

                elif target == "google":
                    try:
                        google_batch = self._google.translate_segments(
                            batch_segs, source_lang="auto", target_lang=self.target_lang
                        )
                        for idx, seg in zip(batch_indices, google_batch):
                            result_segments[idx] = seg
                        has_google_translated = True
                    except Exception as g_err:
                        logger.warning(f"Google segment translation failed: {g_err}")
                        for idx, seg in zip(batch_indices, batch_segs):
                            result_segments[idx] = seg

            final_segments = [s for s in result_segments if s is not None]
            final_full_text = " ".join(s.text for s in final_segments).strip()

            if not has_indic_translated and not has_google_translated:
                tag = "degraded_passthrough"
            elif all_indic and has_indic_translated and not has_google_translated:
                tag = "indictrans2"
            elif all_indic and has_google_translated and not has_indic_translated:
                tag = "fallback_google-translate"
            elif clean_src not in ("auto", "none", "") and not is_indic_language(clean_src):
                tag = "google-translate"
            else:
                tag = "smart_multilingual"

            record_tool_run(
                "translation",
                True,
                f"Smart multilingual translation normalized {len(final_segments)} segments to English ({tag})",
            )
            return final_segments, final_full_text, tag

        is_indic = is_indic_language(clean_src)
        primary_provider_name = self.provider
        if not is_indic and self.provider in ("indictrans2", "indictrans", "local", "local-model", "local_model", "huggingface_local"):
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
            logger.warning(f"Primary translation ({primary_provider_name}) failed: {primary_err}")

        if self.auto_fallback:
            fallback_engine = self._get_engine(self.fallback_provider)
            try:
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

        return segments, full_text, "degraded_passthrough"

    def _get_engine(self, name: str) -> BaseTranslator:
        if name in ("google", "google-translate", "google_translate"):
            return self._google
        elif name in ("indictrans2", "indictrans", "local", "local-model", "local_model", "huggingface_local"):
            return self._indic
        return self._passthrough
