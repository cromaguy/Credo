"""Unit and integration tests for the translation engine, IndicTrans2 INT8,
Google Translate fallback, Whisper auto selection, and task model fallback routing.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from credo.api.app import app
from credo.config import settings
from credo.detectors.fallback_dispatcher import FallbackDispatcher, ModelExecutionTelemetry
from credo.preprocessing.transcriber import resolve_auto_asr_model
from credo.preprocessing.translator import (
    GoogleTranslateProvider,
    IndicTrans2Translator,
    PassthroughTranslator,
    TranslationDispatcher,
    is_indic_language,
)
from credo.schemas import TranscriptSegment, TranscriptWord

client = TestClient(app)


def test_whisper_auto_model_resolution_cpu():
    """Verifies that auto resolution chooses a lightweight model on CPU for long audio."""
    model = resolve_auto_asr_model(device="cpu", duration_s=300.0, compute_type="int8")
    assert model in ("small", "base")

    model_short = resolve_auto_asr_model(device="cpu", duration_s=30.0, compute_type="int8")
    assert model_short in ("turbo", "small", "base")


def test_passthrough_translator():
    """Verifies that passthrough translator does not modify text or segments."""
    translator = PassthroughTranslator()
    assert translator.is_available() is True

    text = "Hello world"
    assert translator.translate_text(text, source_lang="en", target_lang="en") == text

    segments = [
        TranscriptSegment(text="Hello", start_ms=0, end_ms=500, words=[TranscriptWord(word="Hello", start_ms=0, end_ms=500)])
    ]
    assert translator.translate_segments(segments, source_lang="en", target_lang="en") == segments


def test_google_translate_clean_lang():
    provider = GoogleTranslateProvider()
    assert provider._clean_lang("auto") == "auto"
    assert provider._clean_lang("HI") == "hi"
    assert provider._clean_lang("detect") == "auto"
    assert provider._clean_lang("") == "auto"


def test_is_indic_language():
    assert is_indic_language("hi") is True
    assert is_indic_language("hindi") is True
    assert is_indic_language("bn") is True
    assert is_indic_language("ta") is True
    assert is_indic_language("te") is True
    assert is_indic_language("en") is False
    assert is_indic_language("es") is False
    assert is_indic_language("fr") is False
    assert is_indic_language("") is False


def test_indictrans2_translator_mock(monkeypatch):
    """Verifies IndicTrans2 execution and batch translation mapping."""
    translator = IndicTrans2Translator()
    assert translator.is_available() is True

    def mock_translate_batch(texts, source_lang="hi", target_lang="en"):
        return ["This is a test video" for _ in texts]

    monkeypatch.setattr(translator, "translate_batch", mock_translate_batch)

    segments = [
        TranscriptSegment(text="यह एक परीक्षण वीडियो है", start_ms=0, end_ms=1200, words=[])
    ]
    translated = translator.translate_segments(segments, source_lang="hi", target_lang="en")
    assert len(translated) == 1
    assert translated[0].text == "This is a test video"
    assert translated[0].start_ms == 0
    assert translated[0].end_ms == 1200
    assert len(translated[0].words) == 5


def test_google_translate_segment_batching(monkeypatch):
    """Verifies that segment batches are joined and translated preserving boundaries."""
    provider = GoogleTranslateProvider()

    def mock_translate_text(text, source_lang="auto", target_lang="en"):
        return text.replace("नमस्ते", "Hello").replace("दुनिया", "World")

    monkeypatch.setattr(provider, "translate_text", mock_translate_text)

    segments = [
        TranscriptSegment(text="नमस्ते", start_ms=0, end_ms=1000, words=[]),
        TranscriptSegment(text="दुनिया", start_ms=1000, end_ms=2000, words=[]),
    ]

    translated = provider.translate_segments(segments, source_lang="hi", target_lang="en")
    assert len(translated) == 2
    assert translated[0].text == "Hello"
    assert translated[0].start_ms == 0
    assert translated[0].end_ms == 1000
    assert translated[1].text == "World"
    assert translated[1].start_ms == 1000
    assert translated[1].end_ms == 2000


def test_translation_dispatcher_english_passthrough():
    """English speech should bypass translation completely with zero overhead."""
    dispatcher = TranslationDispatcher(provider="indictrans2", target_lang="en")
    segments = [
        TranscriptSegment(text="Authentic breaking news report", start_ms=0, end_ms=1500, words=[])
    ]
    full_text = "Authentic breaking news report"

    res_segs, res_text, tag = dispatcher.translate(segments, full_text, detected_language="en")
    assert tag == "passthrough_en"
    assert res_text == full_text
    assert res_segs == segments


def test_translation_dispatcher_primary_indictrans2(monkeypatch):
    """When IndicTrans2 is available, primary translation succeeds."""
    dispatcher = TranslationDispatcher(provider="indictrans2", auto_fallback=True, fallback_provider="google-translate")

    def mock_indic_translate(segments, source_lang="auto", target_lang="en"):
        return [TranscriptSegment(text="Translated via IndicTrans2", start_ms=s.start_ms, end_ms=s.end_ms, words=[]) for s in segments]

    monkeypatch.setattr(dispatcher._indic, "translate_segments", mock_indic_translate)

    segments = [TranscriptSegment(text="परीक्षण", start_ms=0, end_ms=1000, words=[])]
    res_segs, res_text, tag = dispatcher.translate(segments, "परीक्षण", detected_language="hi")
    assert tag == "indictrans2"
    assert res_text == "Translated via IndicTrans2"


def test_translation_dispatcher_fallback_to_google(monkeypatch):
    """When IndicTrans2 weights fail to load, dispatcher triggers Google Translate fallback."""
    dispatcher = TranslationDispatcher(
        provider="indictrans2",
        auto_fallback=True,
        fallback_provider="google-translate",
    )

    def failing_indic(*args, **kwargs):
        raise FileNotFoundError("model.bin not downloaded yet")

    def mock_google(segments, source_lang="auto", target_lang="en"):
        return [TranscriptSegment(text="Translated via Google Fallback", start_ms=s.start_ms, end_ms=s.end_ms, words=[]) for s in segments]

    monkeypatch.setattr(dispatcher._indic, "translate_segments", failing_indic)
    monkeypatch.setattr(dispatcher._google, "translate_segments", mock_google)

    segments = [TranscriptSegment(text="परीक्षण", start_ms=0, end_ms=1000, words=[])]
    full_text = "परीक्षण"

    res_segs, res_text, tag = dispatcher.translate(segments, full_text, detected_language="hi")
    assert tag == "fallback_google-translate"
    assert res_text == "Translated via Google Fallback"


def test_translation_dispatcher_non_indic_routing(monkeypatch):
    """When non-Indic language (e.g. Spanish) is detected, routes directly to Google Translate."""
    dispatcher = TranslationDispatcher(provider="indictrans2", auto_fallback=True, fallback_provider="google-translate")

    def mock_google(segments, source_lang="auto", target_lang="en"):
        return [TranscriptSegment(text="Hello from Spanish", start_ms=s.start_ms, end_ms=s.end_ms, words=[]) for s in segments]

    monkeypatch.setattr(dispatcher._google, "translate_segments", mock_google)

    segments = [TranscriptSegment(text="Hola mundo", start_ms=0, end_ms=1000, words=[])]
    res_segs, res_text, tag = dispatcher.translate(segments, "Hola mundo", detected_language="es")
    assert tag == "google-translate"
    assert res_text == "Hello from Spanish"


def test_fallback_dispatcher_sequential():
    """Sequential mode executes primary, and on error executes fallback."""
    def primary_fail():
        raise ValueError("Primary OOM")

    def fallback_ok():
        return {"verdict": "authentic"}

    res, telemetry = FallbackDispatcher.execute_with_fallback(
        task_name="claim_verification",
        primary_fn=primary_fail,
        primary_provider="ollama",
        primary_model="llama3",
        fallback_fn=fallback_ok,
        fallback_provider="openai",
        fallback_model="gpt-4o",
        mode="sequential",
    )
    assert res == {"verdict": "authentic"}
    assert telemetry.was_fallback is True
    assert telemetry.executed_provider == "openai"


def test_fallback_dispatcher_parallel():
    """Parallel race executes concurrently and returns first successful result."""
    def primary_ok():
        return "primary_result"

    def fallback_ok():
        return "fallback_result"

    res, telemetry = FallbackDispatcher.execute_with_fallback(
        task_name="claim_verification",
        primary_fn=primary_ok,
        primary_provider="ollama",
        primary_model="llama3",
        fallback_fn=fallback_ok,
        fallback_provider="huggingface",
        fallback_model="meta-llama/Llama-3-8B",
        mode="parallel",
    )
    assert res in ("primary_result", "fallback_result")
    assert telemetry.task == "claim_verification"


def test_api_translation_settings(tmp_path, monkeypatch):
    """Tests GET and POST /api/v1/settings/translation."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    resp = client.get("/api/v1/settings/translation")
    assert resp.status_code == 200
    data = resp.json()
    assert "enabled" in data
    assert "provider" in data
    assert "target_language" in data
    assert any(lang["code"] == "hi" for lang in data["supported_languages"])

    payload = {
        "enabled": True,
        "provider": "indictrans2",
        "source_language": "hi",
        "target_language": "en",
        "auto_fallback": True,
        "fallback_provider": "google-translate",
    }
    resp_post = client.post("/api/v1/settings/translation", json=payload)
    assert resp_post.status_code == 200
    post_data = resp_post.json()
    assert post_data["source_language"] == "hi"
    assert post_data["target_language"] == "en"
    assert post_data["provider"] == "indictrans2"
    assert post_data["fallback_provider"] == "google-translate"


def test_api_task_model_routing(tmp_path, monkeypatch):
    """Tests GET, POST, and SWAP on /api/v1/settings/models/tasks."""
    monkeypatch.setattr(settings, "credo_data_dir", str(tmp_path))

    resp = client.get("/api/v1/settings/models/tasks")
    assert resp.status_code == 200
    data = resp.json()
    assert "tasks" in data
    assert "claim_verification" in data["tasks"]
    assert "text_translation" in data["tasks"]
    assert "speech_transcription" in data["tasks"]

    swap_resp = client.post("/api/v1/settings/models/tasks/swap", json={"task": "claim_verification"})
    assert swap_resp.status_code == 200
    swap_data = swap_resp.json()
    assert swap_data["status"] == "ok"
    assert swap_data["task"] == "claim_verification"


def test_api_hf_models_endpoints():
    """Tests GET /api/v1/settings/hf/catalog and GET /api/v1/settings/hf/models."""
    cat_resp = client.get("/api/v1/settings/hf/catalog")
    assert cat_resp.status_code == 200
    cat_data = cat_resp.json()
    assert "models" in cat_data
    assert "claim_verification" in cat_data["models"]
    assert "text_translation" in cat_data["models"]

    models_resp = client.get("/api/v1/settings/hf/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert "installed" in models_data


def test_ai4bharat_model_defaults():
    """Verifies that IndicTrans2 defaults point to AI4Bharat / ONNX INT8 models from the image."""
    from credo.preprocessing.translator import IndicTrans2Translator
    assert IndicTrans2Translator.DEFAULT_INDIC_EN == "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"
    assert IndicTrans2Translator.DEFAULT_EN_INDIC == "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8"
    assert IndicTrans2Translator.OFFICIAL_INDIC_EN == "ai4bharat/indictrans2-indic-en-dist-200M"
    assert IndicTrans2Translator.OFFICIAL_EN_INDIC == "ai4bharat/indictrans2-en-indic-dist-200M"
    assert settings.translation_indic_en_model == "hari31416/indictrans2-indic-en-dist-200M-ONNX-int8"
    assert settings.translation_en_indic_model == "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8"


def test_classify_segment_routing():
    """Verifies smart script, language, and Hinglish routing classification."""
    from credo.preprocessing.translator import classify_segment_routing

    target, tag = classify_segment_routing("Welcome back to our fact check series.")
    assert target == "passthrough"
    assert tag == "eng_Latn"

    target, tag = classify_segment_routing("यह वीडियो सोशल मीडिया पर वायरल हो रहा है।")
    assert target == "indic"
    assert tag == "hin_Deva"

    target, tag = classify_segment_routing("இது ஒரு பொய்யான காணொளி ஆகும்")
    assert target == "indic"
    assert tag == "tam_Taml"

    target, tag = classify_segment_routing("এটি একটি জাল ভিডিও যা ভাইরাল হয়েছে")
    assert target == "indic"
    assert tag == "ben_Beng"

    target, tag = classify_segment_routing("yeh video bilkul fake hai aur isme deepfake use kiya gaya hai")
    assert target == "google"
    assert tag == "auto"

    target, tag = classify_segment_routing("Este video es completamente falso", default_lang="es")
    assert target == "google"
    assert tag == "es"


def test_smart_multilingual_mixed_video_dispatcher(monkeypatch):
    """Verifies end-to-end processing of a mixed multilingual video with English, Hindi, and Hinglish."""
    dispatcher = TranslationDispatcher(provider="indictrans2", auto_fallback=True)

    def mock_indic_translate(segments, source_lang="auto", target_lang="en"):
        return [
            TranscriptSegment(
                text="This video is going viral on social media.",
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                words=[TranscriptWord(word=w, start_ms=s.start_ms, end_ms=s.end_ms) for w in "This video is going viral on social media.".split()]
            )
            for s in segments
        ]

    def mock_google_translate(segments, source_lang="auto", target_lang="en"):
        return [
            TranscriptSegment(
                text="but this is completely fake news",
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                words=[TranscriptWord(word=w, start_ms=s.start_ms, end_ms=s.end_ms) for w in "but this is completely fake news".split()]
            )
            for s in segments
        ]

    monkeypatch.setattr(dispatcher._indic, "translate_segments", mock_indic_translate)
    monkeypatch.setattr(dispatcher._google, "translate_segments", mock_google_translate)

    mixed_segments = [
        TranscriptSegment(text="Hello and welcome to our investigation.", start_ms=0, end_ms=2000, words=[]),
        TranscriptSegment(text="यह वीडियो सोशल मीडिया पर वायरल हो रहा है।", start_ms=2000, end_ms=5000, words=[]),
        TranscriptSegment(text="lekin yeh bilkul fake news hai", start_ms=5000, end_ms=8000, words=[]),
        TranscriptSegment(text="Let us inspect the metadata.", start_ms=8000, end_ms=10000, words=[]),
    ]
    full_text = "Hello and welcome to our investigation. यह वीडियो सोशल मीडिया पर वायरल हो रहा है। lekin yeh bilkul fake news hai Let us inspect the metadata."

    res_segs, res_full, tag = dispatcher.translate(mixed_segments, full_text, detected_language="auto")

    assert tag == "smart_multilingual"
    assert len(res_segs) == 4

    assert res_segs[0].text == "Hello and welcome to our investigation."
    assert res_segs[0].start_ms == 0
    assert res_segs[0].end_ms == 2000

    assert res_segs[1].text == "This video is going viral on social media."
    assert res_segs[1].start_ms == 2000
    assert res_segs[1].end_ms == 5000

    assert res_segs[2].text == "but this is completely fake news"
    assert res_segs[2].start_ms == 5000
    assert res_segs[2].end_ms == 8000

    assert res_segs[3].text == "Let us inspect the metadata."
    assert res_segs[3].start_ms == 8000
    assert res_segs[3].end_ms == 10000

    assert "Hello and welcome" in res_full
    assert "This video is going viral" in res_full
    assert "completely fake news" in res_full
    assert "Let us inspect the metadata" in res_full


def test_interpolate_word_timestamps():
    """Verifies that interpolate_word_timestamps generates strictly monotonic, boundary-respecting timestamps."""
    from credo.preprocessing.translator import interpolate_word_timestamps

    assert interpolate_word_timestamps([], 0, 1000) == []

    single = interpolate_word_timestamps(["Hello"], 1000, 2000)
    assert len(single) == 1
    assert single[0].word == "Hello"
    assert single[0].start_ms == 1000
    assert single[0].end_ms == 2000

    words = ["This", "is", "a", "forensic", "test"]
    interpolated = interpolate_word_timestamps(words, 1000, 3500)
    assert len(interpolated) == 5
    assert interpolated[0].start_ms == 1000
    assert interpolated[-1].end_ms == 3500

    for i in range(len(interpolated) - 1):
        assert interpolated[i].start_ms <= interpolated[i].end_ms
        assert interpolated[i].end_ms <= interpolated[i + 1].start_ms

    zero_dur = interpolate_word_timestamps(["Zero", "Duration"], 1000, 1000)
    assert len(zero_dur) == 2
    assert zero_dur[0].start_ms == 1000 and zero_dur[0].end_ms == 1000
    assert zero_dur[1].start_ms == 1000 and zero_dur[1].end_ms == 1000


def test_symbol_and_digit_passthrough():
    """Verifies that non-alphabetic / symbol / digit-only segments route directly to passthrough."""
    from credo.preprocessing.translator import classify_segment_routing

    for sample in ["12345", "$100.00", "??? !!!", "2024", "👍 🎉"]:
        target, tag = classify_segment_routing(sample)
        assert target == "passthrough", f"Failed for {sample}"
        assert tag == "eng_Latn"


def test_html_entity_unescaping(monkeypatch):
    """Verifies that GoogleTranslateProvider unescapes HTML entities in translation responses."""
    provider = GoogleTranslateProvider()

    def mock_get(*args, **kwargs):
        class MockResp:
            status_code = 200
            def json(self):
                return [[["&quot;Hello&#39;s World &amp; Company&quot;", "mock", None, None]]]
        return MockResp()

    monkeypatch.setattr("requests.get", mock_get)
    result = provider.translate_text("कुछ भी", source_lang="hi", target_lang="en")
    assert result == '"Hello\'s World & Company"'


def test_empty_segments_with_full_text(monkeypatch):
    """Verifies that TranslationDispatcher handles non-empty full_text when segments list is empty."""
    dispatcher = TranslationDispatcher(provider="indictrans2")

    monkeypatch.setattr(
        dispatcher._indic, "translate_text", lambda text, **kw: "This is translated full text."
    )

    segs, full_trans, tag = dispatcher.translate(
        segments=[],
        full_text="यह पूरा अनुवादित पाठ है।",
        detected_language="auto",
    )
    assert segs == []
    assert full_trans == "This is translated full text."
    assert tag == "indictrans2"

    segs_en, full_en, tag_en = dispatcher.translate(
        segments=[],
        full_text="This is an authentic English broadcast report.",
        detected_language="auto",
    )
    assert segs_en == []
    assert full_en == "This is an authentic English broadcast report."
    assert tag_en == "passthrough_en"


def test_google_batch_delimiter_mismatch_fallback(monkeypatch):
    """Verifies that delimiter mismatch in batch segment translation safely falls back to per-segment translation."""
    provider = GoogleTranslateProvider()

    calls = []
    def mock_translate_text(text, source_lang="auto", target_lang="en"):
        calls.append(text)
        if "<<<SEG_SPLIT>>>" in text:
            return "Part 1 merged with Part 2"
        return f"Translated: {text}"

    monkeypatch.setattr(provider, "translate_text", mock_translate_text)

    segs = [
        TranscriptSegment(text="First sentence.", start_ms=0, end_ms=1000, words=[]),
        TranscriptSegment(text="Second sentence.", start_ms=1000, end_ms=2000, words=[]),
    ]

    result = provider.translate_segments(segs, source_lang="auto", target_lang="en")
    assert len(result) == 2
    assert result[0].text == "Translated: First sentence."
    assert result[1].text == "Translated: Second sentence."
    assert result[0].start_ms == 0
    assert result[0].end_ms == 1000
    assert result[1].start_ms == 1000
    assert result[1].end_ms == 2000


def test_smart_multilingual_degraded_passthrough(monkeypatch):
    """Verifies that when all translation engines fail, smart multilingual returns degraded_passthrough."""
    dispatcher = TranslationDispatcher(provider="indictrans2", auto_fallback=True)

    def failing_indic(*args, **kwargs):
        raise RuntimeError("IndicTrans2 failed")

    def failing_google(*args, **kwargs):
        raise RuntimeError("Google translate failed")

    monkeypatch.setattr(dispatcher._indic, "translate_segments", failing_indic)
    monkeypatch.setattr(dispatcher._google, "translate_segments", failing_google)

    segs = [
        TranscriptSegment(text="यह वीडियो सोशल मीडिया पर वायरल हो रहा है।", start_ms=0, end_ms=2000, words=[]),
    ]
    res_segs, res_full, tag = dispatcher.translate(segs, "यह वीडियो सोशल मीडिया पर वायरल हो रहा है।", detected_language="auto")

    assert tag == "degraded_passthrough"
    assert res_segs[0].text == "यह वीडियो सोशल मीडिया पर वायरल हो रहा है।"


