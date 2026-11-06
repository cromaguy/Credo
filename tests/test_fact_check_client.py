"""Google Fact Check Tools retrieval and claim-verifier wiring."""

import pytest

import credo.detectors.claim_verifier as claim_verifier_module
from credo.config import settings
from credo.detectors.claim_verifier import ClaimVerifier
from credo.detectors.rag.fact_check_client import (
    FACT_CHECK_URL,
    FactCheckMatch,
    search_fact_checks,
)
from credo.errors import PipelineToolError
from credo.schemas import IngestionResult, PlatformSource, PreprocessedFeatures

SAMPLE_PAYLOAD = {
    "claims": [
        {
            "text": "The bridge collapsed yesterday.",
            "claimant": "viral post",
            "claimReview": [
                {
                    "publisher": {"name": "Example Fact Check", "site": "example.org"},
                    "url": "https://example.org/a",
                    "title": "No, the bridge did not collapse",
                    "reviewDate": "2026-02-03",
                    "textualRating": "False",
                },
                {
                    "publisher": {"name": "Other Checker"},
                    "url": "https://other.example/b",
                    "title": "Bridge claim debunked",
                    "textualRating": "Pants on Fire",
                },
            ],
        }
    ]
}


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _ingestion() -> IngestionResult:
    return IngestionResult(
        video_id="vid_1",
        source_url="https://youtu.be/example",
        platform=PlatformSource.YOUTUBE,
        local_video_path="/tmp/v.mp4",
    )


class _FakeLLM:
    def __init__(self, payload=None, error=None):
        self.payload = payload or {
            "claim_confidence": 0.2,
            "veracity_label": "Refuted",
            "retrieved_evidence": ["LLM-supplied context"],
            "reasoning_trace": "Model reasoning.",
        }
        self.error = error

    def verify_claim(self, **_kwargs):
        if self.error:
            raise self.error
        return dict(self.payload)


def test_search_normalises_claim_reviews(monkeypatch):
    monkeypatch.setattr(
        "credo.detectors.rag.fact_check_client.requests.get",
        lambda *args, **kwargs: _FakeResponse(SAMPLE_PAYLOAD),
    )

    matches = search_fact_checks("bridge collapse", "key")

    assert len(matches) == 2
    first = matches[0]
    assert first.claim_text == "The bridge collapsed yesterday."
    assert first.claimant == "viral post"
    assert first.publisher == "Example Fact Check"
    assert first.rating == "False"
    assert first.review_date == "2026-02-03"
    assert matches[1].review_date == ""


def test_search_sends_query_key_language_and_page_size(monkeypatch):
    captured = {}

    def _fake_get(url, params=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _FakeResponse({"claims": []})

    monkeypatch.setattr("credo.detectors.rag.fact_check_client.requests.get", _fake_get)

    search_fact_checks("  bridge   collapse ", "secret", language="hi", page_size=5)

    assert captured["url"] == FACT_CHECK_URL
    assert captured["params"]["query"] == "bridge collapse"
    assert captured["params"]["key"] == "secret"
    assert captured["params"]["languageCode"] == "hi"
    assert captured["params"]["pageSize"] == 5


def test_search_without_key_is_a_clear_error():
    with pytest.raises(PipelineToolError) as excinfo:
        search_fact_checks("query", "")

    assert "FACT_CHECK_API_KEY" in str(excinfo.value)


def test_http_error_reports_the_api_message(monkeypatch):
    monkeypatch.setattr(
        "credo.detectors.rag.fact_check_client.requests.get",
        lambda *args, **kwargs: _FakeResponse(
            {"error": {"message": "API key not valid"}}, status_code=400
        ),
    )

    with pytest.raises(PipelineToolError) as excinfo:
        search_fact_checks("query", "bad-key")

    assert "400" in str(excinfo.value)
    assert "API key not valid" in str(excinfo.value)


def test_malformed_payload_is_tolerated(monkeypatch):
    monkeypatch.setattr(
        "credo.detectors.rag.fact_check_client.requests.get",
        lambda *args, **kwargs: _FakeResponse(
            {"claims": ["not-a-dict", {"text": "x", "claimReview": [None, {}]}]}
        ),
    )

    matches = search_fact_checks("query", "key")

    assert len(matches) == 1
    assert matches[0].url == ""
    assert matches[0].publisher == ""


def test_describe_includes_rating_publisher_and_url():
    match = FactCheckMatch(
        claim_text="The bridge collapsed yesterday.",
        claimant="viral post",
        publisher="Example Fact Check",
        rating="False",
        url="https://example.org/a",
        title="No, the bridge did not collapse",
        review_date="2026-02-03",
    )

    description = match.describe()

    assert description.startswith('Fact check: "The bridge collapsed yesterday."')
    assert "Example Fact Check" in description
    assert "rated it False" in description
    assert "https://example.org/a" in description


def test_claim_verifier_prepends_fact_check_evidence(monkeypatch):
    monkeypatch.setattr(settings, "fact_check_api_key", "test-key")
    match = FactCheckMatch(
        claim_text="The bridge collapsed yesterday.",
        claimant="viral post",
        publisher="Example Fact Check",
        rating="False",
        url="https://example.org/a",
        title="No, the bridge did not collapse",
        review_date="2026-02-03",
    )
    monkeypatch.setattr(
        claim_verifier_module, "search_fact_checks", lambda query, key: [match]
    )
    features = PreprocessedFeatures(
        video_id="vid_1", full_transcript_text="The bridge collapsed yesterday."
    )

    result = ClaimVerifier().analyze(_ingestion(), features, llm_client=_FakeLLM())

    assert result.retrieved_evidence[0].startswith("Fact check:")
    assert "LLM-supplied context" in result.retrieved_evidence
    assert "Retrieved 1 ClaimReview record(s)." in result.reasoning_trace
    assert result.reasoning_trace.startswith("Model reasoning.")


def test_claim_verifier_survives_a_failed_fact_check(monkeypatch):
    monkeypatch.setattr(settings, "fact_check_api_key", "test-key")

    def _fail(query, key):
        raise PipelineToolError(
            "Fact Check API", "quota exceeded", stage="level_2_detectors"
        )

    monkeypatch.setattr(claim_verifier_module, "search_fact_checks", _fail)
    features = PreprocessedFeatures(video_id="vid_1", full_transcript_text="a claim")

    result = ClaimVerifier().analyze(_ingestion(), features, llm_client=_FakeLLM())

    assert result.veracity_label == "Refuted"
    assert result.retrieved_evidence == ["LLM-supplied context"]
    assert "Fact-check lookup unavailable" in result.reasoning_trace
    assert "quota exceeded" in result.reasoning_trace


def test_claim_verifier_skips_lookup_without_a_key(monkeypatch):
    monkeypatch.setattr(settings, "fact_check_api_key", None)

    def _explode(query, key):
        raise AssertionError("no lookup without FACT_CHECK_API_KEY")

    monkeypatch.setattr(claim_verifier_module, "search_fact_checks", _explode)
    features = PreprocessedFeatures(video_id="vid_1", full_transcript_text="a claim")

    result = ClaimVerifier().analyze(_ingestion(), features, llm_client=_FakeLLM())

    assert result.retrieved_evidence == ["LLM-supplied context"]
    assert "ClaimReview" not in result.reasoning_trace
