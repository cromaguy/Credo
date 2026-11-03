"""Unit tests for Ollama, Cloud, and Rule-Based LLM claim verification clients."""

from unittest.mock import MagicMock, patch

import pytest

from credo.detectors.llm_client import (
    AnthropicClient,
    OfflineClient,
    OllamaClient,
    OpenAIClient,
    RuleBasedClaimVerifier,
    get_llm_client,
)
from credo.errors import PipelineToolError


def test_rule_based_client_misinfo_triggers():
    client = RuleBasedClaimVerifier()
    res = client.verify_claim(
        claim_text="Military deployment reported as army deployed tanks entering Delhi border.",
        context="Protest Reel",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] == "Refuted"
    assert res["claim_confidence"] < 0.40
    assert len(res["retrieved_evidence"]) > 0


def test_rule_based_client_benign_claim():
    client = RuleBasedClaimVerifier()
    res = client.verify_claim(
        claim_text="Citizens gathering peacefully in public demonstration.",
        context="Protest Reel",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] == "Supported"
    assert res["claim_confidence"] > 0.70


def test_backward_compatibility_offline_alias():
    assert OfflineClient is RuleBasedClaimVerifier
    client = OfflineClient()
    res = client.verify_claim(
        claim_text="Latest smartphone camera unboxing and specifications overview.",
        context="Tech Review",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] == "Supported"
    assert res["claim_confidence"] > 0.85


def test_ollama_client_raises_when_unreachable():
    """A configured engine that dies must fail the scan, not swap in other heuristics."""
    client = OllamaClient(base_url="http://127.0.0.1:59999", model="llama3")

    with pytest.raises(PipelineToolError) as excinfo:
        client.verify_claim(
            claim_text="Military deployment reported as tanks deployed.",
            context="Protest Reel",
            upload_metadata={"platform": "youtube"},
        )

    assert excinfo.value.tool == "LLM provider"


def test_openai_client_live_or_mocked():
    client = OpenAIClient(api_key="sk-testkey123")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        '{"veracity_label": "Supported", "claim_confidence": 0.95, '
                        '"reasoning_trace": "Verified source.", "retrieved_evidence": ["Wire story"], '
                        '"matched_historical_events": []}'
                    )
                }
            }
        ]
    }

    with patch("requests.post", return_value=mock_resp):
        res = client.verify_claim("Genuine tech review", "Consumer tech", {})
        assert res["veracity_label"] == "Supported"
        assert res["claim_confidence"] == 0.95


def test_anthropic_client_live_or_mocked():
    client = AnthropicClient(api_key="ant-testkey123")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "content": [
            {
                "type": "text",
                "text": (
                    '{"veracity_label": "Supported", "claim_confidence": 0.91, '
                    '"reasoning_trace": "Verified factual news footage.", "retrieved_evidence": ["Archive"], '
                    '"matched_historical_events": []}'
                ),
            }
        ]
    }

    with patch("requests.post", return_value=mock_resp):
        res = client.verify_claim("Verified news report", "Broadcasting", {})
        assert res["veracity_label"] == "Supported"
        assert res["claim_confidence"] == 0.91


def test_get_llm_client_factory():
    client = get_llm_client()
    assert client is not None
