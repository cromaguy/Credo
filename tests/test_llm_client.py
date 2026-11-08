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
    sanitize_matched_events,
    sanitize_retrieved_evidence,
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


def test_sanitize_retrieved_evidence_filters_placeholders():
    raw = ["<evidence snippet 1>", "<evidence snippet 2>", "Real factual evidence note"]
    cleaned = sanitize_retrieved_evidence(raw)
    assert cleaned == ["Real factual evidence note"]

    # All placeholders replaced with synthesized context
    all_placeholders = ["<evidence snippet 1>", "<evidence snippet 2>"]
    synthesized = sanitize_retrieved_evidence(all_placeholders, veracity_label="Refuted")
    assert len(synthesized) >= 1
    assert not any("<" in s for s in synthesized)
    assert not any("evidence snippet" in s.lower() for s in synthesized)

    # Matched events placeholder filtering
    events = ["<event name if recycled, or empty>", "Historical Protest 2024"]
    cleaned_events = sanitize_matched_events(events)
    assert cleaned_events == ["Historical Protest 2024"]


def test_ollama_escalates_to_larger_model_on_repeat_guard():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="qwen2.5:1.5b")
    repeat = MagicMock(
        status_code=500,
        text='{"error":"prediction aborted, token repeat limit reached"}',
    )
    ok = MagicMock(status_code=200)
    ok.json.return_value = {
        "response": (
            '{"veracity_label": "Supported", "claim_confidence": 0.9, '
            '"reasoning_trace": "Larger model recovered the verdict.", '
            '"retrieved_evidence": ["Real factual evidence note"], '
            '"matched_historical_events": []}'
        )
    }
    tags = MagicMock(status_code=200)
    tags.json.return_value = {
        "models": [
            {"name": "qwen2.5:1.5b", "details": {"parameter_size": "1.5B"}},
            {"name": "qwen2.5:7b", "details": {"parameter_size": "7.6B"}},
            {"name": "nomic-embed-text:latest", "details": {"parameter_size": "137M"}},
        ]
    }
    models_called = []

    def fake_post(url, json=None, timeout=None):
        models_called.append(json["model"])
        return ok if json["model"] == "qwen2.5:7b" else repeat

    with patch("requests.post", side_effect=fake_post), patch("requests.get", return_value=tags):
        res = client.verify_claim("Contradicted claim", "Context", {})

    assert res["veracity_label"] == "Supported"
    assert models_called == ["qwen2.5:1.5b", "qwen2.5:1.5b", "qwen2.5:7b"]


def test_ollama_uses_installed_model_when_configured_one_is_missing():
    """A stale saved tag must resolve up front instead of costing a 404 round trip."""
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="llama3:latest")
    ok = MagicMock(status_code=200)
    ok.json.return_value = {
        "response": (
            '{"veracity_label": "Supported", "claim_confidence": 0.9, '
            '"reasoning_trace": "Installed model produced the verdict.", '
            '"retrieved_evidence": ["Real factual evidence note"], '
            '"matched_historical_events": []}'
        )
    }
    tags = MagicMock(status_code=200)
    tags.json.return_value = {
        "models": [{"name": "qwen2.5:1.5b", "details": {"parameter_size": "1.5B"}}]
    }
    models_called = []

    def fake_post(url, json=None, timeout=None):
        models_called.append(json["model"])
        return ok

    with patch("requests.post", side_effect=fake_post), patch("requests.get", return_value=tags):
        res = client.verify_claim("Verified claim", "Context", {})

    assert res["veracity_label"] == "Supported"
    assert models_called == ["qwen2.5:1.5b"]


def test_ollama_auto_selects_largest_installed_model():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="auto")
    ok = MagicMock(status_code=200)
    ok.json.return_value = {
        "response": (
            '{"veracity_label": "Supported", "claim_confidence": 0.9, '
            '"reasoning_trace": "Auto picked the largest installed model.", '
            '"retrieved_evidence": ["Real factual evidence note"], '
            '"matched_historical_events": []}'
        )
    }
    tags = MagicMock(status_code=200)
    tags.json.return_value = {
        "models": [
            {"name": "qwen2.5:1.5b", "details": {"parameter_size": "1.5B"}},
            {"name": "llama3.1:8b", "details": {"parameter_size": "8.0B"}},
        ]
    }
    models_called = []

    def fake_post(url, json=None, timeout=None):
        models_called.append(json["model"])
        return ok

    with patch("requests.post", side_effect=fake_post), patch("requests.get", return_value=tags):
        res = client.verify_claim("Verified claim", "Context", {})

    assert res["veracity_label"] == "Supported"
    assert models_called == ["llama3.1:8b"]


def test_ollama_auto_prefers_cpu_sweet_spot_on_cpu():
    """On CPU, auto avoids 27B+ models that time out and picks the best model <= 14B."""
    installed = {"qwen3.8:27b": 27.3, "qwen2.5:3b": 3.0, "llama3.2:1b": 1.0}
    with patch.object(OllamaClient, "_is_gpu_available", return_value=False):
        picked = OllamaClient._pick_auto_model(installed)
    assert picked == "qwen2.5:3b"


def test_ollama_auto_picks_largest_model_when_gpu_available():
    """When a CUDA GPU is present, auto picks the largest installed model."""
    installed = {"qwen3.8:27b": 27.3, "qwen2.5:3b": 3.0}
    with patch.object(OllamaClient, "_is_gpu_available", return_value=True):
        picked = OllamaClient._pick_auto_model(installed)
    assert picked == "qwen3.8:27b"


def test_ollama_cpu_generation_bounds_context_and_predict():
    """On CPU, context is bounded to 2048 and predict is capped to save RAM/latency."""
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="qwen2.5:3b")
    recorded_json = {}

    def fake_post(url, json=None, timeout=None):
        nonlocal recorded_json
        recorded_json = json
        mock = MagicMock(status_code=200)
        mock.json.return_value = {"response": "{}"}
        return mock

    with (
        patch.object(OllamaClient, "_is_gpu_available", return_value=False),
        patch("requests.post", side_effect=fake_post),
    ):
        client._generate("Test prompt", repeat_penalty=1.1, num_predict=700)

    assert recorded_json["options"]["num_ctx"] == 2048
    assert recorded_json["options"]["num_predict"] == 400


def test_ollama_recovers_from_404_when_initial_model_listing_fails():
    """If the first tag listing fails, the 404 handler still resolves installed models."""
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="llama3:latest")
    missing = MagicMock(status_code=404, text='{"error":"model \'llama3\' not found"}')
    ok = MagicMock(status_code=200)
    ok.json.return_value = {
        "response": (
            '{"veracity_label": "Supported", "claim_confidence": 0.9, '
            '"reasoning_trace": "Installed model produced the verdict.", '
            '"retrieved_evidence": ["Real factual evidence note"], '
            '"matched_historical_events": []}'
        )
    }
    models_called = []

    def fake_post(url, json=None, timeout=None):
        models_called.append(json["model"])
        return missing if json["model"] == "llama3:latest" else ok

    with (
        patch("requests.post", side_effect=fake_post),
        patch.object(OllamaClient, "_installed_models", side_effect=[{}, {"qwen2.5:1.5b": 1.5}]),
    ):
        res = client.verify_claim("Verified claim", "Context", {})

    assert res["veracity_label"] == "Supported"
    assert models_called == ["llama3:latest", "qwen2.5:1.5b"]


def test_ollama_repeat_guard_without_larger_model_raises():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="qwen2.5:1.5b")
    repeat = MagicMock(
        status_code=500,
        text='{"error":"prediction aborted, token repeat limit reached"}',
    )
    tags = MagicMock(status_code=200)
    tags.json.return_value = {
        "models": [{"name": "qwen2.5:1.5b", "details": {"parameter_size": "1.5B"}}]
    }

    with patch("requests.post", return_value=repeat), patch("requests.get", return_value=tags):
        with pytest.raises(PipelineToolError) as excinfo:
            client.verify_claim("Contradicted claim", "Context", {})

    assert "repeat guard" in str(excinfo.value)


def test_ollama_client_filters_placeholder_evidence():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="llama3")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": (
            '{"veracity_label": "Refuted", "claim_confidence": 0.1, '
            '"reasoning_trace": "Claim contradicts visual evidence.", '
            '"retrieved_evidence": ["<evidence snippet 1>", "<evidence snippet 2>"], '
            '"matched_historical_events": ["<event name if recycled, or empty>"]}'
        )
    }

    with (
        patch("requests.post", return_value=mock_resp),
        patch("requests.get", side_effect=Exception("offline")),
    ):
        res = client.verify_claim("Contradicted claim", "Context", {})
        assert res["veracity_label"] == "Refuted"
        assert not any("<" in s for s in res["retrieved_evidence"])
        assert not any("evidence snippet" in s.lower() for s in res["retrieved_evidence"])
        assert res["matched_historical_events"] == []
