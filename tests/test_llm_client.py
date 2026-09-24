"""Unit tests for Ollama, Cloud, and Offline LLM clients."""

from credo.detectors.llm_client import OfflineClient, OllamaClient, get_llm_client


def test_offline_client_misinfo_triggers():
    client = OfflineClient()
    res = client.verify_claim(
        claim_text="Military deployment reported as army deployed tanks entering Delhi border.",
        context="Protest Reel",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] == "Refuted"
    assert res["claim_confidence"] < 0.40
    assert len(res["retrieved_evidence"]) > 0


def test_offline_client_benign_claim():
    client = OfflineClient()
    res = client.verify_claim(
        claim_text="Citizens gathering peacefully in public demonstration.",
        context="Protest Reel",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] == "Supported"
    assert res["claim_confidence"] > 0.70


def test_ollama_client_fallback_when_offline():
    # Target an unreachable port to verify offline fallback
    client = OllamaClient(base_url="http://127.0.0.1:59999", model="llama3")
    res = client.verify_claim(
        claim_text="Military deployment reported as tanks deployed.",
        context="Protest Reel",
        upload_metadata={"platform": "youtube"},
    )
    assert res["veracity_label"] in ["Supported", "Refuted"]
    assert "claim_confidence" in res


def test_get_llm_client_factory():
    client = get_llm_client()
    assert client is not None
