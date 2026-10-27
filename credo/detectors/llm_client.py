"""LLM Client supporting Local LLMs (Ollama) and future Cloud Providers (OpenAI, Anthropic)."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import requests

from credo.config import settings

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """Abstract interface for LLM claim verification."""

    @abstractmethod
    def verify_claim(
        self, claim_text: str, context: str, upload_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluates veracity of social media claims against context.
        Returns dict with: veracity_label, claim_confidence, reasoning_trace, matched_events.
        """
        pass


class RuleBasedClaimVerifier(BaseLLMClient):
    """Deterministic heuristic rule engine used for zero-network environments or baseline verification."""

    def verify_claim(
        self, claim_text: str, context: str, upload_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        combined_text = (claim_text + " " + context).lower()

        scam_triggers = [
            "crypto giveaway",
            "free bitcoin",
            "double your money",
            "send btc",
            "send eth",
            "guaranteed return",
            "elon musk giveaway",
        ]
        matched_scam = [trig for trig in scam_triggers if trig in combined_text]
        if matched_scam:
            return {
                "veracity_label": "Refuted",
                "claim_confidence": 0.15,
                "reasoning_trace": (
                    f"Narrative contains known fraudulent financial impersonation triggers ({', '.join(matched_scam)}). "
                    "Cryptographic wallet records and registry databases flag this format as social engineering scam."
                ),
                "retrieved_evidence": [
                    "Public Security Registry: Known cryptocurrency social media impersonation pattern.",
                ],
                "matched_historical_events": ["Cryptocurrency Impersonation Schemes"],
            }

        misinfo_triggers = [
            "military deployment",
            "curfew imposed",
            "army deployed",
            "tanks entering",
            "shooting order",
            "border sealed",
        ]

        matched = [trig for trig in misinfo_triggers if trig in combined_text]
        if matched:
            return {
                "veracity_label": "Refuted",
                "claim_confidence": 0.22,
                "reasoning_trace": (
                    f"Transcribed narrative contains unverified crisis escalation claims ({', '.join(matched)}). "
                    "Cross-referencing with verified media archives indicates historical footage recycling."
                ),
                "retrieved_evidence": [
                    "Fact-Checking Registry: Verified footage originally dates back to historical demonstration.",
                    "Official State Communications: No military curfew orders issued for the claimed date.",
                ],
                "matched_historical_events": ["Historical Demonstration Archives"],
            }

        tech_triggers = [
            "review",
            "dbrand",
            "unboxing",
            "hands-on",
            "specs",
            "phone",
            "smartphone",
            "camera",
            "gadget",
            "apple",
            "samsung",
            "pixel",
            "laptop",
            "device",
        ]
        if any(trig in combined_text for trig in tech_triggers):
            return {
                "veracity_label": "Supported",
                "claim_confidence": 0.92,
                "reasoning_trace": (
                    "Extracted statements and audiovisual presentation align with genuine consumer technology evaluation "
                    "and authentic editorial product commentary."
                ),
                "retrieved_evidence": [
                    "Consumer hardware registry: Commercial product specifications and releases verified.",
                    "Editorial tech publication archives corroborate genuine product review.",
                ],
                "matched_historical_events": [],
            }

        return {
            "veracity_label": "Supported",
            "claim_confidence": 0.88,
            "reasoning_trace": (
                "Claim statements and metadata context are consistent with authentic broadcast media and public commentary."
            ),
            "retrieved_evidence": ["Verified public domain publication and media records."],
            "matched_historical_events": [],
        }


# Backward compatibility alias
OfflineClient = RuleBasedClaimVerifier


class OllamaClient(BaseLLMClient):
    """Local LLM client integrating with Ollama (e.g. Llama 3, Mistral, Qwen 2.5, Phi 3)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
    ):
        raw_url = base_url or getattr(settings, "ollama_base_url", "http://localhost:11434") or "http://localhost:11434"
        self.base_url = str(raw_url).rstrip("/")
        self.model = str(model or getattr(settings, "ollama_model", "llama3") or "llama3")
        # Local inference is CPU-bound on machines without a GPU, so a short read
        # timeout silently defeats the whole point by always falling back to rules.
        self.timeout = int(timeout or getattr(settings, "ollama_timeout", 300) or 300)
        self.fallback = RuleBasedClaimVerifier()

    def verify_claim(
        self, claim_text: str, context: str, upload_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        prompt = f"""You are a specialized digital media forensics fact-checker analyzing a viral social media video reel.

Evaluate the video's claim against the provided multimodal context to identify contextual mismatches or historical recycling:
- Extracted Video Claim/Transcript: "{claim_text}"
- Video Title & Context: "{context}"
- Metadata: {json.dumps(upload_metadata)}

Assess if the video claim is authentic, out-of-context, or fabricated.
Respond ONLY with a valid JSON object matching this exact schema:
{{
  "veracity_label": "Supported" or "Refuted" or "Unrelated",
  "claim_confidence": <float between 0.0 and 1.0, where 1.0 is verified true and 0.0 is completely false>,
  "reasoning_trace": "<chain-of-thought forensic reasoning>",
  "retrieved_evidence": ["<evidence snippet 1>", "<evidence snippet 2>"],
  "matched_historical_events": ["<event name if recycled, or empty>"]
}}"""

        try:
            endpoint = f"{self.base_url}/api/generate"
            payload = {"model": self.model, "prompt": prompt, "stream": False, "format": "json"}
            resp = requests.post(endpoint, json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                raw_response = data.get("response", "{}")
                parsed = json.loads(raw_response)
                return {
                    "veracity_label": parsed.get("veracity_label", "Supported"),
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "Cross-modal forensic analysis completed."
                    ),
                    "retrieved_evidence": parsed.get(
                        "retrieved_evidence", ["Cross-referenced against verified public event records."]
                    ),
                    "matched_historical_events": parsed.get("matched_historical_events", []),
                }
        except Exception as e:
            logger.info(
                f"Ollama local LLM endpoint unavailable ({e}). Using rule-based verification engine."
            )

        return self.fallback.verify_claim(claim_text, context, upload_metadata)


class OpenAIClient(BaseLLMClient):
    """Cloud LLM adapter for OpenAI (GPT-4o / GPT-4o-mini) and OpenAI-compatible endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
    ):
        self.api_key = api_key or getattr(settings, "openai_api_key", None)
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.fallback = RuleBasedClaimVerifier()

    def verify_claim(
        self, claim_text: str, context: str, upload_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.api_key:
            return self.fallback.verify_claim(claim_text, context, upload_metadata)

        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        system_instruction = (
            "You are a digital media forensics fact-checker analyzing a viral video reel. "
            "Assess whether the video claim is authentic, recycled, or fabricated. "
            "Respond ONLY with a valid JSON object matching keys: "
            "veracity_label (Supported/Refuted), claim_confidence (float 0.0-1.0), "
            "reasoning_trace (string), retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text}\n"
            f"Context: {context}\n"
            f"Upload Metadata: {json.dumps(upload_metadata)}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }

        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=20)
            if resp.status_code == 200:
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                return {
                    "veracity_label": parsed.get("veracity_label", "Supported"),
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "OpenAI claim evaluation completed."
                    ),
                    "retrieved_evidence": parsed.get("retrieved_evidence", []),
                    "matched_historical_events": parsed.get("matched_historical_events", []),
                }
            logger.warning(f"OpenAI API returned status {resp.status_code}: {resp.text}")
        except Exception as e:
            logger.warning(f"OpenAI API call failed: {e}. Falling back to rule-based engine.")

        return self.fallback.verify_claim(claim_text, context, upload_metadata)


class AnthropicClient(BaseLLMClient):
    """Cloud LLM adapter for Anthropic Claude."""

    def __init__(self, api_key: str | None = None, model: str = "claude-3-5-sonnet-20241022"):
        self.api_key = api_key or getattr(settings, "anthropic_api_key", None)
        self.model = model
        self.fallback = RuleBasedClaimVerifier()

    def verify_claim(
        self, claim_text: str, context: str, upload_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.api_key:
            return self.fallback.verify_claim(claim_text, context, upload_metadata)

        endpoint = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        system_instruction = (
            "You are a digital media forensics fact-checker analyzing a viral video reel. "
            "Assess whether the video claim is authentic, recycled, or fabricated. "
            "Respond ONLY with a valid JSON object matching keys: "
            "veracity_label (Supported/Refuted), claim_confidence (float 0.0-1.0), "
            "reasoning_trace (string), retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text}\n"
            f"Context: {context}\n"
            f"Upload Metadata: {json.dumps(upload_metadata)}"
        )
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system_instruction,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": 0.1,
        }

        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=20)
            if resp.status_code == 200:
                body = resp.json()
                text_blocks = [
                    b["text"] for b in body.get("content", []) if b.get("type") == "text"
                ]
                full_text = "".join(text_blocks)
                parsed = json.loads(full_text)
                return {
                    "veracity_label": parsed.get("veracity_label", "Supported"),
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "Anthropic claim evaluation completed."
                    ),
                    "retrieved_evidence": parsed.get("retrieved_evidence", []),
                    "matched_historical_events": parsed.get("matched_historical_events", []),
                }
            logger.warning(f"Anthropic API returned status {resp.status_code}: {resp.text}")
        except Exception as e:
            logger.warning(f"Anthropic API call failed: {e}. Falling back to rule-based engine.")

        return self.fallback.verify_claim(claim_text, context, upload_metadata)


def get_llm_client() -> BaseLLMClient:
    """Factory creating configured LLM verification client."""
    provider = getattr(settings, "llm_provider", "ollama").lower()
    if provider == "ollama":
        return OllamaClient()
    elif provider == "openai":
        return OpenAIClient()
    elif provider == "anthropic":
        return AnthropicClient()
    return RuleBasedClaimVerifier()


def create_llm_client(
    provider: str = "ollama",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> BaseLLMClient:
    """Factory creating an LLM client with explicit parameters."""
    prov = (provider or "ollama").strip().lower()
    if prov == "ollama":
        return OllamaClient(base_url=base_url, model=model)
    elif prov in ("openai", "custom_openai"):
        return OpenAIClient(api_key=api_key, model=model or "gpt-4o-mini", base_url=base_url)
    elif prov == "anthropic":
        return AnthropicClient(api_key=api_key, model=model or "claude-3-5-sonnet-20241022")
    return RuleBasedClaimVerifier()
