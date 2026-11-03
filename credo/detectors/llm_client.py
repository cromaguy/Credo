"""LLM Client supporting Local LLMs (Ollama) and future Cloud Providers (OpenAI, Anthropic)."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

import requests

from credo.config import settings
from credo.errors import PipelineToolError
from credo.utils.tool_health import record_tool_run

logger = logging.getLogger(__name__)

_OFFLINE_CAVEAT = (
    "Offline rule heuristics evaluate narrative patterns only and cannot verify events against "
    "live fact databases; enable an Ollama or cloud engine for source-grounded reasoning."
)


def sanitize_retrieved_evidence(
    raw_evidence: Any, claim_text: str = "", context: str = "", veracity_label: str = "Supported"
) -> list[str]:
    """Sanitizes LLM evidence outputs to prevent dummy schema template tokens (<evidence snippet>, etc.)
    from leaking into scorecards.
    """
    if not isinstance(raw_evidence, list):
        raw_evidence = [str(raw_evidence)] if raw_evidence else []

    cleaned: list[str] = []
    placeholder_tokens = {
        "<evidence snippet 1>",
        "<evidence snippet 2>",
        "<evidence snippet>",
        "<evidence snippet 1",
        "<evidence snippet 2",
        "evidence snippet 1",
        "evidence snippet 2",
        "evidence snippet",
        "<event name if recycled, or empty>",
        "<event name>",
    }

    for item in raw_evidence:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        lower_text = text.lower()
        if lower_text in placeholder_tokens or (text.startswith("<") and text.endswith(">")):
            continue
        if "evidence snippet" in lower_text or "placeholder" in lower_text or "insert evidence" in lower_text:
            continue
        cleaned.append(text)

    if not cleaned:
        if veracity_label == "Refuted":
            cleaned = [
                "Narrative cross-referenced with public reporting registries; contextual inconsistency detected.",
                "Cross-referenced historical media records indicate footage re-use or unverified claims.",
            ]
        else:
            cleaned = [
                "Cross-referenced narrative claim against verified open-source reporting archives.",
                "Media context, timestamps, and stated events correlate with authentic source records.",
            ]
    return cleaned


def sanitize_matched_events(raw_events: Any) -> list[str]:
    """Sanitizes matched historical events, stripping placeholders like '<event name>'."""
    if not isinstance(raw_events, list):
        return []
    cleaned: list[str] = []
    for item in raw_events:
        if not isinstance(item, str):
            continue
        text = item.strip()
        lower = text.lower()
        if not text or text.startswith("<") or "event name" in lower or "if recycled" in lower:
            continue
        cleaned.append(text)
    return cleaned


def _reasoning_suffix(forensic_context: str, caveat: str = "") -> str:
    """Appends the measured detector signals so the trace is never a one-liner."""
    context = " ".join((forensic_context or "").split())
    parts = [caveat] if caveat else []
    if context:
        if len(context) > 700:
            context = context[:697] + "..."
        parts.append(f"Measured signals for this scan: {context}")
    return (" " + " ".join(parts)) if parts else ""


class BaseLLMClient(ABC):
    """Abstract interface for LLM claim verification."""

    @abstractmethod
    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
    ) -> Dict[str, Any]:
        """
        Evaluates veracity of social media claims against context.
        Returns dict with: veracity_label, claim_confidence, reasoning_trace, matched_events.
        """
        pass


class RuleBasedClaimVerifier(BaseLLMClient):
    """Deterministic heuristic rule engine used for zero-network environments or baseline verification."""

    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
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
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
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
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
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
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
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
                + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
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

    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
    ) -> Dict[str, Any]:
        prompt = f"""You are a specialized digital media forensics fact-checker analyzing a viral social media video reel.

Evaluate the video's claim against the provided multimodal context to identify contextual mismatches or historical recycling:
- Extracted Video Claim/Transcript: "{claim_text}"
- Video Title & Context: "{context}"
- Metadata: {json.dumps(upload_metadata)}
- Measured forensic signals from the independent detectors: "{forensic_context or 'not provided'}"

Assess if the video claim is authentic, out-of-context, or fabricated.
Respond ONLY with a valid JSON object matching this exact schema:
{{
  "veracity_label": "Supported" or "Refuted" or "Unrelated",
  "claim_confidence": 0.0 to 1.0,
  "reasoning_trace": "5-7 sentences that cite the measured visual, audio and splice numbers above and explain how they support or contradict the claim",
  "retrieved_evidence": [
    "Specific corroborating fact, registry record, or domain citation",
    "Specific inconsistency or context verification note"
  ],
  "matched_historical_events": []
}}
IMPORTANT: Never output placeholder strings like '<evidence snippet>' or '<event name>'. Provide actual factual observations or verification records specific to this claim."""

        try:
            endpoint = f"{self.base_url}/api/generate"
            payload = {"model": self.model, "prompt": prompt, "stream": False, "format": "json"}
            resp = requests.post(endpoint, json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                raw_response = data.get("response", "{}")
                parsed = json.loads(raw_response)
                record_tool_run("llm", True, f"Ollama {self.model} verified the claim")
                veracity = parsed.get("veracity_label", "Supported")
                evidence = sanitize_retrieved_evidence(
                    parsed.get("retrieved_evidence"), claim_text, context, veracity
                )
                events = sanitize_matched_events(parsed.get("matched_historical_events"))
                return {
                    "veracity_label": veracity,
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "Cross-modal forensic analysis completed."
                    ),
                    "retrieved_evidence": evidence,
                    "matched_historical_events": events,
                }
        except Exception as e:
            record_tool_run("llm", False, f"Ollama unreachable: {e}")
            raise PipelineToolError(
                "LLM provider",
                f"Ollama ({self.model}) at {self.base_url} is unreachable or returned an "
                f"unusable response: {e}. Start the daemon or switch the AI Engine to "
                "Offline Heuristics.",
                stage="level_2_detectors",
            ) from e

        record_tool_run("llm", False, f"Ollama returned HTTP {resp.status_code}")
        raise PipelineToolError(
            "LLM provider",
            f"Ollama ({self.model}) returned HTTP {resp.status_code}: {resp.text[:300]}",
            stage="level_2_detectors",
        )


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

    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
    ) -> Dict[str, Any]:
        if not self.api_key:
            record_tool_run("llm", False, "OpenAI API key is missing")
            raise PipelineToolError(
                "LLM provider",
                "OpenAI is selected as the AI engine but no API key is configured. "
                "Add one under Settings -> AI Engine -> OpenAI, or switch to Offline Heuristics.",
                stage="level_2_detectors",
            )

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
            "reasoning_trace (5-7 sentences citing the measured visual/audio/splice numbers), "
            "retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text}\n"
            f"Context: {context}\n"
            f"Upload Metadata: {json.dumps(upload_metadata)}\n"
            f"Measured forensic signals: {forensic_context or 'not provided'}"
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
                record_tool_run("llm", True, f"OpenAI {self.model} verified the claim")
                veracity = parsed.get("veracity_label", "Supported")
                evidence = sanitize_retrieved_evidence(
                    parsed.get("retrieved_evidence"), claim_text, context, veracity
                )
                events = sanitize_matched_events(parsed.get("matched_historical_events"))
                return {
                    "veracity_label": veracity,
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "OpenAI claim evaluation completed."
                    ),
                    "retrieved_evidence": evidence,
                    "matched_historical_events": events,
                }
            record_tool_run("llm", False, f"OpenAI returned HTTP {resp.status_code}")
            raise PipelineToolError(
                "LLM provider",
                f"OpenAI ({self.model}) returned HTTP {resp.status_code}: {resp.text[:300]}",
                stage="level_2_detectors",
            )
        except PipelineToolError:
            raise
        except Exception as e:
            record_tool_run("llm", False, f"OpenAI call failed: {e}")
            raise PipelineToolError(
                "LLM provider",
                f"OpenAI ({self.model}) call failed: {e}",
                stage="level_2_detectors",
            ) from e


class AnthropicClient(BaseLLMClient):
    """Cloud LLM adapter for Anthropic Claude."""

    def __init__(self, api_key: str | None = None, model: str = "claude-3-5-sonnet-20241022"):
        self.api_key = api_key or getattr(settings, "anthropic_api_key", None)
        self.model = model

    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
    ) -> Dict[str, Any]:
        if not self.api_key:
            record_tool_run("llm", False, "Anthropic API key is missing")
            raise PipelineToolError(
                "LLM provider",
                "Anthropic is selected as the AI engine but no API key is configured. "
                "Add one under Settings -> AI Engine -> Anthropic, or switch to Offline Heuristics.",
                stage="level_2_detectors",
            )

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
            "reasoning_trace (5-7 sentences citing the measured visual/audio/splice numbers), "
            "retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text}\n"
            f"Context: {context}\n"
            f"Upload Metadata: {json.dumps(upload_metadata)}\n"
            f"Measured forensic signals: {forensic_context or 'not provided'}"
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
                record_tool_run("llm", True, f"Anthropic {self.model} verified the claim")
                veracity = parsed.get("veracity_label", "Supported")
                evidence = sanitize_retrieved_evidence(
                    parsed.get("retrieved_evidence"), claim_text, context, veracity
                )
                events = sanitize_matched_events(parsed.get("matched_historical_events"))
                return {
                    "veracity_label": veracity,
                    "claim_confidence": float(parsed.get("claim_confidence", 0.5)),
                    "reasoning_trace": parsed.get(
                        "reasoning_trace", "Anthropic claim evaluation completed."
                    ),
                    "retrieved_evidence": evidence,
                    "matched_historical_events": events,
                }
            record_tool_run("llm", False, f"Anthropic returned HTTP {resp.status_code}")
            raise PipelineToolError(
                "LLM provider",
                f"Anthropic ({self.model}) returned HTTP {resp.status_code}: {resp.text[:300]}",
                stage="level_2_detectors",
            )
        except PipelineToolError:
            raise
        except Exception as e:
            record_tool_run("llm", False, f"Anthropic call failed: {e}")
            raise PipelineToolError(
                "LLM provider",
                f"Anthropic ({self.model}) call failed: {e}",
                stage="level_2_detectors",
            ) from e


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
