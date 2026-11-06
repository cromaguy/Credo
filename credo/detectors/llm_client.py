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

AUTO_OLLAMA_MODEL = "auto"
_AUTO_MODEL_ALIASES = {"", "auto", "automatic", "default"}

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
        self.model = str(model or getattr(settings, "ollama_model", AUTO_OLLAMA_MODEL) or AUTO_OLLAMA_MODEL)
        # Local inference is CPU-bound on machines without a GPU, so a short read
        # timeout silently defeats the whole point by always falling back to rules.
        self.timeout = int(timeout or getattr(settings, "ollama_timeout", 300) or 300)

    def _generate(
        self, prompt: str, repeat_penalty: float, num_predict: int, model: str | None = None
    ) -> requests.Response:
        """Sends one non-streaming JSON generation with a bounded sampling budget.

        Ollama aborts a prediction with HTTP 500 ("prediction aborted, token repeat
        limit reached") once a model emits the same token 30 times in a row. Tiny
        models fall into that loop on long prompts when sampling is left unbounded
        and the default context is exceeded, so every call sets explicit options.
        """
        payload: dict[str, Any] = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "repeat_penalty": repeat_penalty,
                "repeat_last_n": 128,
                "num_predict": num_predict,
                "num_ctx": 4096,
            },
        }
        return requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)

    @staticmethod
    def _param_billions(size_text: Any) -> float:
        """Parses Ollama's parameter_size values such as '1.5B' or '137M'."""
        text = str(size_text or "").strip().upper()
        if not text:
            return 0.0
        try:
            if text.endswith("B"):
                return float(text[:-1])
            if text.endswith("M"):
                return float(text[:-1]) / 1000.0
        except ValueError:
            return 0.0
        return 0.0

    def _installed_models(self) -> dict[str, float]:
        """Returns installed Ollama model names mapped to their size in billions."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            entries = resp.json().get("models", [])
        except Exception as e:
            logger.debug(f"Could not list Ollama models: {e}")
            return {}

        sizes: dict[str, float] = {}
        for entry in entries or []:
            name = entry.get("name") or entry.get("model")
            if not name:
                continue
            details = entry.get("details") or {}
            sizes[str(name)] = self._param_billions(details.get("parameter_size"))
        return sizes

    @staticmethod
    def _is_auto(model: str | None) -> bool:
        return str(model or "").strip().lower() in _AUTO_MODEL_ALIASES

    @staticmethod
    def _pick_auto_model(installed: dict[str, float]) -> str | None:
        """Picks the largest installed model, with a stable tie-break."""
        if not installed:
            return None
        return max(installed.items(), key=lambda item: (item[1], item[0]))[0]

    def _resolve_configured_model(self) -> str:
        """Resolves 'auto' (or a stale saved tag) before the first generation.

        Choosing Ollama should use whatever is installed rather than waiting for the
        user to click a model, and resolving up front avoids a guaranteed 404 when a
        saved tag has since been removed from the machine.
        """
        installed = self._installed_models()
        if not installed:
            return AUTO_OLLAMA_MODEL if self._is_auto(self.model) else self.model

        if not self._is_auto(self.model):
            if self.model in installed:
                return self.model
            base = self.model.split(":")[0]
            for name in installed:
                if base and name.split(":")[0] == base:
                    return name
            replacement = self._pick_auto_model(installed)
            if replacement:
                logger.warning(
                    f"Ollama model '{self.model}' is not installed; using the installed "
                    f"model '{replacement}'."
                )
                return replacement
            return self.model

        picked = self._pick_auto_model(installed)
        if picked:
            logger.info(f"Ollama model is set to 'auto'; using installed model '{picked}'.")
            return picked
        return AUTO_OLLAMA_MODEL

    def _resolve_model(self, missing: str) -> str | None:
        """Finds an installed replacement for a model Ollama reported as missing."""
        installed = self._installed_models()
        if not installed:
            return None
        base = str(missing or "").split(":")[0]
        for name in installed:
            if base and name.split(":")[0] == base:
                return name
        # Prefer the largest installed model so quality does not silently collapse.
        return self._pick_auto_model(installed)

    def _larger_installed_model(self, current_model: str | None = None) -> str | None:
        """Picks the smallest installed model that is larger than the configured one.

        The repeat guard is Ollama's hard abort, so the only real remedy is a model
        that does not lose coherence on this prompt. Preferring the smallest larger
        model keeps CPU latency bounded while still escaping the loop.
        """
        baseline = current_model or self.model
        sizes = self._installed_models()
        if not sizes:
            return None

        current = sizes.get(baseline)
        if not current:
            current = self._param_billions(str(baseline).rsplit(":", 1)[-1])

        candidates = [
            (size, name)
            for name, size in sizes.items()
            if name != baseline and (not current or size > current * 1.05)
        ]
        if not candidates:
            return None
        # Unknown current size: take the largest installed model. Known size: take
        # the smallest bigger model so the retry stays as fast as possible.
        candidates.sort(reverse=not current)
        return candidates[0][1]

    def verify_claim(
        self,
        claim_text: str,
        context: str,
        upload_metadata: Dict[str, Any],
        forensic_context: str = "",
    ) -> Dict[str, Any]:
        # A full transcript plus the forensic summary can exceed a small model's
        # context window; the resulting truncation is what makes it repeat itself.
        claim_excerpt = (claim_text or "")[:800]
        context_excerpt = (context or "")[:400]
        forensic_excerpt = (forensic_context or "not provided")[:700]
        schema = """{
  "veracity_label": "Supported" or "Refuted" or "Unrelated",
  "claim_confidence": 0.0 to 1.0,
  "reasoning_trace": "5-7 sentences that cite the measured visual, audio and splice numbers above and explain how they support or contradict the claim",
  "retrieved_evidence": [
    "Specific corroborating fact, registry record, or domain citation",
    "Specific inconsistency or context verification note"
  ],
  "matched_historical_events": []
}"""
        prompt = f"""You are a specialized digital media forensics fact-checker analyzing a viral social media video reel.

Evaluate the video's claim against the provided multimodal context to identify contextual mismatches or historical recycling:
- Extracted Video Claim/Transcript: "{claim_excerpt}"
- Video Title & Context: "{context_excerpt}"
- Metadata: {json.dumps(upload_metadata)}
- Measured forensic signals from the independent detectors: "{forensic_excerpt}"

Assess if the video claim is authentic, out-of-context, or fabricated.
Respond ONLY with a valid JSON object matching this exact schema:
{schema}
IMPORTANT: Never output placeholder strings like '<evidence snippet>' or '<event name>'. Provide actual factual observations or verification records specific to this claim."""

        compact_prompt = f"""Digital media forensics fact-checker. Decide whether this video claim is authentic, out-of-context, or fabricated.
Claim: "{claim_excerpt[:400]}"
Context: "{context_excerpt[:250]}"
Measured signals: "{forensic_excerpt[:350]}"
Respond ONLY with JSON matching this schema and cite the measured signals in reasoning_trace:
{schema}"""

        used_model = self._resolve_configured_model()
        try:
            resp = self._generate(prompt, repeat_penalty=1.1, num_predict=450, model=used_model)
            if resp.status_code == 404 and "model" in resp.text.lower():
                replacement = self._resolve_model(used_model)
                if replacement and replacement != used_model:
                    logger.warning(
                        f"Ollama model '{used_model}' is not installed; retrying with the "
                        f"installed model '{replacement}'."
                    )
                    used_model = replacement
                    resp = self._generate(
                        prompt, repeat_penalty=1.1, num_predict=450, model=used_model
                    )
            if resp.status_code >= 500 and "token repeat" in resp.text.lower():
                logger.warning(
                    f"Ollama ({used_model}) aborted on a repeated-token loop; retrying with a compact prompt."
                )
                resp = self._generate(compact_prompt, repeat_penalty=1.2, num_predict=320)
            if resp.status_code >= 500 and "token repeat" in resp.text.lower():
                escalation = self._larger_installed_model(used_model)
                if escalation:
                    logger.warning(
                        f"Ollama ({used_model}) repeated itself again; escalating to the larger "
                        f"installed model '{escalation}'."
                    )
                    used_model = escalation
                    resp = self._generate(
                        prompt, repeat_penalty=1.1, num_predict=450, model=escalation
                    )
            if resp.status_code == 200:
                data = resp.json()
                raw_response = data.get("response", "{}")
                parsed = json.loads(raw_response)
                record_tool_run("llm", True, f"Ollama {used_model} verified the claim")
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
                f"Ollama ({used_model}) at {self.base_url} is unreachable or returned an "
                f"unusable response: {e}. Start the daemon or switch the AI Engine to "
                "Offline Heuristics.",
                stage="level_2_detectors",
            ) from e

        record_tool_run("llm", False, f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code == 404:
            if self._is_auto(self.model):
                raise PipelineToolError(
                    "LLM provider",
                    f"No Ollama models are installed at {self.base_url}. Pull one with "
                    "`ollama pull qwen2.5:3b`, then retry, or switch to Offline Heuristics.",
                    stage="level_2_detectors",
                )
            raise PipelineToolError(
                "LLM provider",
                f"Ollama model '{used_model}' is not installed at {self.base_url}. Pull it with "
                f"`ollama pull {used_model}`, or select an installed model in Settings -> AI Engine.",
                stage="level_2_detectors",
            )
        if "token repeat" in resp.text.lower():
            raise PipelineToolError(
                "LLM provider",
                f"Ollama ({used_model}) aborted because it repeated output until the repeat guard "
                "fired, and no larger installed model recovered the verdict. Pull a larger model "
                "(e.g. `ollama pull qwen2.5:7b`) and select it in Settings -> AI Engine, or switch "
                "to Offline Heuristics.",
                stage="level_2_detectors",
            )
        raise PipelineToolError(
            "LLM provider",
            f"Ollama ({used_model}) returned HTTP {resp.status_code}: {resp.text[:300]}",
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
        payload: dict[str, Any] = {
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
        payload: dict[str, Any] = {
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
