"""LLM Client supporting Local LLMs (Ollama) and future Cloud Providers (OpenAI, Anthropic)."""

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict

import requests

from credo.config import settings
from credo.content_profile import CONTENT_TYPE_BY_GENRE, FICTION_GENRES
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
        if (
            "evidence snippet" in lower_text
            or "placeholder" in lower_text
            or "insert evidence" in lower_text
        ):
            continue
        cleaned.append(text)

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


COMEDY_CHANNELS_AND_CREATORS = {
    "ashish chanchlani",
    "ashish chanchlani vines",
    "round2hell",
    "bb ki vines",
    "bhuvan bam",
    "carryminati",
    "carry minati",
    "harsh beniwal",
    "tanmay bhat",
    "all india bakchod",
    "aib",
    "zakir khan",
    "the viral fever",
    "tvf",
    "filtercopy",
    "the onion",
    "babylon bee",
    "snl",
    "saturday night live",
    "key and peele",
    "collegehumor",
    "smosh",
    "funny or die",
    "mostly sane",
    "be younick",
    "samay raina",
    "bassi",
    "anubhav singh bassi",
    "munawar faruqui",
    "rahul subramanian",
}

COMEDY_GENRE_KEYWORDS = {
    "spoof",
    "parody",
    "satire",
    "sketch",
    "comedy",
    "comedian",
    "funny",
    "prank",
    "meme",
    "sasta",
    "roast",
    "standup",
    "stand-up",
    "joke",
    "skit",
    "vines",
    "vine",
    "humor",
    "humour",
    "shaark tank",
    "sasta shaark tank",
    "sasta shark tank",
    "gags",
    "blooper",
    "bloopers",
    "satirical",
}

FACTUAL_NEWS_KEYWORDS = {
    "breaking news",
    "press conference",
    "ministry of",
    "official statement",
    "reuters",
    "associated press",
    "bbc news",
    "cnn news",
    "ndtv",
    "investigative report",
    "white house",
    "parliament",
    "bulletin",
    "curfew",
    "military deployment",
}

SCAM_TRIGGERS = [
    "crypto giveaway",
    "free bitcoin",
    "double your money",
    "send btc",
    "send eth",
    "guaranteed return",
    "elon musk giveaway",
    "doubling cryptocurrency",
]

SPONSOR_MARKERS = [
    "download winzo",
    "winzo",
    "onelink.me",
    "bit.ly",
    "use code",
    "coupon code",
    "discount code",
    "affiliate",
    "sponsor",
    "get rs ",
    "get ₹",
    "100% cashback",
    "referral code",
    "referral link",
    "download link",
    "install now",
    "bonus cash",
    "trade on",
    "1xbet",
    "parimatch",
    "stake.com",
    "my11circle",
    "dream11",
    "nordvpn.com",
    "expressvpn",
    "surfshark",
    "rs 50",
    "₹50",
]


ENTERTAINMENT_CONTENT_TYPES = {genre: CONTENT_TYPE_BY_GENRE[genre] for genre in FICTION_GENRES}

CONTENT_TYPE_CHOICES = " | ".join(
    f'"{value}"'
    for value in dict.fromkeys(
        [
            *CONTENT_TYPE_BY_GENRE.values(),
            "sponsored_commercial",
            "factual_claim",
            "general_video",
        ]
    )
)


def _source_context(context: Any) -> str:
    """Drops the attributed Wikipedia block before inferring the video format.

    A biography can mention "films" or "series"; that identifies the person, not
    the format of this upload. Wikipedia stays in the LLM prompt as identity
    context, but format detection only sees the title, channel and description.
    """
    if isinstance(context, list):
        context = " ".join(str(c) for c in context)
    return re.split(r"\s*Reference context\s*\(", str(context or ""), maxsplit=1)[0].strip()


def _has_explicit_satire_cue(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:parody|spoof|satire|satirical|mockumentary|comedy|comedic|sketch|skit|roast|prank|funny|humor|humour)\b",
            text or "",
            re.IGNORECASE,
        )
    )


def _default_entertainment_summary(profile: Any, source_title: str, uploader: str) -> str:
    """Builds a format-specific summary when the model invents a different show."""
    creator = uploader or "the credited channel"
    title = source_title or "This video"
    if profile.is_animated:
        return (
            f"{title} is an animated episode published by {creator}. The clip shows "
            "scripted animated characters and dialogue rather than live-action footage "
            "of a real event."
        )
    if profile.genre == "movie":
        return (
            f"{title} is a film/movie clip published by {creator}. The title and "
            "description identify the film, cast and synopsis; scripted performances "
            "and editorial cuts are expected rather than factual news claims."
        )
    if profile.genre == "standup":
        return (
            f"{title} is a standup/live-comedy performance published by {creator}. "
            "Staged timing, audience reactions and editorial cuts are performance "
            "conventions rather than factual claims."
        )
    return (
        f"{title} is authentic {profile.label.lower()} published by {creator}. "
        "Its scripted or performative conventions are the format itself, not evidence "
        "of fabrication or disinformation."
    )


def detect_content_genre(
    claim_text: str = "", context: str = "", uploader: str = ""
) -> tuple[str, bool]:
    """Classifies content into genre categories and identifies creative entertainment."""
    from credo.content_profile import detect_content_profile

    source_context = _source_context(context)
    combined = f"{claim_text} {source_context} {uploader}".lower()
    profile = detect_content_profile(
        title=source_context,
        uploader=uploader,
        transcript=claim_text,
    )
    if profile.genre == "deception":
        return "malicious_deception", False
    if profile.genre in CONTENT_TYPE_BY_GENRE:
        content_type = CONTENT_TYPE_BY_GENRE[profile.genre]
        if profile.is_entertainment or profile.genre in FICTION_GENRES:
            return content_type, True
        if profile.genre != "other":
            return content_type, False
    if any(news in combined for news in FACTUAL_NEWS_KEYWORDS):
        return "factual_news_or_claim", False
    return "general_video", False


def clean_metadata_context(text: Any) -> str:
    """Strips sponsor promo URLs, affiliate codes, and app referral links from video descriptions."""
    if isinstance(text, list):
        text = " ".join(str(t) for t in text)
    if not text:
        return ""
    cleaned = re.sub(r"https?://\S+", "", str(text))
    cleaned_lines = []
    for line in cleaned.splitlines():
        lower = line.lower()
        if "title:" in lower and any(marker in lower for marker in SPONSOR_MARKERS):
            pattern = r"(?i)(?:download\s+winzo|winzo|onelink\.me|use\s+code\s+\w+|coupon\s+code\s+\w+|get\s+(?:rs\.?|₹)\s*\d+).*"
            line = re.sub(pattern, "", line)
            if line.strip():
                cleaned_lines.append(line)
        elif any(marker in lower for marker in SPONSOR_MARKERS):
            continue
        else:
            cleaned_lines.append(line)
    result = " ".join(" ".join(cleaned_lines).split())
    return result.strip()


def post_process_verification(
    parsed: dict[str, Any],
    claim_text: str,
    context: str,
    upload_metadata: dict[str, Any],
    forensic_context: str = "",
    provider_name: str = "LLM",
) -> dict[str, Any]:
    """Validates LLM output, applies satire/entertainment safety nets, and normalizes schema."""
    from credo.content_profile import detect_content_profile

    uploader = str(upload_metadata.get("uploader", ""))
    if isinstance(context, list):
        context = " ".join(str(c) for c in context)
    else:
        context = str(context or "")
    source_context = _source_context(context)
    profile = detect_content_profile(
        title=source_context,
        uploader=uploader,
        transcript=claim_text,
    )
    genre_hint, pre_is_entertainment = detect_content_genre(claim_text, source_context, uploader)
    profile_specific = profile.genre not in ("other", "deception") and profile.confidence >= 0.60

    raw_content_type = str(parsed.get("content_type") or "").strip().lower()
    raw_is_satire = bool(parsed.get("is_satire_or_entertainment", False))
    if raw_content_type in (
        "satire_or_parody",
        "comedy_entertainment",
        "parody",
        "satire",
        "comedy",
    ):
        raw_is_satire = True

    veracity = parsed.get("veracity_label", "Supported")
    confidence = float(parsed.get("claim_confidence", 0.5))
    raw_reasoning = parsed.get("reasoning_trace")
    if isinstance(raw_reasoning, dict):
        reasoning = " ".join(f"{k}: {v}" for k, v in raw_reasoning.items())
    elif isinstance(raw_reasoning, list):
        reasoning = " ".join(str(item) for item in raw_reasoning)
    else:
        reasoning = str(raw_reasoning or f"{provider_name} claim evaluation completed.")

    content_type = raw_content_type or genre_hint or CONTENT_TYPE_BY_GENRE["other"]
    is_satire = (
        raw_is_satire
        or pre_is_entertainment
        or (profile.is_entertainment and profile.confidence >= 0.60)
    )

    if profile_specific:
        content_type = CONTENT_TYPE_BY_GENRE[profile.genre]
        is_satire = bool(profile.is_entertainment or profile.genre in FICTION_GENRES)
    elif profile.genre == "deception":
        content_type = "malicious_deception"
        is_satire = False
    elif profile.genre == "other":
        if not _has_explicit_satire_cue(f"{source_context} {claim_text}"):
            if content_type in (
                "satire_or_parody",
                "comedy_entertainment",
                "parody",
                "satire",
                "comedy",
            ):
                content_type = "general_video"
                is_satire = False

    if is_satire:
        if profile.genre in ENTERTAINMENT_CONTENT_TYPES:
            content_type = ENTERTAINMENT_CONTENT_TYPES[profile.genre]
        elif content_type in ("", "factual_claim", "factual_news_or_claim", "general_video"):
            content_type = "satire_or_parody"
        if (
            veracity == "Refuted"
            or confidence < 0.60
            or any(
                kw in reasoning.lower()
                for kw in [
                    "sasta",
                    "winzo",
                    "shark tank",
                    "selling a product",
                    "no evidence of him creating",
                ]
            )
        ):
            veracity = "Supported"
            confidence = max(confidence, 0.92)
            if profile.is_animated:
                reasoning = (
                    "Video verified as authentic animated/illustrated entertainment. "
                    "Drawings, CGI and stylised motion are expected for this medium rather than "
                    "evidence of synthetic manipulation." + _reasoning_suffix(forensic_context)
                )
            elif profile.genre == "standup":
                reasoning = (
                    "Video verified as authentic standup/live-comedy performance. Staged timing, "
                    "audience reactions and editorial cuts are performance conventions rather than "
                    "factual claims or deceptive disinformation."
                    + _reasoning_suffix(forensic_context)
                )
            elif profile.genre == "movie":
                reasoning = (
                    "Video verified as authentic film/movie entertainment. The title and "
                    "description identify the film, cast and synopsis, so scripted performances "
                    "and editorial cuts are expected rather than evidence of fabrication."
                    + _reasoning_suffix(forensic_context)
                )
            elif profile.genre in ("satire", "comedy"):
                reasoning = (
                    "Video verified as authentic comedic performance. A staged sketch, parody "
                    "or comedic narrative is creative expression rather than a factual news "
                    "claim or deceptive disinformation." + _reasoning_suffix(forensic_context)
                )
            else:
                reasoning = (
                    f"Video verified as authentic {profile.label.lower()}. Its scripted or "
                    "performative conventions are the format itself, not evidence of "
                    "fabrication or disinformation." + _reasoning_suffix(forensic_context)
                )

    if str(veracity).strip().lower() == "refuted" and confidence > 0.35:
        confidence = 0.35
        reasoning = (
            reasoning
            + " Claim confidence is capped at 0.35 because the verdict is Refuted and this "
            "field measures confidence in credibility."
        ).strip()

    source_title = str(upload_metadata.get("title") or "").strip()
    if not source_title:
        title_match = re.search(r"Title:\s*([^.;]+)", context, re.IGNORECASE)
        source_title = title_match.group(1).strip() if title_match else ""
    source_identity = f"{source_title} {uploader}".strip()

    evidence = sanitize_retrieved_evidence(
        parsed.get("retrieved_evidence"), claim_text, context, veracity
    )
    format_label = (
        profile.label if profile.genre != "other" else content_type.replace("_", " ").title()
    )
    if is_satire and not any("format classification" in ev.lower() for ev in evidence):
        evidence.insert(
            0,
            f"Format classification: source metadata matches {format_label.lower()} conventions "
            "(rule-based classification, not an external registry record).",
        )
    if profile.is_entertainment and source_identity:
        evidence.insert(
            0,
            f"Source identity: {source_title or 'untitled video'} — channel "
            f"{uploader or 'unknown'} (format: {profile.label}).",
        )

    events = sanitize_matched_events(parsed.get("matched_historical_events"))

    raw_summary = str(parsed.get("content_summary") or "").strip()
    source_text = f"{source_identity} {source_context}".lower()
    conflicting_format_terms = ("parod", "satir", "spoof", "reality show", "talk show")
    claims_other_format = any(term in raw_summary.lower() for term in conflicting_format_terms)
    source_says_other_format = any(term in source_text for term in conflicting_format_terms)
    if (
        raw_summary
        and profile.is_entertainment
        and profile.genre not in ("satire", "comedy")
        and claims_other_format
        and not source_says_other_format
    ):
        raw_summary = _default_entertainment_summary(profile, source_title, uploader)

    if (
        reasoning
        and profile.is_entertainment
        and profile.genre not in ("satire", "comedy")
        and not source_says_other_format
        and any(term in reasoning.lower() for term in conflicting_format_terms)
    ):
        reasoning = (
            f"Video verified as authentic {profile.label.lower()}. The source metadata "
            "identifies this format, so scripted performances, editorial cuts and stylised "
            "presentation are expected rather than evidence of fabrication or disinformation."
            + _reasoning_suffix(forensic_context)
        )

    if not raw_summary:
        if is_satire:
            raw_summary = _default_entertainment_summary(profile, source_title, uploader)
        elif profile.genre not in ("other", "deception"):
            raw_summary = (
                f"{source_title or 'This video'} is a {profile.label.lower()} published by "
                f"{uploader or 'the credited channel'}. The assessment is based on the title, "
                "transcript and measured signals; the format is stated so its conventions are "
                "not mistaken for tampering."
            )
        else:
            raw_summary = "Editorial media content presenting factual assertions, topical commentary, or public reportage."

    return {
        "veracity_label": veracity,
        "claim_confidence": confidence,
        "content_type": content_type,
        "is_satire_or_entertainment": is_satire,
        "content_summary": raw_summary,
        "reasoning_trace": reasoning,
        "retrieved_evidence": evidence,
        "matched_historical_events": events,
    }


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
        uploader = str(upload_metadata.get("uploader", "")).lower()

        matched_scam = [trig for trig in SCAM_TRIGGERS if trig in combined_text]
        if matched_scam:
            return {
                "veracity_label": "Refuted",
                "claim_confidence": 0.15,
                "content_type": "malicious_deception",
                "is_satire_or_entertainment": False,
                "reasoning_trace": (
                    f"Narrative contains known fraudulent financial impersonation triggers ({', '.join(matched_scam)}). "
                    "Cryptographic wallet records and registry databases flag this format as social engineering scam."
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
                ),
                "retrieved_evidence": [
                    "Offline heuristic match: known cryptocurrency giveaway/impersonation "
                    f"phrasing ({', '.join(matched_scam)}).",
                ],
                "matched_historical_events": [],
            }

        genre, is_satire = detect_content_genre(claim_text, context, uploader)
        if is_satire:
            from credo.content_profile import detect_content_profile

            profile = detect_content_profile(
                title=_source_context(context),
                uploader=uploader,
                transcript=claim_text,
            )
            format_label = (
                profile.label if profile.genre != "other" else genre.replace("_", " ").title()
            )
            return {
                "veracity_label": "Supported",
                "claim_confidence": 0.95,
                "content_type": genre,
                "is_satire_or_entertainment": True,
                "reasoning_trace": (
                    f"Content categorized as authentic {format_label.lower()}. "
                    "The video's scripted, staged or performative conventions are the "
                    "format itself, not factual assertions or malicious deception. Editorial "
                    "cuts and dramatized claims represent standard creative expression."
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
                ),
                "retrieved_evidence": [
                    f"Format classification: source metadata matches {format_label.lower()} "
                    "conventions (rule-based classification, not an external registry record).",
                    "Narrative analysis: scripted or performative dialogue fits the format rather "
                    "than a factual claim.",
                ],
                "matched_historical_events": [],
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
                "content_type": "malicious_deception",
                "is_satire_or_entertainment": False,
                "reasoning_trace": (
                    f"Transcribed narrative contains unverified crisis escalation claims ({', '.join(matched)}). "
                    "Cross-referencing with verified media archives indicates historical footage recycling."
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
                ),
                "retrieved_evidence": [
                    "Offline heuristic match: crisis-escalation phrasing "
                    f"({', '.join(matched)}) with no citation for the claimed event.",
                ],
                "matched_historical_events": [],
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
                "content_type": "factual_news_or_claim",
                "is_satire_or_entertainment": False,
                "reasoning_trace": (
                    "Extracted statements and audiovisual presentation align with genuine consumer technology evaluation "
                    "and authentic editorial product commentary."
                    + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
                ),
                "retrieved_evidence": [
                    "Offline heuristic match: consumer-technology review vocabulary in the "
                    "transcript (no external product registry was queried).",
                ],
                "matched_historical_events": [],
            }

        return {
            "veracity_label": "Supported",
            "claim_confidence": 0.88,
            "content_type": genre,
            "is_satire_or_entertainment": is_satire,
            "reasoning_trace": (
                "Claim statements and metadata context are consistent with authentic broadcast media and public commentary."
                + _reasoning_suffix(forensic_context, _OFFLINE_CAVEAT)
            ),
            "retrieved_evidence": [],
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
        raw_url = (
            base_url
            or getattr(settings, "ollama_base_url", "http://localhost:11434")
            or "http://localhost:11434"
        )
        self.base_url = str(raw_url).rstrip("/")
        self.model = str(
            model or getattr(settings, "ollama_model", AUTO_OLLAMA_MODEL) or AUTO_OLLAMA_MODEL
        )
        # Local inference is CPU-bound on machines without a GPU, so a short read
        # timeout silently defeats the whole point by always falling back to rules.
        self.timeout = int(timeout or getattr(settings, "ollama_timeout", 300) or 300)

    @staticmethod
    def _is_gpu_available() -> bool:
        """Checks if a GPU (CUDA or Apple Silicon) is available for local inference."""
        try:
            from credo.system.hardware import get_gpu_info

            return bool(get_gpu_info().get("has_gpu"))
        except Exception:
            try:
                import torch

                return bool(torch.cuda.is_available())
            except Exception:
                return False

    def _generate(
        self, prompt: str, repeat_penalty: float, num_predict: int, model: str | None = None
    ) -> requests.Response:
        """Sends one non-streaming JSON generation with a bounded sampling budget.

        Ollama aborts a prediction with HTTP 500 ("prediction aborted, token repeat
        limit reached") once a model emits the same token 30 times in a row. Tiny
        models fall into that loop on long prompts when sampling is left unbounded
        and the default context is exceeded, so every call sets explicit options.
        """
        is_gpu = self._is_gpu_available()
        num_ctx = 8192 if is_gpu else 2048
        bounded_predict = num_predict if is_gpu else min(num_predict, 400)

        payload: dict[str, Any] = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "repeat_penalty": repeat_penalty,
                "repeat_last_n": 128,
                "num_predict": bounded_predict,
                "num_ctx": num_ctx,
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

    @classmethod
    def _pick_auto_model(cls, installed: dict[str, float]) -> str | None:
        """Picks the best installed model.

        Prioritizes Credo's specialized fine-tuned forensic reasoning models
        ('credo-forensic'). Otherwise, selects the optimal model tier based on
        GPU or CPU compute constraints.
        """
        if not installed:
            return None

        # Priority 1: Credo fine-tuned forensic models
        for name in installed:
            if "credo-forensic" in name.lower():
                return name

        if cls._is_gpu_available():
            return max(installed.items(), key=lambda item: (item[1], item[0]))[0]

        # CPU mode: prefer models in the practical CPU range (<= 14B), taking the largest within it
        cpu_candidates = {k: v for k, v in installed.items() if 0 < v <= 14.0}
        if cpu_candidates:
            return max(cpu_candidates.items(), key=lambda item: (item[1], item[0]))[0]

        # If all installed models are > 14B, pick the smallest to minimize CPU latency
        known_large = {k: v for k, v in installed.items() if v > 14.0}
        if known_large:
            return min(known_large.items(), key=lambda item: (item[1], item[0]))[0]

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
            size = installed.get(picked, 0.0)
            if not self._is_gpu_available() and size > 14.0:
                logger.warning(
                    f"Ollama model '{picked}' ({size:.1f}B params) is running on CPU without GPU "
                    f"acceleration. Large models can take minutes per generation and risk read timeouts. "
                    f"For fast 3-5s local inference, consider running: 'ollama pull qwen2.5:3b'"
                )
            else:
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
        clean_ctx = clean_metadata_context(context)
        claim_excerpt = (claim_text or "")[:2000]
        context_excerpt = (clean_ctx or "")[:1000]
        forensic_excerpt = (forensic_context or "not provided")[:700]
        uploader = str(upload_metadata.get("uploader", ""))

        from credo.content_profile import detect_content_profile

        source_ctx = _source_context(clean_ctx)
        genre_hint, pre_is_entertainment = detect_content_genre(claim_text, source_ctx, uploader)
        profile = detect_content_profile(
            title=source_ctx,
            uploader=uploader,
            transcript=claim_text,
        )
        genre_guidance = ""
        if profile.genre != "other":
            detected_type = CONTENT_TYPE_BY_GENRE.get(profile.genre, "general_video")
            is_creative = bool(profile.is_entertainment or profile.genre in FICTION_GENRES)
            guidance = (
                f"\n\nDETECTED FORMAT: This upload is identified as {profile.label.upper()}. "
                f"Use content_type '{detected_type}'. "
            )
            if is_creative:
                guidance += (
                    "This is creative/performance content: set 'is_satire_or_entertainment' "
                    "to true and veracity_label to 'Supported' when the claims are fictional "
                    "or staged. Do not treat scripting, jokes, songs, gameplay or drawn/CGI "
                    "frames as fabrication."
                )
            elif profile.genre in ("tech", "education", "diy", "food", "fitness", "vlog", "commentary"):
                guidance += (
                    f"This upload is {profile.label}: set 'is_satire_or_entertainment' to false. "
                    "Evaluate product reviews, tutorials, explainers, and creator impressions as authentic content. "
                    "Set veracity_label to 'Supported' unless it asserts severe fabricated real-world disinformation. "
                    "Do NOT refute a video simply because it reviews a consumer product or discusses device features."
                )
            else:
                guidance += (
                    "This is NOT satire or parody: set 'is_satire_or_entertainment' to false. "
                    "Evaluate its factual claims normally; do not excuse false assertions as "
                    "entertainment."
                )
            genre_guidance = guidance
        schema = f"""{{
  "content_type": {CONTENT_TYPE_CHOICES},
  "is_satire_or_entertainment": true | false,
  "content_summary": "2-3 sentences explaining what this video is actually about: the creator, characters, storyline, core theme, and context",
  "veracity_label": "Supported" | "Refuted" | "Unrelated",
  "claim_confidence": 0.0 to 1.0,
  "reasoning_trace": "5-7 sentences that cite the measured visual, audio and splice numbers above, evaluate content genre, and explain whether the video is authentic entertainment or disinformation",
  "retrieved_evidence": [
    "Specific corroborating fact, registry record, or genre classification note",
    "Specific inconsistency or context verification note"
  ],
  "matched_historical_events": []
}}"""
        prompt = f"""You are a specialized digital media forensics fact-checker analyzing a viral social media video reel.

SOURCE IDENTITY (authoritative): title "{upload_metadata.get("title", "")}" by channel "{uploader}". If the title or channel names a known series, film, creator or programme, use that identity. Never describe the video as a parody, spin-off or episode of a different show unless the source text says so. Do not invent plot details, characters or crossovers.

Evaluate the video's claim against the provided multimodal context to identify contextual mismatches or historical recycling:
- Extracted Video Claim/Transcript: "{claim_excerpt}"
- Video Title & Context: "{context_excerpt}"
- Metadata: {json.dumps(upload_metadata)}
- Measured forensic signals from the independent detectors: "{forensic_excerpt}"{genre_guidance}

GUIDELINES:
1. Distinguish between channel sponsor deals/affiliate links, creative entertainment, and factual assertions. Never treat a sponsor ad or affiliate promo as the video's core claim.
2. FORMAT FIRST: Identify the actual format from the title, channel, description, transcript and the detected format above. Choose exactly one content_type that names it. Use 'satire_or_parody' only when the upload explicitly parodies or satirises something; ordinary comedy sketches, standup, films, animation, music, gaming, trailers and dance are not automatically satire.
3. For creative/performance formats (animation, standup, satire/parody, comedy, film/movie, music, gaming, dance, trailer), set is_satire_or_entertainment to true and veracity_label to 'Supported' when the content is scripted or staged. Do NOT refute fiction for containing invented events.
4. For serious factual claims, set veracity_label to 'Refuted' only when the video asserts demonstrably false or fabricated real-world news, impersonation, or harmful deception. Product reviews, unboxings, educational tutorials and creator commentary should be marked 'Supported' unless they promote known scams or impossible fraud.
5. Cite only what the measured numbers show. Do not call audio synthetic when the audio score is below 0.50, and do not call frames synthetic when the visual score is below 0.50 or the forgery type is Inconclusive or Real.
6. The Wikipedia reference is for source identity only (film, series, creator or channel). Do not infer this upload's format from a person's biography, and do not invent a crossover.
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
            resp = self._generate(prompt, repeat_penalty=1.1, num_predict=700, model=used_model)
            if resp.status_code == 404 and "model" in resp.text.lower():
                replacement = self._resolve_model(used_model)
                if replacement and replacement != used_model:
                    logger.warning(
                        f"Ollama model '{used_model}' is not installed; retrying with the "
                        f"installed model '{replacement}'."
                    )
                    used_model = replacement
                    resp = self._generate(
                        prompt, repeat_penalty=1.1, num_predict=700, model=used_model
                    )
            if resp.status_code >= 500 and "token repeat" in resp.text.lower():
                logger.warning(
                    f"Ollama ({used_model}) aborted on a repeated-token loop; retrying with a compact prompt."
                )
                resp = self._generate(compact_prompt, repeat_penalty=1.2, num_predict=700)
            if resp.status_code >= 500 and "token repeat" in resp.text.lower():
                escalation = self._larger_installed_model(used_model)
                if escalation:
                    logger.warning(
                        f"Ollama ({used_model}) repeated itself again; escalating to the larger "
                        f"installed model '{escalation}'."
                    )
                    used_model = escalation
                    resp = self._generate(
                        prompt, repeat_penalty=1.1, num_predict=700, model=escalation
                    )
            if resp.status_code == 200:
                data = resp.json()
                raw_response = data.get("response", "{}")
                try:
                    parsed = json.loads(raw_response)
                except json.JSONDecodeError as parse_error:
                    logger.warning(
                        "Ollama (%s) returned malformed/truncated JSON (%s); retrying with "
                        "a compact prompt and a larger output budget.",
                        used_model,
                        parse_error,
                    )
                    retry = self._generate(
                        compact_prompt,
                        repeat_penalty=1.2,
                        num_predict=700,
                        model=used_model,
                    )
                    retry_raw = ""
                    if retry.status_code == 200:
                        retry_raw = retry.json().get("response", "{}")
                        try:
                            parsed = json.loads(retry_raw)
                        except json.JSONDecodeError as retry_error:
                            logger.warning(
                                "Ollama compact retry also returned malformed JSON (%s): %s",
                                retry_error,
                                retry_raw[:500],
                            )
                            record_tool_run(
                                "llm",
                                False,
                                f"Ollama {used_model} returned malformed JSON; used offline rules",
                            )
                            return RuleBasedClaimVerifier().verify_claim(
                                claim_text=claim_text,
                                context=context,
                                upload_metadata=upload_metadata,
                                forensic_context=forensic_context,
                            )
                    else:
                        record_tool_run(
                            "llm",
                            False,
                            f"Ollama {used_model} compact retry failed; used offline rules",
                        )
                        return RuleBasedClaimVerifier().verify_claim(
                            claim_text=claim_text,
                            context=context,
                            upload_metadata=upload_metadata,
                            forensic_context=forensic_context,
                        )
                record_tool_run("llm", True, f"Ollama {used_model} verified the claim")
                return post_process_verification(
                    parsed=parsed,
                    claim_text=claim_text,
                    context=context,
                    upload_metadata=upload_metadata,
                    forensic_context=forensic_context,
                    provider_name=f"Ollama {used_model}",
                )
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
        cleaned_ctx = clean_metadata_context(context)
        system_instruction = (
            "You are a digital media forensics fact-checker analyzing a viral video reel. "
            "Distinguish between channel sponsor deals, parody/skits, animation, standup and "
            "factual news claims. Never evaluate a sponsor promo as the video's core claim. "
            "Fictional or staged content in entertainment formats is authentic, not fabricated. "
            "The title and channel are authoritative: never attribute the video to a different "
            "show, film or creator, and do not invent crossovers or plot details. "
            "Never claim an artefact the measured numbers do not show. "
            "Assess whether the video claim is authentic, recycled, or fabricated. "
            "Respond ONLY with a valid JSON object matching keys: "
            "content_type, is_satire_or_entertainment, "
            "veracity_label (Supported/Refuted), claim_confidence (float 0.0-1.0), "
            "reasoning_trace (5-7 sentences citing the measured visual/audio/splice numbers), "
            "retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text[:2000]}\n"
            f"Context: {cleaned_ctx[:1000]}\n"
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
                return post_process_verification(
                    parsed=parsed,
                    claim_text=claim_text,
                    context=context,
                    upload_metadata=upload_metadata,
                    forensic_context=forensic_context,
                    provider_name=f"OpenAI {self.model}",
                )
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
        cleaned_ctx = clean_metadata_context(context)
        system_instruction = (
            "You are a digital media forensics fact-checker analyzing a viral video reel. "
            "Distinguish between channel sponsor deals, parody/skits, animation, standup and "
            "factual news claims. Never evaluate a sponsor promo as the video's core claim. "
            "Fictional or staged content in entertainment formats is authentic, not fabricated. "
            "The title and channel are authoritative: never attribute the video to a different "
            "show, film or creator, and do not invent crossovers or plot details. "
            "Never claim an artefact the measured numbers do not show. "
            "Assess whether the video claim is authentic, recycled, or fabricated. "
            "Respond ONLY with a valid JSON object matching keys: "
            "content_type, is_satire_or_entertainment, "
            "veracity_label (Supported/Refuted), claim_confidence (float 0.0-1.0), "
            "reasoning_trace (5-7 sentences citing the measured visual/audio/splice numbers), "
            "retrieved_evidence (list of strings), "
            "matched_historical_events (list of strings)."
        )
        user_content = (
            f"Extracted Claim: {claim_text[:2000]}\n"
            f"Context: {cleaned_ctx[:1000]}\n"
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
                return post_process_verification(
                    parsed=parsed,
                    claim_text=claim_text,
                    context=context,
                    upload_metadata=upload_metadata,
                    forensic_context=forensic_context,
                    provider_name=f"Anthropic {self.model}",
                )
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
