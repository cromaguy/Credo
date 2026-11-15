"""Format and genre awareness for the forensic stack.

The detectors were calibrated on live-action camera footage. Animation, standup,
sketch comedy, music videos, gaming capture and sports highlights are legitimate
formats whose lighting, chroma, editing and compression differ from camera
footage; scoring them as if they were photographs produces confident false
positives (the still-image classifier calls hand-drawn frames "artificial" at
90%+). This module classifies the format from metadata and transcript so each
stage can apply the right calibration and state its limits in the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

CONTENT_TYPE_BY_GENRE = {
    "animation": "animation_entertainment",
    "standup": "standup_entertainment",
    "satire": "satire_or_parody",
    "comedy": "comedy_entertainment",
    "movie": "film_entertainment",
    "music": "music_entertainment",
    "gaming": "gaming_entertainment",
    "sports": "sports_entertainment",
    "news": "factual_news_or_claim",
    "education": "educational_content",
    "podcast": "podcast_interview",
    "vlog": "vlog",
    "tech": "tech_review",
    "reaction": "reaction_video",
    "commentary": "commentary",
    "diy": "diy_tutorial",
    "fitness": "fitness_content",
    "food": "food_content",
    "dance": "dance_performance",
    "fashion": "fashion_beauty",
    "trailer": "trailer",
    "advertisement": "advertisement",
    "deception": "malicious_deception",
    "other": "general_video",
}

FICTION_GENRES = (
    "animation",
    "standup",
    "satire",
    "comedy",
    "movie",
    "music",
    "gaming",
    "dance",
    "trailer",
)

CREATIVE_CONTENT_TYPES = tuple(CONTENT_TYPE_BY_GENRE[genre] for genre in FICTION_GENRES)


@dataclass(frozen=True)
class ContentProfile:
    """The format a video belongs to, with the evidence that produced it."""

    genre: str
    is_entertainment: bool = False
    is_animated: bool = False
    is_performance: bool = False
    is_news: bool = False
    confidence: float = 0.0
    reasons: tuple[str, ...] = ()

    CREATIVE_GENRES = (
        "animation",
        "standup",
        "satire",
        "comedy",
        "movie",
        "music",
        "gaming",
        "dance",
        "trailer",
        "sports",
    )

    @property
    def is_creative(self) -> bool:
        """True for formats where synthetic-looking pixels are expected."""
        return self.genre in self.CREATIVE_GENRES

    @property
    def label(self) -> str:
        return {
            "animation": "Animation / Cartoon",
            "standup": "Standup / Live Comedy",
            "satire": "Satire / Parody",
            "comedy": "Comedy / Sketch",
            "movie": "Film / Movie",
            "music": "Music Video / Performance",
            "gaming": "Gaming / Screen Capture",
            "sports": "Sports / Highlights",
            "news": "News / Public Affairs",
            "education": "Education / Documentary",
            "podcast": "Podcast / Interview",
            "vlog": "Vlog / Daily Life",
            "tech": "Tech / Product Review",
            "reaction": "Reaction Video",
            "commentary": "Commentary / Analysis",
            "diy": "DIY / Craft",
            "fitness": "Fitness / Workout",
            "food": "Food / Recipe",
            "dance": "Dance / Choreography",
            "fashion": "Fashion / Beauty",
            "trailer": "Trailer / Teaser",
            "advertisement": "Advertisement / Promo",
            "deception": "Deceptive / Scam Format",
            "other": "General Video",
        }.get(self.genre, "General Video")


def _pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(term) for term in terms) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )


ANIMATION_TERMS = (
    "cartoon",
    "cartoons",
    "animated",
    "animation",
    "anime",
    "manga",
    "manhwa",
    "webtoon",
    "comic",
    "comics",
    "cgi",
    "cel shaded",
    "cel-shaded",
    "claymation",
    "stop motion",
    "stop-motion",
    "2d animation",
    "3d animation",
    "illustration",
    "motion graphics",
    "animated series",
    "animated film",
    "animated movie",
    "animated short",
    "shonen",
    "shounen",
)

STANDUP_TERMS = (
    "standup",
    "stand-up",
    "stand up comedy",
    "comedy special",
    "open mic",
    "open-mic",
    "crowd work",
    "comedian",
    "comedy club",
    "live at the comedy",
    "netflix comedy",
    "comedy set",
)

SATIRE_TERMS = (
    "parody",
    "spoof",
    "satire",
    "satirical",
    "mockumentary",
    "sasta",
    "shaark tank",
    "shark tank parody",
)

COMEDY_TERMS = (
    "comedy",
    "comedic",
    "sketch",
    "skit",
    "roast",
    "prank",
    "funny",
    "humor",
    "humour",
    "meme",
    "blooper",
    "bloopers",
    "gag",
)

FILM_TERMS = (
    "movie",
    "movies",
    "film",
    "films",
    "feature film",
    "full movie",
    "movie clip",
    "film clip",
    "short film",
    "cinema",
    "synopsis",
)

FILM_DISTRACTOR_TERMS = (
    "trailer",
    "teaser",
    "review",
    "reaction",
    "breakdown",
    "explained",
    "behind the scenes",
    "interview",
    "commentary",
    "analysis",
)

MUSIC_TERMS = (
    "music video",
    "official video",
    "official music",
    "lyric video",
    "lyrics",
    "audio song",
    "full song",
    "album",
    "single",
    "concert",
    "live performance",
    "remix",
    "cover song",
    "feat.",
    "ft.",
)

GAMING_TERMS = (
    "gameplay",
    "walkthrough",
    "let's play",
    "lets play",
    "livestream",
    "live stream",
    "esports",
    "speedrun",
    "minecraft",
    "fortnite",
    "gta",
    "valorant",
    "pubg",
    "free fire",
    "roblox",
    "call of duty",
)

SPORTS_TERMS = (
    "highlights",
    "match highlights",
    "full match",
    "cricket",
    "football",
    "soccer",
    "ipl",
    "nba",
    "fifa",
    "world cup",
    "wickets",
    "goalkeeper",
    "touchdown",
    "grand slam",
)

NEWS_TERMS = (
    "breaking news",
    "news report",
    "press conference",
    "official statement",
    "ministry of",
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
    "election results",
    "budget session",
)

EDUCATION_TERMS = (
    "explained",
    "explainer",
    "tutorial",
    "documentary",
    "lecture",
    "science",
    "history of",
    "how to",
    "how-to",
    "masterclass",
    "course",
)

PODCAST_TERMS = (
    "podcast",
    "interview",
    "talk show",
    "talkshow",
    "radio show",
    "conversation with",
    "episode with",
    "sit down with",
)

VLOG_TERMS = (
    "vlog",
    "day in my life",
    "daily routine",
    "travel vlog",
    "family vlog",
    "morning routine",
    "week in my life",
)

TECH_TERMS = (
    "tech review",
    "product review",
    "unboxing",
    "smartphone",
    "laptop",
    "gadget",
    "iphone",
    "android phone",
    "camera review",
    "benchmark",
)

REACTION_TERMS = (
    "reaction",
    "reacts",
    "reacting to",
    "my reaction",
    "watch party",
    "first time watching",
)

COMMENTARY_TERMS = (
    "commentary",
    "analysis",
    "breakdown",
    "explained in",
    "my thoughts on",
    "opinion on",
    "deep dive",
)

DIY_TERMS = (
    "diy",
    "how i made",
    "how to make",
    "craft",
    "handmade",
    "woodworking",
    "home project",
)

FITNESS_TERMS = (
    "workout",
    "fitness",
    "gym",
    "yoga",
    "exercise routine",
    "weight loss",
    "bodybuilding",
)

FOOD_TERMS = (
    "recipe",
    "cooking",
    "food review",
    "mukbang",
    "street food",
    "baking",
    "kitchen",
)

DANCE_TERMS = (
    "dance",
    "choreography",
    "dance cover",
    "dance performance",
    "ballet",
    "hip hop dance",
)

FASHION_TERMS = (
    "fashion",
    "outfit",
    "makeup",
    "beauty",
    "skincare",
    "lookbook",
    "get ready with me",
)

TRAILER_TERMS = (
    "official trailer",
    "trailer",
    "teaser",
    "first look",
    "promo clip",
)

AD_TERMS = (
    "advertisement",
    "advert",
    "sponsored",
    "promo",
    "promotion",
    "unboxing",
    "product review",
    "affiliate",
    "use code",
    "discount code",
)

SCAM_TERMS = (
    "crypto giveaway",
    "free bitcoin",
    "double your money",
    "send btc",
    "send eth",
    "guaranteed return",
    "elon musk giveaway",
    "doubling cryptocurrency",
)

LAUGHTER_MARKERS = (
    "[laughter]",
    "(laughter)",
    "[laughs]",
    "(laughs)",
    "[applause]",
    "(applause)",
    "audience laughing",
    "crowd laughing",
    "hahaha",
    "hahahaha",
)

KNOWN_ANIMATION_CREATORS = (
    "pixar",
    "disney",
    "cartoon network",
    "nickelodeon",
    "monsta",
    "anime",
)

KNOWN_COMEDY_CREATORS = (
    "ashish chanchlani",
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
    "kenny sebastian",
    "abhishek upmanyu",
    "vir das",
)

_ANIMATION_RE = _pattern(ANIMATION_TERMS)
_STANDUP_RE = _pattern(STANDUP_TERMS)
_SATIRE_RE = _pattern(SATIRE_TERMS)
_COMEDY_RE = _pattern(COMEDY_TERMS)
_FILM_RE = _pattern(FILM_TERMS)
_FILM_DISTRACTOR_RE = _pattern(FILM_DISTRACTOR_TERMS)
_MUSIC_RE = _pattern(MUSIC_TERMS)
_GAMING_RE = _pattern(GAMING_TERMS)
_SPORTS_RE = _pattern(SPORTS_TERMS)
_NEWS_RE = _pattern(NEWS_TERMS)
_EDUCATION_RE = _pattern(EDUCATION_TERMS)
_PODCAST_RE = _pattern(PODCAST_TERMS)
_VLOG_RE = _pattern(VLOG_TERMS)
_TECH_RE = _pattern(TECH_TERMS)
_REACTION_RE = _pattern(REACTION_TERMS)
_COMMENTARY_RE = _pattern(COMMENTARY_TERMS)
_DIY_RE = _pattern(DIY_TERMS)
_FITNESS_RE = _pattern(FITNESS_TERMS)
_FOOD_RE = _pattern(FOOD_TERMS)
_DANCE_RE = _pattern(DANCE_TERMS)
_FASHION_RE = _pattern(FASHION_TERMS)
_TRAILER_RE = _pattern(TRAILER_TERMS)
_AD_RE = _pattern(AD_TERMS)
_SCAM_RE = _pattern(SCAM_TERMS)


def _metadata_text(raw_metadata: dict[str, Any] | None) -> str:
    if not isinstance(raw_metadata, dict):
        return ""
    parts: list[str] = []
    for key in ("category", "categories", "tags", "genre", "channel", "uploader"):
        value = raw_metadata.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(item) for item in value if item)
    return " ".join(parts)


def _category_genre(raw_metadata: dict[str, Any] | None) -> str:
    text = _metadata_text(raw_metadata).lower()
    for term, genre in (
        ("film & animation", "movie"),
        ("animation", "animation"),
        ("comedy", "comedy"),
        ("music", "music"),
        ("gaming", "gaming"),
        ("sports", "sports"),
        ("news & politics", "news"),
        ("news", "news"),
        ("education", "education"),
        ("science & technology", "tech"),
        ("howto & style", "diy"),
        ("people & blogs", "vlog"),
        ("travel & events", "vlog"),
    ):
        if term in text:
            return genre
    return ""


def _match(
    pattern: re.Pattern[str], title: str, description: str, transcript: str
) -> tuple[bool, str, float]:
    if pattern.search(title):
        return True, "title/channel", 0.9
    if pattern.search(description):
        return True, "description", 0.72
    if pattern.search(transcript):
        return True, "transcript", 0.58
    return False, "", 0.0


def detect_content_profile(
    *,
    title: str | None = None,
    description: str | None = None,
    uploader: str | None = None,
    transcript: str | None = None,
    raw_metadata: dict[str, Any] | None = None,
    reference_context: str | None = None,
) -> ContentProfile:
    """Classifies a video's format, preferring explicit metadata over transcript cues."""
    title_text = " ".join(filter(None, [title or "", uploader or ""]))
    description_text = description or ""
    transcript_text = (transcript or "")[:4000]
    combined = " ".join([title_text, description_text, transcript_text]).lower()

    if _SCAM_RE.search(combined):
        return ContentProfile(
            genre="deception",
            confidence=0.9,
            reasons=("Known fraudulent financial trigger in the metadata or transcript.",),
        )

    category = _category_genre(raw_metadata)
    if category:
        title_text = f"{title_text} {category}"

    ref_text = reference_context or ""
    if ref_text:
        ref_lower = ref_text.lower()
        if any(
            marker in ref_lower
            for marker in (
                "is an anime",
                "is a japanese manga",
                "is an animated",
                "is a cartoon",
                "anime television series",
                "anime series",
                "animated series",
                "manga series",
                "anime and toyline",
                "animated franchise",
                "animated film",
                "animated sitcom",
                "cgi animated",
                "computer-animated",
                "comic book series",
                "fictional character",
                "fictional universe",
            )
        ) or _ANIMATION_RE.search(ref_text):
            return ContentProfile(
                genre="animation",
                is_entertainment=True,
                is_animated=True,
                is_performance=True,
                confidence=0.92,
                reasons=("Animation/anime confirmed via reference context.",),
            )
        if any(
            marker in ref_lower
            for marker in (
                "is a satirical",
                "is a parody",
                "satirical television",
                "satirical news",
                "parody of",
            )
        ):
            return ContentProfile(
                genre="satire",
                is_entertainment=True,
                is_creative=True,
                is_performance=True,
                confidence=0.90,
                reasons=("Satire confirmed via reference context.",),
            )

    matched, where, conf = _match(_ANIMATION_RE, title_text, description_text, transcript_text)
    if not matched and any(name in (uploader or "").lower() for name in KNOWN_ANIMATION_CREATORS):
        matched, where, conf = True, "creator", 0.85
    if matched:
        return ContentProfile(
            genre="animation",
            is_entertainment=True,
            is_animated=True,
            is_performance=True,
            confidence=conf,
            reasons=(f"Animation/cartoon signal in the {where}.",),
        )

    matched, where, conf = _match(_STANDUP_RE, title_text, description_text, transcript_text)
    if not matched:
        laughter_hits = sum(marker in transcript_text.lower() for marker in LAUGHTER_MARKERS)
        if laughter_hits >= 2:
            matched, where, conf = True, "transcript", 0.62
    if matched:
        return ContentProfile(
            genre="standup",
            is_entertainment=True,
            is_performance=True,
            confidence=conf,
            reasons=(f"Standup/live-comedy signal in the {where}.",),
        )

    matched, where, conf = _match(_SATIRE_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="satire",
            is_entertainment=True,
            is_performance=True,
            confidence=conf,
            reasons=(f"Satire/parody signal in the {where}.",),
        )

    matched, where, conf = _match(_FILM_RE, title_text, description_text, transcript_text)
    if matched:
        film_text = f"{title_text} {description_text}"
        if not _FILM_DISTRACTOR_RE.search(film_text):
            return ContentProfile(
                genre="movie",
                is_entertainment=True,
                is_performance=True,
                confidence=conf,
                reasons=(f"Film/movie signal in the {where}.",),
            )

    matched, where, conf = _match(_COMEDY_RE, title_text, description_text, transcript_text)
    if any(name in (uploader or "").lower() for name in KNOWN_COMEDY_CREATORS):
        matched, where, conf = True, "creator", 0.85
    if matched:
        return ContentProfile(
            genre="comedy",
            is_entertainment=True,
            is_performance=True,
            confidence=conf,
            reasons=(f"Comedy/sketch signal in the {where}.",),
        )

    matched, where, conf = _match(_MUSIC_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="music",
            is_entertainment=True,
            is_performance=True,
            confidence=conf,
            reasons=(f"Music/performance signal in the {where}.",),
        )

    matched, where, conf = _match(_GAMING_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="gaming",
            is_entertainment=True,
            confidence=conf,
            reasons=(f"Gaming/screen-capture signal in the {where}.",),
        )

    matched, where, conf = _match(_SPORTS_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="sports",
            confidence=conf,
            reasons=(f"Sports/highlights signal in the {where}.",),
        )

    matched, where, conf = _match(_NEWS_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="news",
            is_news=True,
            confidence=conf,
            reasons=(f"News/public-affairs signal in the {where}.",),
        )

    matched, where, conf = _match(_EDUCATION_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="education",
            confidence=conf,
            reasons=(f"Education/documentary signal in the {where}.",),
        )

    for genre, pattern in (
        ("podcast", _PODCAST_RE),
        ("vlog", _VLOG_RE),
        ("tech", _TECH_RE),
        ("reaction", _REACTION_RE),
        ("commentary", _COMMENTARY_RE),
        ("diy", _DIY_RE),
        ("fitness", _FITNESS_RE),
        ("food", _FOOD_RE),
        ("dance", _DANCE_RE),
        ("fashion", _FASHION_RE),
        ("trailer", _TRAILER_RE),
    ):
        matched, where, conf = _match(pattern, title_text, description_text, transcript_text)
        if matched:
            is_performance = genre in ("dance", "trailer")
            return ContentProfile(
                genre=genre,
                is_entertainment=is_performance,
                is_performance=is_performance,
                confidence=conf,
                reasons=(f"{genre.replace('_', ' ').title()} signal in the {where}.",),
            )

    matched, where, conf = _match(_AD_RE, title_text, description_text, transcript_text)
    if matched:
        return ContentProfile(
            genre="advertisement",
            confidence=conf,
            reasons=(f"Advertisement/promo signal in the {where}.",),
        )

    return ContentProfile(genre="other", confidence=0.25)


def profile_for_ingestion(
    ingestion: Any, transcript: str = "", reference_context: str | None = None
) -> ContentProfile:
    """Convenience wrapper for detector code that receives an ingestion result."""
    return detect_content_profile(
        title=getattr(ingestion, "title", None),
        description=getattr(ingestion, "description", None),
        uploader=getattr(ingestion, "uploader", None),
        transcript=transcript,
        raw_metadata=getattr(ingestion, "raw_metadata", None),
        reference_context=reference_context,
    )
