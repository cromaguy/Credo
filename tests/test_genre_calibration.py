"""Edge cases for genres the forensic stack was not calibrated on."""

from types import SimpleNamespace

from credo.content_profile import detect_content_profile
from credo.detectors.audio_detector import cutoff_is_probeable
from credo.detectors.llm_client import detect_content_genre, post_process_verification
from credo.detectors.splice_detector import cap_splice_for_profile
from credo.detectors.visual_detector import calibrate_visual_medium
from credo.fusion.rule_combiner import WeightedRuleCombiner
from credo.schemas import (
    AudioDetectorResult,
    ClaimVerifierResult,
    CredibilityVerdict,
    DetectorResults,
    SpliceDetectorResult,
    VisualDetectorResult,
)


def _profile(**kwargs):
    return detect_content_profile(**kwargs)


def test_animation_summary_cannot_invent_an_unrelated_show():
    result = post_process_verification(
        parsed={
            "veracity_label": "Supported",
            "claim_confidence": 0.85,
            "reasoning_trace": "Animated episode.",
            "content_summary": "The video parodies RuPaul's Drag Race Season 3 Episode 9.",
            "retrieved_evidence": [],
        },
        claim_text="A superhero defeats a villain.",
        context="Title: BoBoiBoy Hindi - Season 3 I Ep 9. Channel/uploader: Monsta Awesome.",
        upload_metadata={"title": "BoBoiBoy Hindi - Season 3 I Ep 9", "uploader": "Monsta Awesome"},
        provider_name="test",
    )
    assert "rupaul" not in result["content_summary"].lower()
    assert "boboiboy" in result["content_summary"].lower()
    assert any("Monsta Awesome" in item for item in result["retrieved_evidence"])


def test_nonfiction_formats_get_specific_content_types():
    assert detect_content_genre("", "Title: IPL Match Highlights", "Sports Desk") == (
        "sports_entertainment",
        False,
    )
    assert detect_content_genre("", "Title: Podcast Episode with a scientist", "Host") == (
        "podcast_interview",
        False,
    )
    assert detect_content_genre("", "Title: A day in my life vlog", "Creator") == (
        "vlog",
        False,
    )
    assert detect_content_genre("", "Title: iPhone unboxing and camera review", "Tech") == (
        "tech_review",
        False,
    )


def test_wikipedia_lookup_parses_and_attributes_pages(monkeypatch):
    from credo import knowledge

    class _Resp:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, params=None, headers=None, timeout=None):
        if url.endswith("api.php"):
            return _Resp({"query": {"search": [{"title": "BoBoiBoy"}]}})
        return _Resp(
            {
                "extract": "BoBoiBoy is a Malaysian animated series about a boy with elemental powers.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/BoBoiBoy"}},
            }
        )

    knowledge.clear_cache()
    monkeypatch.setattr(knowledge.requests, "get", fake_get)
    refs = knowledge.lookup_wikipedia(
        "BoBoiBoy Hindi - Season 3 I Ep 9", "Monsta Awesome", timeout=0.1
    )
    assert len(refs) == 1
    assert "BoBoiBoy is a Malaysian animated series" in refs[0]
    assert "wikipedia.org/wiki/BoBoiBoy" in refs[0]
    assert "Tertiary source" in refs[0]


def test_wikipedia_offline_degrades_to_nothing(monkeypatch):
    from credo import knowledge

    def fake_get(*args, **kwargs):
        raise OSError("offline")

    knowledge.clear_cache()
    monkeypatch.setattr(knowledge.requests, "get", fake_get)
    assert knowledge.lookup_wikipedia("Some Video", "Channel", timeout=0.1) == []


def test_wikipedia_reference_is_attributed_and_used(monkeypatch):
    from credo import knowledge
    from credo.config import settings

    monkeypatch.setattr(settings, "wikipedia_lookup_enabled", True)

    monkeypatch.setattr(
        knowledge,
        "lookup_wikipedia",
        lambda *args, **kwargs: [
            "Wikipedia reference — BoBoiBoy: BoBoiBoy is a Malaysian animated series. "
            "(https://en.wikipedia.org/wiki/BoBoiBoy). Tertiary source; verify against primary reporting."
        ],
    )
    captured = {}

    class _Client:
        def verify_claim(self, **kwargs):
            captured.update(kwargs)
            return {
                "veracity_label": "Supported",
                "claim_confidence": 0.9,
                "reasoning_trace": "Animated series.",
                "retrieved_evidence": [],
                "matched_historical_events": [],
            }

    from credo.detectors.claim_verifier import ClaimVerifier
    from credo.schemas import PlatformSource

    verifier = ClaimVerifier.__new__(ClaimVerifier)
    verifier._fact_check_lookup = lambda query: ([], "")  # type: ignore[method-assign]
    ingestion = SimpleNamespace(
        title="BoBoiBoy Hindi - Season 3 I Ep 9",
        description="",
        uploader="Monsta Awesome",
        platform=PlatformSource.YOUTUBE,
        upload_timestamp=None,
        duration_seconds=300.0,
        video_id="vid_test",
        local_video_path="x",
        source_url="x",
    )
    features = SimpleNamespace(full_transcript_text="A superhero defeats a villain.")

    result = verifier.analyze(ingestion, features, llm_client=_Client())
    assert "Wikipedia reference — BoBoiBoy" in captured["context"]
    assert any("Wikipedia reference" in item for item in result.retrieved_evidence)
    assert "Reference lookup" in result.reasoning_trace


def test_fact_check_lookup_is_not_skipped_for_entertainment(monkeypatch):
    from types import SimpleNamespace

    from credo import knowledge

    monkeypatch.setattr(knowledge, "lookup_wikipedia", lambda *args, **kwargs: [])

    from credo.detectors.claim_verifier import ClaimVerifier
    from credo.schemas import PlatformSource

    class _Client:
        def verify_claim(self, **kwargs):
            return {
                "veracity_label": "Supported",
                "claim_confidence": 0.9,
                "content_type": "animation_entertainment",
                "is_satire_or_entertainment": True,
                "content_summary": "Animated episode.",
                "reasoning_trace": "Authentic animation.",
                "retrieved_evidence": [],
                "matched_historical_events": [],
            }

    verifier = ClaimVerifier.__new__(ClaimVerifier)
    seen = {}

    def fake_lookup(query):
        seen["query"] = query
        return ["ClaimReview: Monsta Studios publishes BoBoiBoy."], ""

    verifier._fact_check_lookup = fake_lookup  # type: ignore[method-assign]
    ingestion = SimpleNamespace(
        title="BoBoiBoy Hindi - Season 3 I Ep 9",
        description="",
        uploader="Monsta Awesome",
        platform=PlatformSource.YOUTUBE,
        upload_timestamp=None,
        duration_seconds=300.0,
        video_id="vid_test",
        local_video_path="x",
        source_url="x",
    )
    features = SimpleNamespace(full_transcript_text="A superhero defeats a villain.")

    result = verifier.analyze(ingestion, features, llm_client=_Client())
    assert seen["query"] == "BoBoiBoy Hindi - Season 3 I Ep 9 Monsta Awesome"
    assert any("ClaimReview" in item for item in result.retrieved_evidence)
    assert any("Creative entertainment" in item for item in result.retrieved_evidence)


def test_movie_is_its_own_format_not_a_parody_bucket():
    context = (
        "Title: Entertainment | Akshay Kumar, Tamannaah Bhatia | Hindi Movie Part 2. "
        "Channel/uploader: Pen Multiplex. Description: Movie Name - Entertainment. "
        "Movie Cast - Akshay Kumar, Tamannaah Bhatia. Synopsis - Akhil finds out he is the heir."
    )
    profile = _profile(
        title="Entertainment | Akshay Kumar, Tamannaah Bhatia | Hindi Movie Part 2",
        description=(
            "Movie Name - Entertainment. Movie Cast - Akshay Kumar, Tamannaah Bhatia. "
            "Synopsis - Akhil finds out he is the heir."
        ),
        uploader="Pen Multiplex",
    )
    assert profile.genre == "movie"
    assert profile.is_performance and profile.is_entertainment
    assert detect_content_genre("", context, "Pen Multiplex") == (
        "film_entertainment",
        True,
    )


def test_comedy_and_satire_are_separate_categories():
    assert _profile(title="Comedy Sketch - Office Meeting").genre == "comedy"
    assert _profile(title="Standup Comedy Special").genre == "standup"
    assert _profile(title="Parody of Shark Tank").genre == "satire"
    assert detect_content_genre("", "Title: Comedy Sketch - Office Meeting", "Creator") == (
        "comedy_entertainment",
        True,
    )
    assert detect_content_genre("", "Title: Parody of Shark Tank", "Creator") == (
        "satire_or_parody",
        True,
    )


def test_movie_summary_and_reasoning_do_not_invent_parody():
    result = post_process_verification(
        parsed={
            "content_type": "satire_or_parody",
            "is_satire_or_entertainment": True,
            "veracity_label": "Supported",
            "claim_confidence": 0.95,
            "content_summary": "The video parodies a reality show about money management.",
            "reasoning_trace": "The clip is a parody of a reality show.",
            "retrieved_evidence": [],
        },
        claim_text="Tell me what you have to do.",
        context=(
            "Title: Entertainment | Akshay Kumar, Tamannaah Bhatia | Hindi Movie Part 2. "
            "Channel/uploader: Pen Multiplex. Description: Movie Name - Entertainment. "
            "Movie Cast - Akshay Kumar. Synopsis - Akhil finds out he is the heir."
        ),
        upload_metadata={
            "title": "Entertainment | Akshay Kumar, Tamannaah Bhatia | Hindi Movie Part 2",
            "uploader": "Pen Multiplex",
        },
        provider_name="test",
    )
    assert result["content_type"] == "film_entertainment"
    assert result["is_satire_or_entertainment"] is True
    assert "parody" not in result["content_summary"].lower()
    assert "film" in result["content_summary"].lower()
    assert "parody" not in result["reasoning_trace"].lower()


def test_detected_news_format_overrides_llm_satire_label():
    result = post_process_verification(
        parsed={
            "content_type": "satire_or_parody",
            "is_satire_or_entertainment": True,
            "veracity_label": "Supported",
            "claim_confidence": 0.9,
            "content_summary": "A news report.",
            "reasoning_trace": "The bulletin reports a curfew.",
            "retrieved_evidence": [],
        },
        claim_text="A curfew was imposed downtown.",
        context="Title: Breaking News: curfew imposed downtown. Channel/uploader: News Desk.",
        upload_metadata={
            "title": "Breaking News: curfew imposed downtown",
            "uploader": "News Desk",
        },
        provider_name="test",
    )
    assert result["content_type"] == "factual_news_or_claim"
    assert result["is_satire_or_entertainment"] is False


def test_wikipedia_biography_does_not_force_a_movie_format():
    result = post_process_verification(
        parsed={
            "content_type": "factual_claim",
            "is_satire_or_entertainment": False,
            "veracity_label": "Supported",
            "claim_confidence": 0.8,
            "content_summary": "A clip from a day at the beach.",
            "reasoning_trace": "The clip shows a beach.",
            "retrieved_evidence": [],
        },
        claim_text="We walked along the beach.",
        context=(
            "Title: Holiday clip from the beach. Uploader: Someone. Available at https://example.com. "
            "Reference context (Wikipedia, attributed): An actor appeared in many films."
        ),
        upload_metadata={"title": "Holiday clip from the beach", "uploader": "Someone"},
        provider_name="test",
    )
    assert result["content_type"] != "film_entertainment"
    assert result["content_type"] in ("general_video", "factual_claim")


def test_unknown_video_does_not_default_to_parody_without_a_cue():
    result = post_process_verification(
        parsed={
            "content_type": "satire_or_parody",
            "is_satire_or_entertainment": True,
            "veracity_label": "Supported",
            "claim_confidence": 0.9,
            "content_summary": "A clip from a day at the beach.",
            "reasoning_trace": "The clip shows a beach.",
            "retrieved_evidence": [],
        },
        claim_text="We walked along the beach.",
        context="Title: Holiday clip from the beach. Uploader: Someone.",
        upload_metadata={"title": "Holiday clip from the beach", "uploader": "Someone"},
        provider_name="test",
    )
    assert result["content_type"] == "general_video"
    assert result["is_satire_or_entertainment"] is False


def test_profiles_cover_animation_standup_music_gaming_news_and_scams():
    cartoon = _profile(title="BoBoiBoy Cartoon Full Episode", uploader="Monsta")
    assert cartoon.genre == "animation"
    assert cartoon.is_animated and cartoon.is_entertainment

    standup = _profile(title="Zakir Khan Standup Comedy Special")
    assert standup.genre == "standup"
    assert standup.is_performance and standup.is_entertainment

    music = _profile(title="Official Music Video - New Song", uploader="Artist")
    assert music.genre == "music"

    gaming = _profile(title="Minecraft Gameplay Walkthrough Part 1")
    assert gaming.genre == "gaming"

    news = _profile(title="Breaking News: curfew imposed downtown")
    assert news.genre == "news" and news.is_news

    sports = _profile(title="IPL Match Highlights")
    assert sports.genre == "sports" and not sports.is_entertainment

    education = _profile(title="How to make a compiler - explained")
    assert education.genre == "education"

    podcast = _profile(title="Podcast Episode with a scientist")
    assert podcast.genre == "podcast"

    vlog = _profile(title="A day in my life vlog")
    assert vlog.genre == "vlog"

    tech = _profile(title="iPhone 17 unboxing and camera review")
    assert tech.genre == "tech"

    reaction = _profile(title="Reacting to the new trailer")
    assert reaction.genre == "reaction"

    diy = _profile(title="DIY handmade lamp")
    assert diy.genre == "diy"

    scam = _profile(title="Free Bitcoin crypto giveaway")
    assert scam.genre == "deception" and not scam.is_entertainment


def test_tech_news_review_classification_and_transcript_isolation():
    gyan = _profile(
        title="A Good Phone with One Big Mistake !",
        description="Nothing Phone (2a) Plus Review - A Good Phone with One Big Mistake ! Gyan Therapy review.",
        uploader="Gyan Therapy",
        transcript="some background music and song playing while testing the phone speakers",
    )
    assert gyan.genre == "tech"
    assert gyan.confidence >= 0.85

    gpu = _profile(
        title="RTX 5090 Benchmark & Durability Test",
        transcript="we are running heavy gameplay and stress tests",
    )
    assert gpu.genre == "tech"

    press = _profile(
        title="Breaking: Ministry of External Affairs press briefing on border agreement",
    )
    assert press.genre == "news" and press.is_news

    genre, is_satire = detect_content_genre(
        claim_text="The battery lasted 8 hours and charging was 50W",
        context="Title: A Good Phone with One Big Mistake !. Channel/uploader: Gyan Therapy. Description: Nothing Phone (2a) Plus Review",
        uploader="Gyan Therapy",
    )
    assert genre == "tech_review"
    assert is_satire is False


def test_plain_video_is_not_forced_into_a_genre():
    profile = _profile(title="Holiday clip from the beach")
    assert profile.genre == "other"
    assert not profile.is_entertainment


def test_detect_content_genre_reports_animation_and_standup():
    genre, is_satire = detect_content_genre(
        claim_text="",
        context="Title: BoBoiBoy Cartoon Episode 3",
        uploader="Monsta",
    )
    assert genre == "animation_entertainment"
    assert is_satire is True

    standup_genre, standup_is_satire = detect_content_genre(
        claim_text="",
        context="Title: Standup Comedy Special",
        uploader="Comedian",
    )
    assert standup_genre == "standup_entertainment"
    assert standup_is_satire is True


def test_animated_frames_do_not_become_diffusion_evidence():
    profile = _profile(title="Animated Cartoon Series", uploader="Monsta")
    score, forgery, mode, note = calibrate_visual_medium(
        profile,
        score=0.95,
        means={"heuristic_score": 0.07, "fft_anomaly": 0.0, "ela_score": 0.10},
        model_used=True,
    )
    assert score <= 0.30
    assert forgery == "Animated_Medium"
    assert mode == "heuristic"
    assert note and "still-image classifier" in note


def test_uncorroborated_still_image_model_is_capped_for_creative_formats():
    profile = _profile(title="Standup Comedy Special")
    score, forgery, mode, _ = calibrate_visual_medium(
        profile,
        score=0.90,
        means={"heuristic_score": 0.07, "fft_anomaly": 0.0, "ela_score": 0.10},
        model_used=True,
    )
    assert score <= 0.45
    assert forgery == "Inconclusive"
    assert mode == "hybrid_model"


def test_news_and_plain_footage_keep_visual_evidence():
    news = _profile(title="Breaking News report")
    score, forgery, mode, _ = calibrate_visual_medium(
        news,
        score=0.90,
        means={"heuristic_score": 0.07, "fft_anomaly": 0.0, "ela_score": 0.10},
        model_used=True,
    )
    assert score == 0.90
    assert forgery == "Diffusion_Generated"
    assert mode == "hybrid_model"


def test_band_limited_audio_is_not_vocoder_evidence():
    assert cutoff_is_probeable(16000) is False
    assert cutoff_is_probeable(22050) is False
    assert cutoff_is_probeable(44100) is True


def test_creative_splice_errors_are_capped_but_news_is_not():
    animation = _profile(title="Cartoon compilation")
    standup = _profile(title="Standup comedy set")
    news = _profile(title="Breaking news bulletin")
    assert cap_splice_for_profile(0.8, animation) == 0.30
    assert cap_splice_for_profile(0.8, standup) == 0.30
    assert cap_splice_for_profile(0.8, news) == 0.8


def test_refuted_claim_cannot_keep_high_credibility_confidence():
    result = post_process_verification(
        parsed={
            "veracity_label": "Refuted",
            "claim_confidence": 0.95,
            "reasoning_trace": "The claim does not match the record.",
            "retrieved_evidence": [],
        },
        claim_text="The budget was passed yesterday.",
        context="Title: Election results and budget session",
        upload_metadata={"uploader": "News Desk"},
        forensic_context="audio score 0.04",
        provider_name="test",
    )
    assert result["veracity_label"] == "Refuted"
    assert result["claim_confidence"] <= 0.35


def test_animated_refutation_is_reclassified_as_entertainment():
    result = post_process_verification(
        parsed={
            "veracity_label": "Refuted",
            "claim_confidence": 0.95,
            "reasoning_trace": "The event never happened.",
            "retrieved_evidence": [],
        },
        claim_text="Character performs a fictional skit.",
        context="Title: BoBoiBoy Cartoon Full Episode",
        upload_metadata={"uploader": "Monsta"},
        forensic_context="visual score 0.2",
        provider_name="test",
    )
    assert result["is_satire_or_entertainment"] is True
    assert result["content_type"] == "animation_entertainment"
    assert result["veracity_label"] == "Supported"
    assert result["claim_confidence"] >= 0.85


def _results(
    visual_score: float, audio_score: float, splice_score: float, claim_conf: float = 0.92
):
    return DetectorResults(
        claim=ClaimVerifierResult(
            claim_confidence=claim_conf,
            veracity_label="Supported",
            content_type="animation_entertainment",
            is_satire_or_entertainment=True,
            reasoning_trace="Authentic animation.",
        ),
        visual=VisualDetectorResult(
            visual_fake_score=visual_score,
            forgery_type="Inconclusive",
            manipulation_mask_paths=[],
            compression_rate=0.06,
        ),
        audio=AudioDetectorResult(
            audio_fake_score=audio_score,
            voice_clone_label=0,
            vocoder_type="Human_NaturalVocalTract",
        ),
        splice=SpliceDetectorResult(
            sync_error_rate=splice_score,
            sync_offset_ms=0,
            ssim_drop_flag=splice_score > 0.4,
            cut_timestamps_seconds=[1.0] if splice_score > 0.4 else [],
        ),
    )


def test_animation_weights_do_not_punish_stylised_frames():
    profile = _profile(title="Animated Cartoon Series")
    score, verdict, _ = WeightedRuleCombiner().combine(
        _results(visual_score=0.90, audio_score=0.04, splice_score=0.10), profile=profile
    )
    assert score >= 0.70
    assert verdict == CredibilityVerdict.CREDIBLE


def test_animation_weights_still_catch_synthetic_audio():
    profile = _profile(title="Animated Cartoon Series")
    score, verdict, _ = WeightedRuleCombiner().combine(
        _results(visual_score=0.20, audio_score=0.92, splice_score=0.10), profile=profile
    )
    assert verdict == CredibilityVerdict.HIGH_RISK_MANIPULATED
    assert score <= WeightedRuleCombiner.STRONG_SIGNAL_CEILING


def test_splice_detector_reports_unmeasured_signals():
    from credo.detectors.splice_detector import SpliceDetector

    class _Features(SimpleNamespace):
        sampling_fps = 2.0
        enhanced_frame_paths: list[str] = []
        conditioned_audio_path = ""
        full_transcript_text = ""

    detector = SpliceDetector()
    ingestion = SimpleNamespace(
        title="Cartoon episode",
        description="",
        uploader="Monsta",
        raw_metadata={},
    )
    result = detector.analyze(ingestion, _Features())
    assert result.sync_error_rate == 0.5
    assert result.sync_measurable is False
    assert result.cuts_measurable is False
    assert any("Cut detection skipped" in note for note in result.notes)
    assert any("A/V sync skipped" in note for note in result.notes)


def test_anime_format_terms_recognized_as_animation():
    profile = _profile(title="Anime Episode 139 | Khrome vs Burn")
    assert profile.genre == "animation"
    assert profile.is_animated is True
    assert profile.is_entertainment is True


def test_wikipedia_context_promotes_profile_to_animation():
    profile = _profile(
        title="Episode 139 Battle",
        reference_context="Beyblade X is a Japanese manga, anime and toyline based on Takara Tomy franchise.",
    )
    assert profile.genre == "animation"
    assert profile.confidence >= 0.90
    assert profile.is_animated is True


def test_rule_based_claim_verifier_returns_genre_content_type():
    from credo.detectors.llm_client import RuleBasedClaimVerifier

    verifier = RuleBasedClaimVerifier()
    res = verifier.verify_claim(
        claim_text="Khrome Ryugu vs Burn Fujiwara",
        context="Title: Beyblade X Episode 139. Channel: Migs Dc (format: Animation / Cartoon).",
        upload_metadata={"title": "Beyblade X Episode 139", "uploader": "Migs Dc"},
        forensic_context="",
    )
    assert res["content_type"] == "animation_entertainment"
    assert res["is_satire_or_entertainment"] is True

