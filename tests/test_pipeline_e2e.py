"""End-to-End integration test for the Credo verification pipeline."""

from credo.orchestrator import CredoPipeline
from credo.schemas import CredibilityVerdict


def test_pipeline_e2e(tmp_path):
    lake_dir = tmp_path / "lake"
    reports_dir = tmp_path / "reports"

    pipeline = CredoPipeline(content_lake_dir=str(lake_dir), reports_dir=str(reports_dir))

    url = "https://www.youtube.com/shorts/test_delhi_protest_video"
    card = pipeline.analyze(url)

    # Validate output
    assert card.video_id.startswith("vid_")
    assert 0.0 <= card.credibility_score <= 1.0
    assert card.verdict in [
        CredibilityVerdict.CREDIBLE,
        CredibilityVerdict.SUSPICIOUS,
        CredibilityVerdict.HIGH_RISK_MANIPULATED,
    ]
    assert len(card.evidence_trail) > 0
    assert "visual_detector" in card.detector_breakdown

    # Validate reports written to disk
    json_report = reports_dir / f"report_{card.video_id}.json"
    md_report = reports_dir / f"report_{card.video_id}.md"

    assert json_report.exists()
    assert md_report.exists()

    with open(md_report, "r", encoding="utf-8") as f:
        content = f.read()
        assert "Credo Forensic Audit Report" in content
        assert "Multimodal Explainability" in content
