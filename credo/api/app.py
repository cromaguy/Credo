"""FastAPI REST application for asynchronous and synchronous video verification."""

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, HttpUrl

from credo import __version__
from credo.orchestrator import CredoPipeline
from credo.schemas import TrustScoreCard

app = FastAPI(
    title="Credo Multimodal Verification API",
    description="Automated social media video credibility and forensic analysis API.",
    version=__version__,
)

pipeline = CredoPipeline()


class VerificationRequest(BaseModel):
    source_url: str
    callback_url: HttpUrl | None = None


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Service health inspection."""
    return {"status": "ok", "service": "credo-api", "version": __version__}


@app.post("/api/v1/analyze", response_model=TrustScoreCard, status_code=status.HTTP_200_OK)
def analyze_video(request: VerificationRequest):
    """Executes full Levels 0-3 forensics pipeline on submitted video URL."""
    try:
        scorecard = pipeline.analyze(request.source_url)
        return scorecard
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Verification failed: {e!s}"
        )
