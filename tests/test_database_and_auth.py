"""Unit tests for Database persistence, JWT Authentication, and Storage Adapter."""

from credo.api.auth import (
    AuthenticatedUser,
    create_jwt_token,
    generate_api_key,
    verify_jwt_token,
)
from credo.api.database import DatabaseManager
from credo.ingestion.storage_adapter import ObjectStorageAdapter


def test_database_manager_crud(tmp_path):
    db_file = tmp_path / "test_credo.db"
    db = DatabaseManager(str(db_file))

    db.upsert_job(
        job_id="job_test_01",
        source_url="https://youtube.com/watch?v=123",
        status="running",
        progress_level=1,
        progress_stage="preprocessing",
        progress_percent=25,
    )
    job = db.get_job("job_test_01")
    assert job is not None
    assert job["status"] == "running"
    assert job["progress_percent"] == 25

    card_dict = {
        "video_id": "vid_test_01",
        "source_url": "https://youtube.com/watch?v=123",
        "credibility_score": 0.82,
        "verdict": "credible",
        "manipulation_class": "Authentic",
        "confidence_level": 0.90,
    }
    db.save_scorecard(card_dict)
    loaded_card = db.get_scorecard("vid_test_01")
    assert loaded_card is not None
    assert loaded_card["credibility_score"] == 0.82
    assert loaded_card["manipulation_class"] == "Authentic"

    db.record_audit(actor="test_user", action="scan_started", details="vid_test_01")
    audits = db.list_audits()
    assert len(audits) >= 1
    assert audits[0]["action"] == "scan_started"


def test_jwt_token_lifecycle():
    payload = {"sub": "analyst_alice", "role": "analyst"}
    token = create_jwt_token(payload, expires_in=3600)
    assert isinstance(token, str)
    assert len(token.split(".")) == 3

    verified = verify_jwt_token(token)
    assert verified is not None
    assert verified["sub"] == "analyst_alice"
    assert verified["role"] == "analyst"


def test_jwt_tampered_token_rejected():
    token = create_jwt_token({"sub": "admin_bob", "role": "admin"})
    parts = token.split(".")
    tampered_payload = parts[1] + "extra"
    tampered_token = f"{parts[0]}.{tampered_payload}.{parts[2]}"
    assert verify_jwt_token(tampered_token) is None


def test_jwt_expired_token_rejected():
    token = create_jwt_token({"sub": "user_expired", "role": "viewer"}, expires_in=-10)
    assert verify_jwt_token(token) is None


def test_authenticated_user_role_hierarchy():
    admin = AuthenticatedUser(username="admin", role="admin")
    analyst = AuthenticatedUser(username="analyst", role="analyst")
    viewer = AuthenticatedUser(username="viewer", role="viewer")

    assert admin.has_role("admin") is True
    assert admin.has_role("analyst") is True
    assert admin.has_role("viewer") is True

    assert analyst.has_role("admin") is False
    assert analyst.has_role("analyst") is True
    assert analyst.has_role("viewer") is True

    assert viewer.has_role("admin") is False
    assert viewer.has_role("analyst") is False
    assert viewer.has_role("viewer") is True


def test_api_key_generation():
    key = generate_api_key(prefix="crd_test_")
    assert key.startswith("crd_test_")
    assert len(key) > 30


def test_storage_adapter_graceful_fallback(tmp_path):
    adapter = ObjectStorageAdapter(bucket_name="nonexistent-test-bucket")
    test_file = tmp_path / "sample.txt"
    test_file.write_text("sample content")

    uploaded = adapter.upload_file(test_file, "sample.txt")
    assert isinstance(uploaded, bool)
