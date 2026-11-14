import pytest
from fastapi.testclient import TestClient

from credo.api.app import app
from credo.system.updates import check_dependencies, DEPENDENCY_CATALOG


@pytest.fixture
def client():
    return TestClient(app)


def test_dependency_catalog_structure():
    assert len(DEPENDENCY_CATALOG) >= 10
    required_keys = {"id", "name", "category", "origin", "description", "importance"}
    for item in DEPENDENCY_CATALOG:
        assert required_keys.issubset(item.keys())
        assert item["id"]
        assert item["name"]


def test_check_dependencies_direct():
    result = check_dependencies(force_refresh=False)
    assert result["status"] == "ok"
    assert "last_checked" in result
    assert "summary" in result
    summary = result["summary"]
    assert summary["total"] >= 10
    assert summary["up_to_date"] >= 0
    assert len(result["items"]) == summary["total"]

    # Verify every item has required evaluation keys
    for it in result["items"]:
        assert "id" in it
        assert "installed_version" in it
        assert "latest_version" in it
        assert it["status"] in (
            "up_to_date",
            "update_available",
            "missing",
            "queued",
            "downloading",
            "installing",
            "failed",
        )


def test_get_system_updates_endpoint(client):
    resp = client.get("/api/v1/system/updates")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "summary" in data
    assert isinstance(data["items"], list)


def test_check_system_updates_endpoint(client):
    resp = client.post("/api/v1/system/updates/check")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "items" in data


def test_apply_system_update_invalid(client):
    resp = client.post("/api/v1/system/updates/apply", json={"id": "non_existent_dependency_xyz"})
    assert resp.status_code == 404


def test_apply_system_update_tasks_endpoint(client):
    resp = client.get("/api/v1/system/updates/tasks")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "tasks" in data
