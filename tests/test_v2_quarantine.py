"""Regression tests for the V2 research reset's fail-closed boundaries."""

import pytest
from fastapi.testclient import TestClient

from server.main import app


def test_demo_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROJECT_N_SYNTHETIC_ONLY", raising=False)
    client = TestClient(app)
    assert client.get("/api/v1/health").status_code == 503
    assert client.post("/api/v1/auth/local-token").status_code == 503
    assert client.post("/api/v1/clips/upload/init", json={}).status_code == 503


def test_legacy_activation_is_quarantined() -> None:
    client = TestClient(app)
    response = client.post("/api/v1/models/promote", json={"candidate_id": "legacy"})
    assert response.status_code == 409
    assert client.post("/api/v1/models/rollback").status_code == 409
