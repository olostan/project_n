"""Regression tests for the V2 research reset's fail-closed boundaries."""

import pytest
from fastapi.testclient import TestClient

from server.deps import get_db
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


def test_legacy_pass_flags_are_not_exposed_as_evidence() -> None:
    db = get_db()
    with db:
        db.execute(
            """
            INSERT INTO model_checkpoints (
                id, checkpoint_path, extractor_version, schema_version, dataset_version,
                retrieval_mrr, holdout_coverage, evaluation_status, is_production
            ) VALUES ('legacy_test', 'fake', 'v1', '1', 'ds', 0.99, 0.90, 'passed', 1)
            """
        )
    try:
        response = TestClient(app).get("/api/v1/models/checkpoints")
        assert response.status_code == 200
        payload = response.json()
        assert payload["activation_enabled"] is False
        checkpoint = next(row for row in payload["checkpoints"] if row["id"] == "legacy_test")
        assert checkpoint["evaluation_status"] == "pending"
        assert checkpoint["is_production"] == 0
        assert checkpoint["retrieval_mrr"] is None
        assert checkpoint["zero_distress_misses"] is None
    finally:
        with db:
            db.execute("DELETE FROM model_checkpoints WHERE id = 'legacy_test'")
