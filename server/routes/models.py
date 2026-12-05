"""Legacy checkpoint registry; activation disabled pending V2 validation."""

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from server.deps import get_db

router = APIRouter(prefix="/api/v1/models", tags=["models"])


class PromoteRequest(BaseModel):
    candidate_id: str


@router.get("/checkpoints")
def list_checkpoints(
    db: sqlite3.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Return the historical registry; flags are not valid activation evidence."""
    cursor = db.execute("SELECT * FROM model_checkpoints ORDER BY ROWID DESC")
    checkpoints = [
        {
            **dict(row),
            "legacy_evaluation_status": row["evaluation_status"],
            "evaluation_status": "pending",
            "is_production": 0,
            "activation_eligible": False,
            "retrieval_mrr": None,
            "holdout_coverage": None,
            "ece_score": None,
            "distress_cases_evaluated": 0,
            "zero_distress_misses": None,
        }
        for row in cursor.fetchall()
    ]
    return {"checkpoints": checkpoints, "total": len(checkpoints), "activation_enabled": False}


@router.post("/promote")
def promote_checkpoint(_req: PromoteRequest) -> None:
    """Reject all legacy promotions, including previously marked passed."""
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Model activation disabled pending V2 candidate-bundle validation.",
    )


@router.post("/rollback")
def rollback_checkpoint() -> None:
    """No legacy checkpoint is an accepted rollback target."""
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="No V2 validated model bundle available for rollback.",
    )
