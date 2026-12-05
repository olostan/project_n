"""Quarantine legacy evaluation: stored embeddings cannot validate a candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from storage.db_schema import init_db
from storage.episode_repo import EpisodeRepository

MIN_CONFIRMED_EPISODES = 10


def evaluate_checkpoint(
    checkpoint_path: str,
    db_conn: sqlite3.Connection,
    dataset_version: str = "ds_v1.0",
    b3_mrr: float | None = None,
) -> dict[str, Any]:
    """Record an explicitly pending result; do not invent candidate metrics.

    The current database does not preserve actual candidate input tensors and
    immutable split manifests. No candidate can be evaluated from cached vectors.
    The compatibility baseline argument cannot authorize a pass.
    """
    path = Path(checkpoint_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint_id = f"ckpt_{digest[:8]}"
    episodes = EpisodeRepository(db=db_conn).list_episodes(limit=500)
    confirmed = sum(ep.get("outcome_state") is not None for ep in episodes)
    reason = (
        "Evaluation pending: insufficient confirmed episodes; "
        if confirmed < MIN_CONFIRMED_EPISODES
        else "Evaluation pending: "
    )
    reason += "V2 candidate re-encoding, chronological manifests and bundle evaluation required."
    report: dict[str, Any] = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": digest,
        "evaluation_status": "pending",
        "retrieval_mrr": None,
        "precision_at_3": None,
        "holdout_coverage": None,
        "ece_score": None,
        "distress_misses": None,
        "distress_cases_evaluated": 0,
        "b3_baseline_mrr": None,
        "legacy_baseline_ignored": b3_mrr is not None,
        "notes": reason,
    }
    # Legacy NOT NULL metric columns require numeric placeholders; pending
    # status is authoritative. Never expose these as measured results.
    with db_conn:
        db_conn.execute(
            """
            INSERT INTO model_checkpoints (
                id, checkpoint_path, extractor_version, schema_version, dataset_version,
                retrieval_mrr, holdout_coverage, evaluation_status, notes
            ) VALUES (?, ?, 'legacy', '1.0', ?, 0, 0, 'pending', ?)
            ON CONFLICT(id) DO UPDATE SET
                checkpoint_path = excluded.checkpoint_path,
                dataset_version = excluded.dataset_version,
                validation_manifest_hash = NULL,
                retrieval_mrr = 0,
                holdout_coverage = 0,
                ece_score = NULL,
                evaluation_status = 'pending',
                distress_cases_evaluated = 0,
                zero_distress_misses = NULL,
                validation_timestamp = NULL,
                validation_report_hash = NULL,
                caregiver_utility_score = NULL,
                is_production = 0,
                promoted_at = NULL,
                notes = excluded.notes
            """,
            (checkpoint_id, checkpoint_path, dataset_version, reason),
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Register an unevaluated legacy checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--db_path", default="project_n.db")
    parser.add_argument("--output")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    conn = init_db(args.db_path)
    try:
        report = evaluate_checkpoint(args.checkpoint, conn)
    finally:
        conn.close()
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    if args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
