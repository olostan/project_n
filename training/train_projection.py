"""
Project N: Apple MLX Metric Projection Head Training Pipeline.
Trains the 128-dimensional metric projection head using triplet margin loss,
gradient clipping, forward-chaining splits, and registers checkpoint metadata.
"""

import sqlite3
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import numpy as np

from models.contracts import ACOUSTIC_LATENT_D, KINEMATIC_LATENT_D
from models.projection import MetricProjectionHead


def triplet_margin_loss(
    anchor: mx.array, positive: mx.array, negative: mx.array, margin: float = 0.2
) -> mx.array:
    """Computes cosine/L2 triplet margin loss: max(0, ||a - p||_2 - ||a - n||_2 + margin)."""
    d_pos = mx.sqrt(mx.sum(mx.square(anchor - positive), axis=-1) + 1e-8)
    d_neg = mx.sqrt(mx.sum(mx.square(anchor - negative), axis=-1) + 1e-8)
    loss = mx.maximum(0.0, d_pos - d_neg + margin)
    return mx.mean(loss)


def clip_gradients_l2(grads: Any, max_norm: float = 1.0) -> Any:
    """Clips gradients by global L2 norm: ||g||_2 <= max_norm."""

    def _collect_norms(g: Any) -> list[mx.array]:
        norms: list[mx.array] = []
        if isinstance(g, dict):
            for v in g.values():
                norms.extend(_collect_norms(v))
        elif isinstance(g, list):
            for v in g:
                norms.extend(_collect_norms(v))
        elif isinstance(g, mx.array):
            norms.append(mx.sum(mx.square(g)))
        return norms

    sq_norms = _collect_norms(grads)
    if not sq_norms:
        return grads
    total_norm = mx.sqrt(mx.sum(mx.stack(sq_norms)) + 1e-8)
    scale = mx.minimum(1.0, max_norm / total_norm)

    def _apply_scale(g: Any) -> Any:
        if isinstance(g, dict):
            return {k: _apply_scale(v) for k, v in g.items()}
        elif isinstance(g, list):
            return [_apply_scale(v) for v in g]
        elif isinstance(g, mx.array):
            return g * scale
        return g

    return _apply_scale(grads)


def train_projection_head(
    model: MetricProjectionHead,
    train_batches: list[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]],
    epochs: int = 5,
    lr: float = 1e-4,
    seed: int = 42,
) -> list[float]:
    """
    Trains projection head on triplet batches with gradient clipping.
    Each batch: (a_audio, a_kin, p_audio, p_kin, n_audio, n_kin).
    """
    mx.random.seed(seed)
    optimizer = opt.AdamW(learning_rate=lr, weight_decay=1e-2)

    def loss_fn(
        m: MetricProjectionHead,
        a_a: mx.array,
        a_k: mx.array,
        p_a: mx.array,
        p_k: mx.array,
        n_a: mx.array,
        n_k: mx.array,
    ) -> mx.array:
        z_a = m(a_a, a_k)
        z_p = m(p_a, p_k)
        z_n = m(n_a, n_k)
        return triplet_margin_loss(z_a, z_p, z_n, margin=0.2)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    loss_history: list[float] = []

    for _ in range(epochs):
        epoch_losses: list[float] = []
        for batch in train_batches:
            a_a, a_k, p_a, p_k, n_a, n_k = batch
            loss, grads = loss_and_grad_fn(model, a_a, a_k, p_a, p_k, n_a, n_k)
            grads = clip_gradients_l2(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters())
            epoch_losses.append(float(loss.item()))
        if epoch_losses:
            loss_history.append(float(np.mean(epoch_losses)))

    return loss_history


def save_and_register_checkpoint(
    model: MetricProjectionHead,
    output_dir: Path,
    db_conn: sqlite3.Connection,
    dataset_version: str,
    validation_manifest_hash: str,
    retrieval_mrr: float = 0.0,
    holdout_coverage: float = 0.0,
    ece_score: float | None = None,
    evaluation_status: str = "pending",
    tau_abstain: float = 0.35,
    extractor_version: str = "git_v1.0.0",
    schema_version: str = "1.0.0",
    notes: str = "Pending evaluation by evaluate_candidate.py",
) -> str:
    """Saves checkpoint weights and registers entry in model_checkpoints table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_ckpt = output_dir / "temp_eval.safetensors"
    ckpt_hash = model.save_checkpoint(str(temp_ckpt))
    ckpt_id = f"ckpt_{ckpt_hash[:8]}"

    final_path = output_dir / f"{ckpt_id}.safetensors"
    if temp_ckpt.exists():
        temp_ckpt.rename(final_path)

    sql = """
    INSERT OR REPLACE INTO model_checkpoints (
        id, checkpoint_path, extractor_version, schema_version, dataset_version,
        validation_manifest_hash, retrieval_mrr, holdout_coverage, ece_score,
        evaluation_status, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    full_notes = f"{notes} (tau_abstain={tau_abstain})" if "tau_abstain" not in notes else notes
    with db_conn:
        db_conn.execute(
            sql,
            (
                ckpt_id,
                str(final_path),
                extractor_version,
                schema_version,
                dataset_version,
                validation_manifest_hash,
                retrieval_mrr,
                holdout_coverage,
                ece_score,
                evaluation_status,
                full_notes,
            ),
        )

    return ckpt_id


def build_synthetic_triplets(
    batch_size: int = 4, seq_len: int = 5
) -> list[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]]:
    """Builds synthetic feature triplets for testing and verification."""
    from tests.fixtures.synthetic_episodes import generate_mock_feature_triplets

    return generate_mock_feature_triplets(
        batch_size=batch_size, t_a=seq_len, t_k=seq_len, num_batches=3
    )


def main() -> None:
    """Legacy real-data training is disabled; synthetic unit tests remain supported."""
    raise SystemExit(
        "Legacy training disabled: V2 requires actual persisted source features, "
        "immutable chronological manifests, and candidate bundle evaluation."
    )


if __name__ == "__main__":
    main()
