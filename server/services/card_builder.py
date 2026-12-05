"""Observational rendering for the synthetic prototype.

Historical actions remain records, not automatic intervention recommendations.
"""

from typing import Any


def derive_dyadic_suggestions(
    retrieved_candidates: list[dict[str, Any]],
    distress_triggered: bool,
    is_acceptable: bool,
) -> dict[str, Any]:
    """Keep legacy response shape without ranking or recommending interventions."""
    if not is_acceptable:
        rationale = "Signal quality insufficient for behavioral matching."
    elif distress_triggered:
        rationale = "Configured signal deviation; direct observation takes priority."
    elif not retrieved_candidates:
        rationale = "No historical confirmed precedents found in memory."
    else:
        rationale = "Historical actions are observations, not evidence of treatment benefit."
    return {
        "suggested_actions": ["open_observation"],
        "supporting_episode_ids": [],
        "rationale": rationale,
    }


def synthesize_parent_view_text(
    mean_f0: float,
    mean_rhythm: float,
    antecedent_id: str,
    top_action: str,  # noqa: ARG001 - retained for legacy callers
    distress_triggered: bool,
    is_acceptable: bool,
) -> str:
    """Render observed measurements only, without medical or intent inference."""
    if not is_acceptable:
        return (
            "Sensory signal quality was lower than standard (audio/video gate breach). "
            "Direct observation remains important; the system cannot assess distress."
        )
    if distress_triggered:
        return (
            "A configured signal deviation was detected. This experimental signal monitor "
            "cannot assess or exclude pain, illness, or distress."
        )
    return (
        f"Observed vocal pitch ({mean_f0:.0f} Hz) and motion rhythm ({mean_rhythm:.1f} Hz) "
        f"with reported context {antecedent_id}. "
        "The meaning is not established; historical actions are not recommendations."
    )
