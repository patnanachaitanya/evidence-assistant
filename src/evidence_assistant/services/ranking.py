from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[tuple[T, str, float]]], constant: int = 60
) -> list[tuple[T, str, float]]:
    """Fuse ranked lists using stable IDs and the reciprocal rank formula."""
    combined: dict[str, T] = {}
    scores: dict[str, float] = {}
    for rows in result_lists:
        for rank, (item, stable_id, _raw_score) in enumerate(rows, start=1):
            combined[stable_id] = item
            scores[stable_id] = scores.get(stable_id, 0.0) + 1.0 / (constant + rank)
    return [
        (item, stable_id, scores[stable_id])
        for stable_id, item in sorted(
            combined.items(), key=lambda pair: scores[pair[0]], reverse=True
        )
    ]
