"""Run retrieval metrics over a hand-labeled JSON Lines evaluation set."""

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

from evidence_assistant.db import SessionLocal, initialize_database
from evidence_assistant.llm import answer, judge_faithfulness
from evidence_assistant.services.retrieval import search_chunks


def load_queries(path: Path) -> list[dict]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for index, row in enumerate(rows, start=1):
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Evaluation row {index} must include a question.")
        if not isinstance(row.get("relevant_filenames"), list):
            raise ValueError(f"Evaluation row {index} must include relevant_filenames as a list.")
    return rows


async def run(path: Path, top_k: int, with_generation: bool) -> dict:
    initialize_database()
    rows = load_queries(path)
    hits, reciprocal_ranks, latencies, faithfulness, costs = [], [], [], [], []
    with SessionLocal() as session:
        for row in rows:
            started = time.perf_counter()
            results = search_chunks(session, "default", row["question"], top_k)
            latencies.append((time.perf_counter() - started) * 1000)
            relevant = set(row["relevant_filenames"])
            ranks = [rank for rank, item in enumerate(results, 1) if item.filename in relevant]
            hits.append(float(bool(ranks)))
            reciprocal_ranks.append(1.0 / min(ranks) if ranks else 0.0)
            if with_generation:
                generated, cost = await answer(row["question"], results)
                faithfulness.append(await judge_faithfulness(generated, results))
                if cost is not None:
                    costs.append(cost)

    ordered_latencies = sorted(latencies)
    output = {
        "examples": len(rows),
        f"hit@{top_k}": round(statistics.mean(hits), 4) if hits else 0.0,
        "mrr": round(statistics.mean(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
        "retrieval_latency_ms_median": round(statistics.median(latencies), 2) if latencies else 0.0,
        "retrieval_latency_ms_p95": round(
            ordered_latencies[math.ceil(len(ordered_latencies) * 0.95) - 1],
            2,
        )
        if ordered_latencies
        else 0.0,
    }
    if with_generation:
        output["model_judged_faithfulness_mean"] = (
            round(statistics.mean(faithfulness), 4) if faithfulness else 0.0
        )
        output["estimated_generation_cost_usd_total"] = round(sum(costs), 8) if costs else None
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Generate answers and score faithfulness with a model judge.",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    print(json.dumps(asyncio.run(run(args.dataset, args.top_k, args.with_generation)), indent=2))


if __name__ == "__main__":
    main()
