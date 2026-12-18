import json
import math

import redis

from evidence_assistant.services.embeddings import embed_query
from evidence_assistant.settings import get_settings


class SemanticCache:
    def __init__(self) -> None:
        self.client = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
        self.settings = get_settings()

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    def get(
        self, workspace_id: str, question: str, query_vector: list[float] | None = None
    ) -> dict | None:
        key = f"semantic-cache:v1:{workspace_id}"
        query_vector = query_vector or embed_query(question)
        for raw in self.client.lrange(key, 0, 127):
            entry = json.loads(raw)
            if (
                self._cosine(query_vector, entry["embedding"])
                >= self.settings.semantic_cache_threshold
            ):
                return entry["response"]
        return None

    def put(
        self,
        workspace_id: str,
        question: str,
        response: dict,
        query_vector: list[float] | None = None,
    ) -> None:
        key = f"semantic-cache:v1:{workspace_id}"
        entry = {
            "question": question,
            "embedding": query_vector or embed_query(question),
            "response": response,
        }
        pipe = self.client.pipeline()
        pipe.lpush(key, json.dumps(entry))
        pipe.ltrim(key, 0, 127)
        pipe.expire(key, self.settings.semantic_cache_ttl_seconds)
        pipe.execute()
