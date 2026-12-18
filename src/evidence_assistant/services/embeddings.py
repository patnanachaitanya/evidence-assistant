from functools import lru_cache

from evidence_assistant.settings import get_settings


@lru_cache(maxsize=1)
def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    result = vectors.tolist()
    expected = get_settings().embedding_dimension
    if any(len(vector) != expected for vector in result):
        raise ValueError(
            f"Embedding model dimension does not match EMBEDDING_DIMENSION={expected}."
        )
    return result


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
