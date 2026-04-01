from functools import lru_cache
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore


_VECTORIZER: Optional[TfidfVectorizer] = None


@lru_cache(maxsize=1)
def _get_local_model():
    if SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def _get_vectorizer() -> TfidfVectorizer:
    global _VECTORIZER
    if _VECTORIZER is None:
        _VECTORIZER = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=4096,
        )
    return _VECTORIZER


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Turn a list of texts into a 2D numpy array of embeddings.

    Priority:
    1. Local SentenceTransformer model (all-MiniLM-L6-v2).
    2. TF-IDF vectorizer as a final fallback.
    """
    # 1. Try local sentence-transformers model
    model = _get_local_model()
    if model is not None:
        try:
            vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return np.array(vectors, dtype=float)
        except Exception:
            pass

    # 2. Fallback: TF-IDF
    vec = _get_vectorizer()
    if not hasattr(vec, "vocabulary_"):
        matrix = vec.fit_transform(texts)
    else:
        matrix = vec.transform(texts)
    return matrix.astype(float).toarray()


def semantic_search(
    query: str,
    corpus_texts: List[str],
    corpus_embeddings: np.ndarray,
    top_k: int = 10,
) -> List[int]:
    """
    Return indices of the top_k most similar items in corpus for the given query.
    """
    if not len(corpus_texts):
        return []

    query_vec = embed_texts([query])
    sims = cosine_similarity(query_vec, corpus_embeddings)[0]
    ranked_indices = np.argsort(-sims)
    return ranked_indices[:top_k].tolist()

