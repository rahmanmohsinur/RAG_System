# File: src/rag_system/modules/similarity_search/embedding_service.py

from functools import lru_cache

import numpy as np

from sentence_transformers import SentenceTransformer

from rag_system.core.settings import settings


# this function returns a cached instance of the SentenceTransformer model for generating embeddings
@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:

    settings.MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return SentenceTransformer(
        settings.EMBEDDING_MODEL,
        cache_folder=str(settings.MODEL_DIR)
    )


def generate_embedding(
    text: str
) -> np.ndarray:

    model = get_embedding_model()

    return model.encode(
        text,
        convert_to_numpy=True
    )


def generate_embeddings(
    texts: list[str],
    batch_size: int = 32
) -> np.ndarray:

    model = get_embedding_model()

    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )