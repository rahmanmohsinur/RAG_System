# File: src/rag_system/modules/similarity_search/retriever.py

import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from rag_system.modules.similarity_search.data_loader import (
    load_embeddings,
    load_news_data
)

from rag_system.modules.similarity_search.embedding_service import (
    generate_embedding
)


# this function retrieves the indices of the top_k most similar news articles to a given query based on cosine similarity of embeddings
def retrieve(
    query: str,
    top_k: int = 5
) -> np.ndarray:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    embeddings = load_embeddings()

    news_data = load_news_data()

    query_embedding = generate_embedding(query)

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional array."
        )

    if len(embeddings) != len(news_data):
        raise ValueError(
            "Dataset and embedding counts do not match."
        )

    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            "Embedding dimensions do not match."
        )

    # Compute cosine similarity between the query embedding and the dataset embeddings
    similarity_scores = cosine_similarity(
        query_embedding.reshape(1, -1),
        embeddings
    )[0]
    
    # Sort the similarity scores in descending order and get the indices of the top_k most similar articles
    similarity_indices = np.argsort(
        -similarity_scores
    )

    top_k_indices = similarity_indices[:top_k]

    return top_k_indices