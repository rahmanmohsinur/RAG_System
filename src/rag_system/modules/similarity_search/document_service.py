# File: src/rag_system/modules/similarity_search/document_service.py

from rag_system.modules.similarity_search.data_loader import (
    load_news_data
)

from rag_system.modules.similarity_search.retriever import (
    retrieve
)


def get_relevant_data(
    query: str,
    top_k: int = 5
) -> list[dict]:
    """
    Retrieves the top-k relevant documents using
    semantic similarity search.
    """

    news_data = load_news_data()

    relevant_indices = retrieve(
        query=query,
        top_k=top_k
    )

    return [
        news_data[int(index)]
        for index in relevant_indices
    ]


def format_relevant_data(
    relevant_data: list[dict]
) -> str:
    """
    Formats retrieved documents into textual context
    suitable for LLM prompt augmentation.
    """

    formatted_documents = []

    for index, document in enumerate(
        relevant_data,
        start=1
    ):

        document_content = "\n".join(
            f"{key}: {value}"
            for key, value in document.items()
            if value is not None
        )

        formatted_documents.append(
            f"Document {index}:\n{document_content}"
        )

    return "\n\n".join(formatted_documents)