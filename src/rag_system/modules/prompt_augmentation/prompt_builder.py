# File: src/rag_system/modules/prompt_augmentation/prompt_builder.py


from collections.abc import Callable

from rag_system.modules.similarity_search.document_service import (
    get_relevant_data,
    format_relevant_data
)


DEFAULT_RAG_PROMPT = """
Answer the user query using the relevant information provided.

Use the retrieved documents as supporting evidence.
If additional knowledge is used, distinguish it clearly
from information supported by the retrieved documents.

Do not invent facts or sources.
If the available information is insufficient, state this clearly.

User query:
{query}

Retrieved documents:
{documents}

Answer:
""".strip()


NEWS_RAG_PROMPT = """
Answer the user query below.

Additional information from 2024 news articles is provided.
Use this information alongside your existing knowledge.

Distinguish information supported by the news articles
from information based on your general knowledge.

User query:
{query}

2024 News:
{documents}

Answer:
""".strip()


def generate_final_prompt(
    query: str,
    top_k: int = 5,
    use_rag: bool = True,
    prompt: str | None = None,
    retrieval_func: Callable = get_relevant_data,
    formatting_func: Callable = format_relevant_data
) -> str:
    """
    Constructs an LLM prompt with or without
    retrieval-augmented generation.

    Custom retrieval and formatting functions can be
    injected to support different retrieval strategies.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 1: Return the query when RAG is disabled
    if not use_rag:
        return query

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Step 2: Retrieve relevant documents
    relevant_data = retrieval_func(
        query=query,
        top_k=top_k
    )

    # Step 3: Format retrieved documents
    formatted_documents = formatting_func(
        relevant_data
    )

    # Step 4: Select the prompt template
    prompt_template = (
        prompt if prompt is not None
        else DEFAULT_RAG_PROMPT
    )

    # Step 5: Construct the final prompt
    final_prompt = prompt_template.format(
        query=query,
        documents=formatted_documents
    )

    return final_prompt