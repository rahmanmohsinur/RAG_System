# File: tests/test_prompt_builder.py

from rag_system.modules.prompt_augmentation import (
    generate_final_prompt
)


def mock_retriever(query, top_k):

    return [
        {
            "title": "University information",
            "content": "The course duration is one year."
        }
    ]


def mock_formatter(documents):

    return documents[0]["content"]


def test_prompt_without_rag():

    query = "What is the course duration?"

    result = generate_final_prompt(
        query=query,
        use_rag=False
    )

    assert result == query


def test_prompt_with_rag():

    result = generate_final_prompt(
        query="What is the course duration?",
        use_rag=True,
        retrieval_func=mock_retriever,
        formatting_func=mock_formatter
    )

    assert "The course duration is one year." in result


def test_custom_prompt():

    result = generate_final_prompt(
        query="What is the course duration?",
        prompt="Question: {query}\nContext: {documents}",
        retrieval_func=mock_retriever,
        formatting_func=mock_formatter
    )

    assert result.startswith("Question:")

    assert "Context:" in result