# File: src/rag_system/modules/llm_basics/utils.py

from rag_system.core.ai_client import get_client
from rag_system.core.settings import settings


def generate_with_single_input(
    prompt: str,
    model=None,
    temperature=0.2,
    max_tokens=1024
):

    client = get_client()

    response = client.chat.completions.create(
        model=model or settings.TOGETHER_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )

    return response.choices[0].message.content


def generate_with_multiple_input(
    messages,
    model=None,
    temperature=0.2,
    max_tokens=1024
):

    client = get_client()

    response = client.chat.completions.create(
        model=model or settings.TOGETHER_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )

    message = response.choices[0].message

    return {
        "role": message.role,
        "content": message.content
    }