# File: src/rag_system/core/ai_client.py

from functools import lru_cache

from openai import OpenAI

from rag_system.core.settings import settings


@lru_cache(maxsize=4)
def get_client(
    provider: str | None = None
) -> OpenAI:

    provider = (
        provider or settings.LLM_PROVIDER
    ).lower()

    if provider == "gemini":

        if not settings.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is missing inside of your .env file."
            )

        return OpenAI(
            api_key=settings.GEMINI_API_KEY,
            base_url=settings.GEMINI_BASE_URL
        )

    elif provider == "together":

        if not settings.TOGETHER_API_KEY:
            raise ValueError(
                "TOGETHER_API_KEY is missing inside of your .env file."
            )

        return OpenAI(
            api_key=settings.TOGETHER_API_KEY,
            base_url=settings.TOGETHER_BASE_URL
        )

    else:

        raise ValueError(
            f"Unsupported LLM provider: {provider}"
        )


def get_model(
    provider: str | None = None
) -> str:

    provider = (
        provider or settings.LLM_PROVIDER
    ).lower()

    if provider == "gemini":
        return settings.GEMINI_MODEL

    elif provider == "together":
        return settings.TOGETHER_MODEL

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )



"""
This connection can be used from any module or notebook:

from rag_system.core.ai_client import get_client

client = get_client()

"""