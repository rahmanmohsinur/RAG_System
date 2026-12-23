# File: src/rag_system/core/ai_client.py

from functools import lru_cache
from openai import OpenAI

from rag_system.core.settings import settings


@lru_cache(maxsize=1)
def get_client() -> OpenAI:

    if not settings.TOGETHER_API_KEY:
        raise ValueError("TOGETHER_API_KEY is missing.")

    return OpenAI(
        api_key=settings.TOGETHER_API_KEY,
        base_url=settings.TOGETHER_BASE_URL
    )


"""
This connection can be used from any module or notebook:

from rag_system.core.ai_client import get_client

client = get_client()

"""