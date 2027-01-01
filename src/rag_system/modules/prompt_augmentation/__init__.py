# File: src/rag_system/modules/prompt_augmentation/__init__.py


from .prompt_builder import (
    generate_final_prompt,
    DEFAULT_RAG_PROMPT,
    NEWS_RAG_PROMPT
)

__all__ = [
    "generate_final_prompt",
    "DEFAULT_RAG_PROMPT",
    "NEWS_RAG_PROMPT"
]