# FILE: src/rag_system/modules/evaluation/model_comparison.py

from pathlib import Path
from datetime import datetime, timezone

from rag_system.core.settings import settings
import time

import pandas as pd

from collections.abc import Callable

from rag_system.core.ai_client import get_model

from rag_system.modules.common.utils import (
    generate_with_single_input
)

from rag_system.modules.prompt_augmentation.prompt_builder import (
    generate_final_prompt
)

from rag_system.modules.similarity_search.document_service import (
    get_relevant_data,
    format_relevant_data
)

# Compare performance of LLM providers and models
def compare_models(
    query: str,
    providers: list[str] | None = None,
    models: dict[str, str] | None = None,
    top_k: int = 5,
    use_rag: bool = True,
    prompt: str | None = None,
    temperature: float | None = 0.2,
    top_p: float | None = 0.9,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    retrieval_func: Callable = get_relevant_data,
    formatting_func: Callable = format_relevant_data
) -> pd.DataFrame:
    """
    Compares LLM providers using the same final prompt
    and generation configuration.

    Measures generation latency, token consumption,
    completion status and generated responses.
    """

    if providers is None:
        providers = ["gemini"]

    if models is None:
        models = {}

    # Generate the prompt once to ensure that all
    # providers receive identical input.
    retrieval_start = time.perf_counter()

    final_prompt = generate_final_prompt(
        query=query,
        top_k=top_k,
        use_rag=use_rag,
        prompt=prompt,
        retrieval_func=retrieval_func,
        formatting_func=formatting_func
    )

    prompt_build_seconds = (
        time.perf_counter() - retrieval_start
    )

    results = []

    for provider in providers:

        selected_model = models.get(provider)

        start_time = time.perf_counter()

        try:

            if selected_model is None:
                selected_model = get_model(provider)

            # Generate response
            result = generate_with_single_input(
                prompt=final_prompt,
                provider=provider,
                model=selected_model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                enable_reasoning=enable_reasoning
            )

            latency = time.perf_counter() - start_time

            usage = result.get("usage") or {}

            content = result.get("content")

            finish_reason = result.get("finish_reason")

            status = (
                "empty_response" if not content
                else "truncated" if finish_reason == "length"
                else "success" if finish_reason == "stop"
                else "review_required"
            )

            results.append({
                "query": query,
                "provider": provider,
                "model": result.get("model"),
                "use_rag": use_rag,
                "top_k": top_k if use_rag else None,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "enable_reasoning": enable_reasoning,
                "response": content,
                "prompt_build_seconds": round(
                    prompt_build_seconds, 4
                ),
                "latency_seconds": round(latency, 4),
                "prompt_tokens": usage.get(
                    "prompt_tokens"
                ),
                "completion_tokens": usage.get(
                    "completion_tokens"
                ),
                "total_tokens": usage.get(
                    "total_tokens"
                ),
                "finish_reason": finish_reason,
                "status": status,
                "error": None
            })

        except Exception as error:

            latency = time.perf_counter() - start_time

            results.append({
                "query": query,
                "provider": provider,
                "model": selected_model,
                "use_rag": use_rag,
                "top_k": top_k if use_rag else None,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "enable_reasoning": enable_reasoning,
                "response": None,
                "prompt_build_seconds": round(
                    prompt_build_seconds, 4
                ),
                "latency_seconds": round(latency, 4),
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "finish_reason": None,
                "status": "failed",
                "error": str(error)
            })

    return pd.DataFrame(results)



# RAG versus non-RAG comparison

def compare_rag_modes(
    query: str,
    providers: list[str] | None = None,
    **kwargs
) -> pd.DataFrame:
    """
    Compares LLM responses with and without
    retrieval-augmented generation.
    """

    if "use_rag" in kwargs:
        raise ValueError(
            "compare_rag_modes controls use_rag internally."
        )

    results = []

    for use_rag in [False, True]:

        comparison_df = compare_models(
            query=query,
            providers=providers,
            use_rag=use_rag,
            **kwargs
        )

        comparison_df.insert(
            0,
            "experiment",
            "With RAG" if use_rag else "Without RAG"
        )

        results.append(comparison_df)

    return pd.concat(
        results,
        ignore_index=True
    )




# Save comparison results as CSV
def save_comparison_results(
    results: pd.DataFrame,
    filename: str | None = None
) -> Path:
    """
    Saves model comparison results as a CSV artifact.
    """

    output_dir = (
        settings.ARTIFACTS_DIR / "evaluation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if filename is None:

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        filename = (
            f"model_comparison_{timestamp}.csv"
        )

    output_path = output_dir / filename

    results.to_csv(
        output_path,
        index=False
    )

    return output_path