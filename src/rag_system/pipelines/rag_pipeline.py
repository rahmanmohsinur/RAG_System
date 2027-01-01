# File: src/rag_system/pipelines/rag_pipeline.py

from collections.abc import Callable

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


def llm_call(
    query: str,
    top_k: int = 5,
    use_rag: bool = True,
    prompt: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    top_p: float | None = 0.9,
    temperature: float | None = 0.2,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    return_raw: bool = False,
    retrieval_func: Callable = get_relevant_data,
    formatting_func: Callable = format_relevant_data
) -> str | dict:
    """
    Executes the end-to-end LLM generation pipeline
    with optional retrieval-augmented generation.

    Supports multiple LLM providers and configurable
    retrieval strategies.

    Returns:
        str: Generated answer when return_raw=False.

        dict: Complete response and pipeline metadata
              when return_raw=True.
    """

    # Step 1: Generate the final prompt
    final_prompt = generate_final_prompt(
        query=query,
        top_k=top_k,
        use_rag=use_rag,
        prompt=prompt,
        retrieval_func=retrieval_func,
        formatting_func=formatting_func
    )

    # Step 2: Generate the LLM response
    generated_response = generate_with_single_input(
        prompt=final_prompt,
        provider=provider,
        model=model,
        top_p=top_p,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_reasoning=enable_reasoning
    )

    # Step 3: Attach pipeline metadata
    generated_response = {
        **generated_response,
        "query": query,
        "use_rag": use_rag,
        "top_k": top_k if use_rag else None,
        "final_prompt": final_prompt,
        "retrieval_strategy": (
            getattr(
                retrieval_func,
                "__name__",
                type(retrieval_func).__name__
            )
            if use_rag else None
        )
    }

    # Step 4: Return the complete response if requested
    if return_raw:
        return generated_response

    # Step 5: Extract the generated answer
    generated_message = generated_response.get("content")

    # Step 6: Validate the generated answer
    if not generated_message:
        raise RuntimeError(
            "The LLM returned an empty response. "
            f"Provider: {generated_response.get('provider')}, "
            f"Model: {generated_response.get('model')}, "
            f"Finish reason: "
            f"{generated_response.get('finish_reason')}"
        )

    return generated_message