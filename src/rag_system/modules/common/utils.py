# File: src/rag_system/modules/common/utils.py

from rag_system.core.ai_client import get_client
from rag_system.core.settings import settings


def generate_with_single_input(
    prompt: str,
    role: str = "user",
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    enable_reasoning: bool = False
) -> dict:

    client = get_client()

    response = client.chat.completions.create(
        model=model or settings.TOGETHER_MODEL,
        messages=[
            {
                "role": role,
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={
            "reasoning": {
                "enabled": enable_reasoning
            }
        }
    )

    choice = response.choices[0]
    message = choice.message

    return {
        "role": message.role,
        "content": message.content,
        "finish_reason": choice.finish_reason,
        "reasoning_content": getattr(
            message, "reasoning_content", None
        ),
        "model": response.model,
        "usage": (
            response.usage.model_dump()
            if response.usage else None
        ),
        "raw_response": response
    }

def print_raw_response(
    result: dict,
    indent: int = 2
) -> None:

    response = result["raw_response"]

    print(response.model_dump_json(indent=indent))