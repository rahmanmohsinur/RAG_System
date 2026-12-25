# File: src/rag_system/modules/common/utils.py

import json
from pathlib import Path

from rag_system.core.settings import PROJECT_ROOT, settings
from rag_system.core.ai_client import get_client



########################################
# AI Model Interaction Functions       #
########################################

# function to generate a response from the AI model using a single input prompt
def generate_with_single_input(
    prompt: str,
    role: str = "user",
    model: str | None = None,
    temperature: float | None = 0.2,
    max_tokens: int = 1024,
    enable_reasoning: bool = False,
    top_p: float | None = None
) -> dict:

    client = get_client()

    payload = {
        "model": model or settings.TOGETHER_MODEL,
        "messages": [
            {
                "role": role,
                "content": prompt
            }
        ],
        "max_tokens": max_tokens,
        "extra_body": {
            "reasoning": {
                "enabled": enable_reasoning
            }
        }
    }

    # Include optional numerical parameters
    # only when they are provided.

    if temperature is not None:
        payload["temperature"] = temperature

    if top_p is not None:
        payload["top_p"] = top_p

    response = client.chat.completions.create(**payload)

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



## Function to pretty-print the raw response from the AI model
def print_raw_response(
    result: dict,
    indent: int = 2
) -> None:

    response = result["raw_response"]

    print(response.model_dump_json(indent=indent))




#############################################
# Load Data                                 #
#############################################


# Load the data from the external JSON file
def load_house_data(
    file_path: str | Path | None = None
) -> list[dict]:

    if file_path is None:
        file_path = (
            PROJECT_ROOT / "data" / "raw" / "houses.json"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)