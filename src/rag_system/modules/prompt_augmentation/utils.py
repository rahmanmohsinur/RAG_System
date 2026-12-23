# File: src/rag_system/modules/prompt_augmentation/utils.py

import json
from pathlib import Path

from rag_system.core.settings import settings
from rag_system.core.ai_client import get_client
from rag_system.core.settings import PROJECT_ROOT

# Load the external JSON dataset
def load_house_data(
    file_path: str | Path | None = None
) -> list[dict]:

    if file_path is None:
        file_path = (
            PROJECT_ROOT / "data" / "raw" / "houses.json"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Transform structured data into text
def house_info_layout(houses: list[dict]) -> str:

    layout = ""

    for house in houses:

        layout += (
            f"House located at {house['address']}, "
            f"{house['city']}, {house['state']} "
            f"{house['zip']} with "
            f"{house['bedrooms']} bedrooms, "
            f"{house['bathrooms']} bathrooms, "
            f"{house['square_feet']} sq ft area, "
            f"priced at ${house['price']}, "
            f"built in {house['year_built']}.\n"
        )

    return layout


# Combine the housing context and user query
def generate_prompt(
    query: str,
    houses: list[dict]
) -> str:

    houses_layout = house_info_layout(houses)

    prompt = f"""
Use the following houses information to answer users queries.

{houses_layout}

Query: {query}
"""

    return prompt




def generate_with_single_input(
    prompt: str,
    role: str = "user",
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024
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
            "reasoning": {"enabled": False}
        }
    )

    message = response.choices[0].message

    return {
        "role": message.role,
        "content": message.content
    }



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
        max_tokens=max_tokens,
        extra_body={
            "reasoning": {"enabled": False}
        }
    )

    message = response.choices[0].message

    return {
        "role": message.role,
        "content": message.content
    }