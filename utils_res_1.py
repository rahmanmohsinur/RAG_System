
import os

from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()

# Together AI OpenAI-compatible API endpoint
# BASE_URL = "https://api.together.xyz/v1"
BASE_URL = "https://api.together.ai/v1"

# Original model specified in your Coursera notebook.
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


def get_client(together_api_key=None):

    api_key = (
        together_api_key
        or os.getenv("TOGETHER_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "TOGETHER_API_KEY was not found. "
            "Check your .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url=BASE_URL
    )


def generate_with_single_input(
    prompt,
    max_tokens=512,
    model=DEFAULT_MODEL,
    role="user",
    together_api_key=None
):

    client = get_client(together_api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": role,
                "content": prompt
            }
        ],
        max_tokens=max_tokens
    )

    return {
        "role": response.choices[0].message.role,
        "content": response.choices[0].message.content
    }


def generate_with_multiple_input(
    messages,
    max_tokens=512,
    model=DEFAULT_MODEL,
    together_api_key=None
):

    client = get_client(together_api_key)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens
    )

    return {
        "role": response.choices[0].message.role,
        "content": response.choices[0].message.content
    }
