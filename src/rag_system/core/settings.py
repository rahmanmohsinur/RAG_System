# File: src/rag_system/core/settings.py

import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


class Settings:

    TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

    TOGETHER_BASE_URL = os.getenv(
        "TOGETHER_BASE_URL",
        "https://api.together.ai/v1"
    )

    TOGETHER_MODEL = os.getenv("TOGETHER_MODEL")


settings = Settings()