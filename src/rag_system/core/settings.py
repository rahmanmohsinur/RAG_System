# File: src/rag_system/core/settings.py

import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


class Settings:

    ##############################
    # Gemini configuration       #
    ##############################

    # Default LLM provider
    LLM_PROVIDER = os.getenv(
        "LLM_PROVIDER",
        "gemini"
    )

    # Google Gemini configuration
    GEMINI_API_KEY = os.getenv(
        "GEMINI_API_KEY"
    )

    GEMINI_BASE_URL = os.getenv(
        "GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )


    #############################
    # Together AI configuration #
    #############################

    TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

    TOGETHER_BASE_URL = os.getenv(
        "TOGETHER_BASE_URL",
        "https://api.together.ai/v1"
    )

    TOGETHER_MODEL = os.getenv(
        "TOGETHER_MODEL",
        "Qwen/Qwen3.5-9B"
    )

    #################################
    # Embedding model configuration #
    #################################
    
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-base-en-v1.5"
    )

    
    # Project directories
    DATA_DIR = PROJECT_ROOT / "data"

    RAW_DATA_DIR = DATA_DIR / "raw"

    PROCESSED_DATA_DIR = DATA_DIR / "processed"

    ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

    MODEL_DIR = ARTIFACTS_DIR / "models"

    EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"


    # Dataset configuration
    NEWS_DATA_PATH = RAW_DATA_DIR / "news_data_dedup.csv"

    EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.joblib"


settings = Settings()