# File: src/rag_system/modules/similarity_search/data_loader.py

from pathlib import Path
from functools import lru_cache

import pandas as pd
import numpy as np
import joblib

from rag_system.core.settings import settings


# this function formats a date string into "YYYY-MM-DD" format, returning None for invalid dates
def format_date(date_string) -> str | None:

    date = pd.to_datetime(
        date_string,
        errors="coerce"
    )

    if pd.isna(date):
        return None

    return date.strftime("%Y-%m-%d")


# this function reads a CSV file into a list of dictionaries, formatting date columns as needed
def read_dataframe(
    path: str | Path
) -> list[dict]:

    df = pd.read_csv(path)

    date_columns = [
        "published_at",
        "updated_at"
    ]

    for column in date_columns:

        if column in df.columns:
            df[column] = df[column].apply(format_date)

    return df.to_dict(orient="records")


# this function loads the news dataset from the specified path, raising an error if the file does not exist
@lru_cache(maxsize=1) # cache the result to avoid reloading the data multiple times
def load_news_data() -> list[dict]:

    path = settings.NEWS_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"News dataset not found: {path}"
        )

    return read_dataframe(path)


# this function loads the embeddings from the specified path, raising an error if the file does not exist
@lru_cache(maxsize=1) # cache the result to avoid reloading the embeddings multiple times
def load_embeddings() -> np.ndarray:

    path = settings.EMBEDDINGS_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {path}"
        )

    return np.asarray(joblib.load(path))