# File: src/rag_system/modules/similarity_search/utils.py

import json
from dateutil import parser
import pandas as pd
from pprint import pprint as original_pprint

"""
   the 5 import statements below are for importing functions from other modules in the similarity_search package.
   a single import interface provides access to functionality implemented in multiple modules.
"""
from rag_system.modules.similarity_search.data_loader import (
    format_date,
    read_dataframe,
    load_news_data,
    load_embeddings
)

from rag_system.modules.similarity_search.embedding_service import (
    get_embedding_model,
    generate_embedding,
    generate_embeddings
)

from rag_system.modules.similarity_search.retriever import (
    retrieve
)

from rag_system.modules.common.utils import (
    generate_with_single_input,
    print_raw_response
)


from rag_system.modules.similarity_search.widgets import (
    display_widget
)



"""
this function concatenates specified fields from a dataset of dictionaries 
into a list of strings, with an optional maximum length for each concatenated string
"""
def concatenate_fields(
    dataset: list[dict],
    fields: list[str],
    max_length: int = 493
) -> list[str]:

    concatenated_data = []

    for record in dataset:

        values = []

        for field in fields:

            value = record.get(field)

            if value is not None and not pd.isna(value):
                values.append(str(value))

        text = " ".join(values)

        concatenated_data.append(
            text.strip()[:max_length]
        )

    return concatenated_data


# this function pretty-prints JSON data with an indentation of 2 spaces
def pprint(*args, **kwargs):
    print(json.dumps(*args, indent = 2))

