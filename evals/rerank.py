import pandas as pd

from fastembed.rerank.cross_encoder import TextCrossEncoder
from evals.index import document
from evals.prepare import SAMPLE


# Load the reranking model
def load_model() -> TextCrossEncoder:
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir="evals/data/models")

# Load text of each product
def load_texts() -> dict[str, str]:
    texts = {}
    products = pd.read_parquet(SAMPLE / "products.parquet")
    for row in products.itertuples():
        texts[row.product_id] = document(row)

    return texts

# Rank the best matching products first
def rerank(model: TextCrossEncoder, query: str, ids: list[str], texts: dict[str, str]) -> list[str]:
    documents = []
    for pid in ids:
        documents.append(texts[pid])

    scores = list(model.rerank(query, documents))

    pairs = []
    for pid, score in zip(ids, scores):
        pairs.append((score, pid))

    pairs.sort(reverse=True)

    best_ids = []
    for score, pid in pairs:
        best_ids.append(pid)

    return best_ids