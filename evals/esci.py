import argparse
import asyncio
import hashlib
import json
import math
import time
import uuid
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from qdrant_client import models
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings
from srv.rag.ingest.clean import clean_text

DATA = Path("evals/data/esci")
RESULTS = Path("evals/results.jsonl")

GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
K = 10       
POOL = 50    
SPLITS = {"dev": "train", "test": "test"}

# Load dataset
def load(split: str, n_queries: int, seed: int):
    ex = pd.read_parquet(DATA / "shopping_queries_dataset_examples.parquet", filters=[("product_locale", "==", "us"), ("split", "==", SPLITS[split]), ("small_version", "==", 1)])
    ids = pd.Series(sorted(ex.query_id.unique()))
    chosen = ids.sample(min(n_queries, len(ids)), random_state=seed)
    ex = ex[ex.query_id.isin(chosen)]

    products = pd.read_parquet(DATA / "shopping_queries_dataset_products.parquet", filters=[("product_locale", "==", "us"), ("product_id", "in", sorted(ex.product_id.unique()))])
    
    return ex, products.drop_duplicates("product_id").sort_values("product_id")


def document(row) -> str:
    body = " ".join(str(v) for v in (
        row.product_description, row.product_bullet_point,
        f"Brand: {row.product_brand or 'none'}.", f"Colour: {row.product_color or 'none'}.")
        if isinstance(v, str))
    return f"title: {clean_text(row.product_title or 'none')} | text: {clean_text(body)}"


def dcg(labels: list[str]) -> float:
    return sum(GAIN[label] / math.log2(rank + 2) for rank, label in enumerate(labels[:K]))


def score_query(ranked_ids: list[str], judged: dict[str, str]) -> dict:
    exact = {pid for pid, label in judged.items() if label == "E"}
    best = dcg(sorted(judged.values(), key=GAIN.get, reverse=True))
    labelled = [judged[pid] for pid in ranked_ids if pid in judged]  # nDCG skips unjudged products
    top = ranked_ids[:K]

    def recall(k: int) -> float | None:
        return len(exact.intersection(ranked_ids[:k])) / min(k, len(exact)) if exact else None

    first = next((1 / rank for rank, pid in enumerate(top, 1) if pid in exact), 0.0)
    return {
        f"ndcg@{K}": dcg(labelled) / best if best else None,
        f"recall_exact@{K}": recall(K),
        f"recall_exact@{POOL}": recall(POOL),
        "precision@5": len(exact.intersection(ranked_ids[:5])) / 5 if exact else None,
        f"mrr@{K}": first if exact else None,
        f"unjudged@{K}": sum(pid not in judged for pid in top) / max(len(top), 1),
    }


async def index(qdrant, embedder: Embedder, name: str, products, batch: int) -> None:
    if await qdrant.collection_exists(name):
        if (await qdrant.count(name)).count == len(products):
            print("The collection is already built, reusing it")
            return
        await qdrant.delete_collection(name)
    await qdrant.create_collection(
        name, vectors_config=models.VectorParams(size=embedder.size, distance=models.Distance.COSINE))
    rows = list(products.itertuples())
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        vectors = await embedder.documents([document(r) for r in part])
        await qdrant.upsert(name, points=[
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r.product_id)), vector=v,
                               payload={"product_id": r.product_id})
            for r, v in zip(part, vectors, strict=True)])
        print(f"\rindexed {start + len(part)}/{len(rows)}", end="", flush=True)
    print()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="vector baseline")
    args = parser.parse_args()

    settings = get_settings()
    ex, products = load(args.split, args.queries, args.seed)

    digest = hashlib.sha256(
        (settings.embedding_model + "".join(document(r) for r in products.itertuples())).encode()).hexdigest()[:10]
    name = f"esci_{digest}"
    print(f"{ex.query_id.nunique()} queries, {len(products)} products, collection {name}")

    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    try:
        await index(qdrant, embedder, name, products, settings.batch_size)
        scores, seconds = [], []
        for _, group in ex.groupby("query_id"):
            started = time.perf_counter()
            found = await qdrant.query_points(
                name, query=await embedder.query(group["query"].iloc[0]), limit=POOL)
            seconds.append(time.perf_counter() - started)
            ranked = [p.payload["product_id"] for p in found.points]
            scores.append(score_query(ranked, dict(zip(group.product_id, group.esci_label))))
    finally:
        await embedder.close()
        await qdrant.close()

    times = pd.Series(seconds) * 1000
    result = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": args.label, "model": settings.embedding_model,
        "split": args.split, "queries": len(scores), "products": len(products), "seed": args.seed,
        **{key: round(float(value), 4) for key, value in pd.DataFrame(scores).mean().items()},
        "p50_ms": round(float(times.median())),
        "p95_ms": round(float(times.quantile(0.95))),
    }
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a") as file:
        file.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())