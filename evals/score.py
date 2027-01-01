import argparse
import asyncio
import json
import math
import time
import pandas as pd

from pathlib import Path
from collections.abc import Iterable
from evals.index import COLLECTION
from evals.prepare import SAMPLE
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings
from evals.rerank import load_model, load_texts, rerank, merge

RESULTS = Path("evals/results.jsonl")
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
K = 10  # Test user results 
POOL = 50  # Test fetched results

# Score dcg results
def dcg(labels: list[str]) -> float:
    total = 0
    top = labels[:K]                  
    for rank, label in enumerate(top):      
        gain = GAIN[label]                  
        discount = math.log2(rank + 2)      
        total = total + gain / discount
    
    return total

# Count labelled products in E (exact) category
def count_exact(ids: Iterable[str], judged: dict[str, str]) -> int:
    count = 0
    for pid in ids:
        if judged.get(pid) == "E":
            count += 1
    
    return count

# Score ndcg results for top ranked products
def ndcg(ranked_ids: list[str], judged: dict[str, str]) -> float | None:
    result = []
    for pid in ranked_ids:
        if pid in judged:             
            result.append(judged[pid])
    score = sorted(judged.values(), key=GAIN.get, reverse=True)
    if dcg(score) == 0:
        return None
    
    return dcg(result) / dcg(score)

# Score recall results for top ranked products
def recall(ranked_ids: list[str], judged: dict[str, str], k: int) -> float | None:
    total = count_exact(judged, judged)
    if total == 0:
        return None
    
    return count_exact(ranked_ids[:k], judged) / min(k, total)

# Score precision results for top ranked products
def precision(ranked_ids: list[str], judged: dict[str, str], k: int) -> float | None:
    if count_exact(judged, judged) == 0:
        return None
    
    return count_exact(ranked_ids[:k], judged) / k

# Score Mean Reciprocal Rank (MRR) results for top ranked products
def mrr(ranked_ids: list[str], judged: dict[str, str]) -> float | None:
    if count_exact(judged, judged) == 0:
        return None
    for position, pid in enumerate(ranked_ids[:K], start=1):
        if judged.get(pid) == "E":
            return 1 / position
    
    return 0.0

# Score unjudged results for top ranked products
def unjudged(ranked_ids: list[str], judged: dict[str, str]) -> float | None:
    top = ranked_ids[:K]
    if not top:
        return None
    missing = 0
    for pid in top:
        if pid not in judged:
            missing += 1

    return missing / len(top)

# Score all metrics for a single query
def score_query(ranked_ids: list[str], judged: dict[str, str]) -> dict:
    return {
        f"ndcg@{K}": ndcg(ranked_ids, judged),
        f"recall_exact@{K}": recall(ranked_ids, judged, K),
        f"recall_exact@{POOL}": recall(ranked_ids, judged, POOL),
        "precision@5": precision(ranked_ids, judged, 5),
        f"mrr@{K}": mrr(ranked_ids, judged),
        f"unjudged@{K}": unjudged(ranked_ids, judged),
    }

# Search every query and score its results
async def evaluate(qdrant, embedder: Embedder, judgements: pd.DataFrame, model, texts) -> pd.DataFrame:
    rows = []

    for query_id, group in judgements.groupby("query_id"):
        query = group["query"].iloc[0]

        judged = {}
        for product_id, label in zip(group["product_id"], group["esci_label"]):
            judged[product_id] = label

        started = time.perf_counter()

        vector = await embedder.query(query)

        results = await qdrant.query_points(COLLECTION, query=vector, limit=POOL, with_payload=True)

        ranked_ids = []
        for pt in results.points:
            ranked_ids.append(pt.payload["product_id"])

        if model:
            reranked_ids = rerank(model, query, ranked_ids, texts)
            ranked_ids = merge(ranked_ids, reranked_ids)

        ms = (time.perf_counter() - started) * 1000

        row = {"query": query, "ms": ms}
        row.update(score_query(ranked_ids, judged))
        rows.append(row)

    return pd.DataFrame(rows)

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    judgements = pd.read_parquet(SAMPLE / "judgements.parquet")
    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    
    try:
        store = (await qdrant.count(COLLECTION)).count
        required = judgements.product_id.nunique()
        if store < required:
            raise SystemExit(f"Only {store} of {required} products are indexed. Run evals.index first.")

        model = None
        texts = {}

        if args.rerank:
            model = load_model()
            texts = load_texts()
        
        table = await evaluate(qdrant, embedder, judgements, model, texts)

    finally:
        await embedder.close()
        await qdrant.close()

    scores = table.mean(numeric_only=True).drop("ms").round(4).to_dict()
    scores["p50_ms"] = round(table.ms.median())
    scores["p95_ms"] = round(table.ms.quantile(0.95))

    for name, value in scores.items():
        print(f"{name:18} {value}")

    print("\nworst 5 queries:")
    
    for row in table.nsmallest(5, "ndcg@10").to_dict("records"):
        print(f"  {row['ndcg@10']:.2f}  {row['query']}")

    with RESULTS.open("a") as file:
        file.write(json.dumps({"label": args.label, "queries": len(table), "products": store, **scores}) + "\n")


if __name__ == "__main__":
    asyncio.run(main())