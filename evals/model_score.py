import argparse
import asyncio
import pandas as pd

from evals.search import prompt_model, make_prompt
from evals.index import COLLECTION
from evals.prepare import SAMPLE
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings


# Count products with exact labels
def count_exact(ids: list[str], judged: dict[str, str]) -> float | None:
    labels = []
    for pid in ids:
        if pid in judged:
            labels.append(judged[pid])
    if not labels:
        return None
    
    return labels.count("E") / len(labels)

# LLM selects the matched products
def match_with_model(answer: dict, ids: list[str]) -> list[str]:
    matched = []
    for select in answer["select"]:
        number = select["number"]
        if select["matches"] and 1 <= number <= len(ids) and len(matched) < 3:
            if ids[number - 1] not in matched:
                matched.append(ids[number - 1])

    return matched


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=30)
    args = parser.parse_args()

    settings = get_settings()
    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    judgements = pd.read_parquet(SAMPLE / "judgements.parquet")
    query_ids = judgements.query_id.unique()[: args.queries]
    rows = []

    for count, query_id in enumerate(query_ids, start=1):
        group = judgements[judgements.query_id == query_id]
        query = group["query"].iloc[0]
        judged = dict(zip(group.product_id, group.esci_label))

        vector = await embedder.query(query)
        results = await qdrant.query_points(COLLECTION, query=vector, limit=5, with_payload=True)
        ids = [pt.payload["product_id"] for pt in results.points]
        titles = [pt.payload["title"] for pt in results.points]

        answer = await prompt_model(make_prompt(query, titles))
        picked = match_with_model(answer, ids)

        rows.append({"search_top3": count_exact(ids[:3], judged),
                     "llm_picks": count_exact(picked, judged),
                     "no_answer": not picked})
        print(f"{count}/{len(query_ids)} {query}")

    await embedder.close()
    await qdrant.close()

    table = pd.DataFrame(rows).astype(float)
    both = table.dropna()
    print(f"\nsearch top 3: {both.search_top3.mean():.2f}")
    print(f"LLM selects:    {both.llm_picks.mean():.2f}")
    print(f"compared on {len(both)} queries, LLM showed nothing on {int(table.no_answer.sum())}")


if __name__ == "__main__":
    asyncio.run(main())