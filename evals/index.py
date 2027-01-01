import argparse
import asyncio
import time
import uuid
import pandas as pd

from qdrant_client import models
from evals.prepare import SAMPLE
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings
from srv.rag.ingest.clean import clean_text

COLLECTION = f"amz_esci_embeddinggemma_2_270m_v1"

# Format text for embedding
def document(row) -> str:
    brand = f"Brand: {row.product_brand}." if row.product_brand else ""
    colour = f"Colour: {row.product_color}." if row.product_color else ""
    body = " ".join(p for p in (row.product_description, row.product_bullet_point, brand, colour) if p)
    
    return f"title: {clean_text(row.product_title) or 'none'} | text: {clean_text(body) or 'none'}"

# Transform to UUID for qdrant
def point_id(product_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, product_id))

# Build embedding
async def build(qdrant, embedder: Embedder, rows: list, batch_size: int) -> None:
    if not await qdrant.collection_exists(COLLECTION):
        await qdrant.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=embedder.size, distance=models.Distance.COSINE))

    started = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        stored = await qdrant.retrieve(COLLECTION, ids=[point_id(r.product_id) for r in batch])
        results = {str(p.id) for p in stored}
        tasks = [r for r in batch if point_id(r.product_id) not in results]

        if tasks:
            vectors = await embedder.documents([document(r) for r in tasks])
            await qdrant.upsert(COLLECTION, points=[
                models.PointStruct(id=point_id(r.product_id), vector = v, payload={"product_id": r.product_id, "title": r.product_title})
                for r, v in zip(tasks, vectors, strict=True)])
            
        print(f"\r{start + len(batch)} / {len(rows)} products, {time.perf_counter() - started:.0f}s", end = "", flush = True)
    print(f"\nin Qdrant: {(await qdrant.count(COLLECTION)).count}")

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type = int)
    parser.add_argument("--fresh", action = "store_true")
    args = parser.parse_args()

    settings = get_settings()
    rows = list(pd.read_parquet(SAMPLE / "products.parquet").itertuples())[:args.limit]
    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    
    try:
        if args.fresh and await qdrant.collection_exists(COLLECTION):
            await qdrant.delete_collection(COLLECTION)
        await build(qdrant, embedder, rows, settings.batch_size)
    finally:
        await embedder.close()
        await qdrant.close()

if __name__ == "__main__":
    asyncio.run(main())