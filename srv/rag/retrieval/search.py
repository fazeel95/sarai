import argparse
import asyncio
import uuid
from dataclasses import dataclass
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import Settings, get_settings
from srv.rag.retrieval.filters import Limits, build_filter
from srv.rag.retrieval.verify import best_offers
from srv.rag.retrieval.rerank import rerank

CANDIDATES = 50


@dataclass
class SearchResult:
    product_id: uuid.UUID
    offer_id: uuid.UUID
    title: str
    seller: str
    price_minor: int
    delivery_days: int | None
    score: float

# Search for matching products in qdrant
async def search(db: AsyncSession, qdrant, embedder: Embedder, settings: Settings, query: str, limits: Limits, top: int = 10, reranker = None) -> list[SearchResult]:
    _get = await qdrant.query_points(
        settings.alias, query = await embedder.query(query),
        query_filter = build_filter(limits), limit = CANDIDATES)
    ids = [uuid.UUID(str(point.id)) for point in _get.points]
    offers = await best_offers(db, ids, limits) if ids else {}

    results = []
    for product_id, point in zip(ids, _get.points, strict = True):
        offer = offers.get(product_id)
        if offer:
            results.append(SearchResult(product_id, offer.offer_id, point.payload["title"], offer.seller, offer.amount_minor, offer.delivery_days, point.score))

        if reranker and results:
            texts = []
            texts_by_id = {uuid.UUID(str(p.id)): p.payload["text"] for p in _get.points}
            for result in results:
                texts.append(texts_by_id[result.product_id])
            order = await asyncio.to_thread(rerank, reranker, query, texts)
            results = [results[i] for i in order]

    return results[:top]

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--min", type=float)
    parser.add_argument("--max", type=float)
    parser.add_argument("--category")
    parser.add_argument("--rating", type=float)
    parser.add_argument("--days", type=int)
    parser.add_argument("--free-returns", action="store_true")
    args = parser.parse_args()

    limits = Limits(
        min_price_minor = None if args.min is None else round(args.min * 100),
        max_price_minor = None if args.max is None else round(args.max * 100),
        category = args.category, min_rating = args.rating,
        max_delivery_days = args.days, free_returns = args.free_returns)

    settings = get_settings()
    engine = create_async_engine(settings.database_url.get_secret_value())
    qdrant, embedder = qdrant_client(settings), Embedder(settings)

    try:
        async with AsyncSession(engine) as db:
            results = await search(db, qdrant, embedder, settings, args.query, limits, top=5)
    finally:
        await embedder.close()
        await qdrant.close()
        await engine.dispose()

    for result in results:
        print(f"{result.score:.3f}  ${result.price_minor / 100:>7.2f}  {result.delivery_days}d  "
              f"{result.title}  ({result.seller})")
    
    if not results:
        print("nothing matches with the limits")


if __name__ == "__main__":
    asyncio.run(main())