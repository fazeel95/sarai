import asyncio
import hashlib
import logging
import signal
import sys

from qdrant_client import models
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from srv.clients.embeddings import Embedder
from srv.clients.errors import is_outage
from srv.clients.qdrant import qdrant_client
from srv.config import Settings, get_settings
from srv.db.models import Outbox, ProductIndexState
from srv.rag.ingest.sources import products

log = logging.getLogger("indexer")

# To detect changes into model name and text using hash
def fingerprint(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()

class Indexer:
    def __init__(self, settings: Settings, qdrant, embedder: Embedder):
        self.settings, self.qdrant, self.embedder = settings, qdrant, embedder

    # To create the collection, indexes and alias (if not exists)
    async def setup(self, db: AsyncSession) -> None:
        name, alias = self.settings.collection, self.settings.alias
        
        if not await self.qdrant.collection_exists(name):
            await self.qdrant.create_collection(name, vectors_config=models.VectorParams(
                size=self.settings.embedding_size, distance=models.Distance.COSINE))
            
            for field, schema in products.INDEXES.items():
                await self.qdrant.create_payload_index(name, field, field_schema=schema)
            
            await db.execute(delete(ProductIndexState).where(ProductIndexState.collection == name))
        
        aliases = (await self.qdrant.get_aliases()).aliases
        
        if not any(a.alias_name == alias for a in aliases):
            await self.qdrant.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=name, alias_name=alias))])

    # To sync qdrant with pgsql for products
    async def sync(self, db: AsyncSession, product_ids: list) -> None:
        name = self.settings.collection
        documents = await products.load(db, product_ids)

        is_deleted = set(product_ids) - {d.id for d in documents}
        if is_deleted:
            await self.qdrant.delete(name, points_selector=[str(i) for i in is_deleted])

            await db.execute(delete(ProductIndexState).where(
                ProductIndexState.collection == name, ProductIndexState.product_id.in_(is_deleted)))
        
        if not documents:
            return

        is_product = dict((await db.execute(
            select(ProductIndexState.product_id, ProductIndexState.content_hash)
            .where(ProductIndexState.collection == name, ProductIndexState.product_id.in_(product_ids)))).all())

        changed = []
        for doc in documents:
            digest = fingerprint(self.embedder.model, doc.text)
            if is_product.get(doc.id) == digest:
                await self.qdrant.set_payload(name, payload=doc.payload, points=[str(doc.id)])
            else:
                changed.append((doc.id, doc.text, digest, doc.payload))
        if not changed:
            return

        vectors = await self.embedder.documents([text for _, text, _, _ in changed])
        await self.qdrant.upsert(name, points=[
            models.PointStruct(id=str(pid), vector=vector, payload=payload)
            for (pid, _, _, payload), vector in zip(changed, vectors, strict=True)])
        
        log.info("embedded %d products", len(changed))
        for pid, _, digest, _ in changed:
            await db.execute(insert(ProductIndexState)
                             .values(product_id=pid, collection=name, content_hash=digest)
                             .on_conflict_do_update(index_elements=["product_id", "collection"],
                                                    set_={"content_hash": digest, "indexed_at": func.now()}))
    # To run and sync a batch 
    async def run_batch(self, db: AsyncSession) -> int:
        events = (await db.scalars(
            select(Outbox)
            .where(Outbox.processed_at.is_(None), Outbox.attempts < self.settings.max_attempts)
            .order_by(Outbox.id).limit(self.settings.batch_size)
            .with_for_update(skip_locked=True))).all()
        if not events:
            return 0
        before_product: dict = {}
        for event in events:
            before_product.setdefault(event.product_id, []).append(event.id)

        try:
            async with db.begin_nested():
                await self.sync(db, list(before_product))
            failed = {}
        except Exception as error:
            if is_outage(error):
                raise
            log.warning("Batch failed! Retry with one product at a time: %r", error)
            
            failed = {}
            for product_id in before_product:
                try:
                    async with db.begin_nested():
                        await self.sync(db, [product_id])
                except Exception as one:
                    if is_outage(one):
                        raise
                    log.error("product %s failed: %r", product_id, one)
                    failed[product_id] = repr(one)[:500]

        for product_id, ids in before_product.items():
            if product_id in failed:
                values = {"attempts": Outbox.attempts + 1, "last_error": failed[product_id]}
            else:
                values = {"processed_at": func.now(), "last_error": None}
            await db.execute(update(Outbox).where(Outbox.id.in_(ids)).values(**values)
                             .execution_options(synchronize_session=False))
        return len(events)

# Loop batches 
async def main(once: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    engine = create_async_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)
    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    indexer = Indexer(settings, qdrant, embedder)

    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)

    ready, delay = False, 1.0
    try:
        while not stop.is_set():
            try:
                async with AsyncSession(engine) as db, db.begin():
                    if not ready:
                        await indexer.setup(db)
                    done = await indexer.run_batch(db)
                ready, delay = True, 1.0
                if done:
                    log.info("processed %d changes", done)
                    continue
                if once:
                    break
                wait = settings.poll_seconds
            except Exception as error:
                if once:
                    raise
                log.error("cannot index, retrying in %.0fs: %r", delay, error)
                wait, delay = delay, min(delay * 2, 60)
            try:
                await asyncio.wait_for(stop.wait(), wait)
            except TimeoutError:
                pass
    finally:
        await embedder.close()
        await qdrant.close()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main("--once" in sys.argv))