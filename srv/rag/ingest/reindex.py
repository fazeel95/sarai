import asyncio

from sqlalchemy import insert, literal, select
from sqlalchemy.ext.asyncio import create_async_engine
from srv.config import get_settings
from srv.db.models import Outbox, Product

# Queue each product for indexing
async def main() -> None:
    engine = create_async_engine(get_settings().database_url.get_secret_value())
    async with engine.begin() as db:
        result = await db.execute(insert(Outbox).from_select(
            ["product_id", "action"], select(Product.id, literal("upsert"))))
    await engine.dispose()
    print(f"queued {result.rowcount} products")

if __name__ == "__main__":
    asyncio.run(main())