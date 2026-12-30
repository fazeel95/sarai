from dataclasses import dataclass

from qdrant_client import models
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from srv.db.models import Brand, Category, Inventory, Offer, Price, Product, ProductVariant
from srv.rag.ingest.clean import clean_text

INDEXES = {
    "category": models.PayloadSchemaType.KEYWORD,
    "price_minor": models.PayloadSchemaType.INTEGER,
    "rating": models.PayloadSchemaType.FLOAT,
    "in_stock": models.PayloadSchemaType.BOOL,
    "seller_ids": models.PayloadSchemaType.KEYWORD,
}


@dataclass
class Document:
    id: object
    text: str  # Embedded Text    
    payload: dict # Search Filters

# Count offers in stock with low price
async def _offers(db: AsyncSession, product_ids: list) -> dict:
    stocked = select(Inventory.offer_id).where(Inventory.on_hand > Inventory.reserved)
    rows = await db.execute(
        select(ProductVariant.product_id, func.min(Price.amount_minor), func.array_agg(Offer.seller_id.distinct()))
        .join(Offer, Offer.variant_id == ProductVariant.id)
        .join(Price, Price.offer_id == Offer.id)
        .where(ProductVariant.product_id.in_(product_ids), ProductVariant.active,
               Offer.status == "active", Offer.id.in_(stocked), Price.currency == "USD",
               Price.starts_at <= func.now(), or_(Price.ends_at.is_(None), Price.ends_at > func.now()))
        .group_by(ProductVariant.product_id))
    return {pid: (price, sorted(str(s) for s in sellers)) for pid, price, sellers in rows}

# Load data
async def load(db: AsyncSession, product_ids: list) -> list[Document]:
    rows = (await db.execute(
        select(Product, Brand.name, Category.path)
        .join(Category, Category.id == Product.category_id)
        .outerjoin(Brand, Brand.id == Product.brand_id)
        .where(Product.id.in_(product_ids), Product.status == "active"))).all()
    offers = await _offers(db, product_ids)

    documents = []
    for product, brand, category in rows:
        price, sellers = offers.get(product.id, (None, []))
        body = (f"{product.description} Brand: {brand or 'none'}. Category: {category}. "
                f"{', '.join(product.highlights)}")
        documents.append(Document(
            id=product.id,
            text=f"title: {clean_text(product.title)} | text: {clean_text(body)}",
            payload={"title": product.title, "brand": brand, "category": category,
                     "rating": None if product.rating_average is None else float(product.rating_average),
                     "price_minor": price, "currency": "USD", "in_stock": price is not None,
                     "seller_ids": sellers}))
    return documents