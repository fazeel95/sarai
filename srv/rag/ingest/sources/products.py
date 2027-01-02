from dataclasses import dataclass
from collections import defaultdict

from qdrant_client import models
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from srv.rag.ingest.clean import clean_text
from srv.db.models import (Brand, Category, Inventory, Offer, Price, Product, ProductVariant, ReturnPolicy, ShipMethod)

INDEXES = {
    "category": models.PayloadSchemaType.KEYWORD,
    "price_minor": models.PayloadSchemaType.INTEGER,
    "rating": models.PayloadSchemaType.FLOAT,
    "in_stock": models.PayloadSchemaType.BOOL,
    "seller_ids": models.PayloadSchemaType.KEYWORD,
    "brand": models.PayloadSchemaType.KEYWORD,
    "conditions": models.PayloadSchemaType.KEYWORD,
    "delivery_days": models.PayloadSchemaType.INTEGER,
    "return_window_days": models.PayloadSchemaType.INTEGER,
    "free_returns": models.PayloadSchemaType.BOOL,
}


@dataclass
class Document:
    id: object
    text: str  # Embedded Text    
    payload: dict # Search Filters

# Summarize each product in-stock
async def _offers(db: AsyncSession, product_ids: list) -> dict:
    stock = select(Inventory.offer_id).where(Inventory.on_hand > Inventory.reserved)
    delivery = (select(func.min(ShipMethod.max_days))
                .where(ShipMethod.seller_id == Offer.seller_id, ShipMethod.country == "US",
                       ShipMethod.currency == "USD", ShipMethod.service != "pickup")
                .scalar_subquery())
    rows = await db.execute(
        select(ProductVariant.product_id, Price.amount_minor, Offer.seller_id, Offer.condition,
               (Offer.handling_days + delivery).label("delivery_days"),
               ReturnPolicy.return_shipping_paid_by, ReturnPolicy.window_days)
        .join(Offer, Offer.variant_id == ProductVariant.id)
        .join(Price, Price.offer_id == Offer.id)
        .outerjoin(ReturnPolicy, ReturnPolicy.id == Offer.return_policy_id)
        .where(ProductVariant.product_id.in_(product_ids), ProductVariant.active,
               Offer.status == "active", Offer.id.in_(stock), Price.currency == "USD",
               Price.starts_at <= func.now(), or_(Price.ends_at.is_(None), Price.ends_at > func.now())))
    products = defaultdict(list)
    for row in rows:
        products[row.product_id].append(row)
    return {pid: _summary(offers) for pid, offers in products.items()}

def _summary(offers: list) -> dict:
    days = [o.delivery_days for o in offers if o.delivery_days is not None]
    windows = [o.window_days for o in offers if o.window_days is not None]
    return {
        "price_minor": min((o.amount_minor for o in offers), default=None),
        "in_stock": bool(offers),
        "seller_ids": sorted({str(o.seller_id) for o in offers}),
        "conditions": sorted({o.condition for o in offers}),
        "delivery_days": min(days, default=None),
        "return_window_days": max(windows, default=None),
        "free_returns": any(o.return_shipping_paid_by == "seller" for o in offers),
    }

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
        body = (f"{product.description} Brand: {brand or 'none'}. Category: {category}. "
                f"{', '.join(product.highlights)}")
        documents.append(Document(
            id=product.id,
            text=f"title: {clean_text(product.title)}, text: {clean_text(body)}",
            payload={"title": product.title, "text": f"{clean_text(product.title)}. {clean_text(body)}", "brand": brand, "category": category,
                     "rating": None if product.rating_average is None else float(product.rating_average),
                     "currency": "USD", **offers.get(product.id, _summary([]))}))
    return documents