from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from srv.db.models import (Inventory, Offer, Price, Product, ProductVariant, ReturnPolicy, Seller, ShipMethod)
from srv.rag.retrieval.filters import Limits

# Return the best offer with lowest price for each product
async def best_offers(db: AsyncSession, product_ids: list, limits: Limits) -> dict:
    delivery = Offer.handling_days + (
        select(func.min(ShipMethod.max_days))
        .where(ShipMethod.seller_id == Offer.seller_id, ShipMethod.country == "US",
               ShipMethod.currency == "USD", ShipMethod.service != "pickup")
        .scalar_subquery())
    
    query = (
        select(ProductVariant.product_id, Offer.id.label("offer_id"), Price.amount_minor, Seller.name.label("seller"), delivery.label("delivery_days"))
        .join(Product, Product.id == ProductVariant.product_id)
        .join(Offer, Offer.variant_id == ProductVariant.id)
        .join(Seller, Seller.id == Offer.seller_id)
        .join(Price, Price.offer_id == Offer.id)
        .where(ProductVariant.product_id.in_(product_ids), Product.status == "active",
               ProductVariant.active, Offer.status == "active", Seller.status == "active",
               Offer.id.in_(select(Inventory.offer_id).where(Inventory.on_hand > Inventory.reserved)),
               Price.currency == "USD", Price.starts_at <= func.now(),
               or_(Price.ends_at.is_(None), Price.ends_at > func.now()))
        .order_by(ProductVariant.product_id, Price.amount_minor)
        .distinct(ProductVariant.product_id))

    if limits.min_price_minor is not None:
        query = query.where(Price.amount_minor >= limits.min_price_minor)
    if limits.max_price_minor is not None:
        query = query.where(Price.amount_minor <= limits.max_price_minor)
    if limits.condition:
        query = query.where(Offer.condition == limits.condition)
    if limits.max_delivery_days is not None:
        query = query.where(delivery <= limits.max_delivery_days)
    if limits.free_returns:
        query = query.where(Offer.return_policy_id.in_(select(ReturnPolicy.id).where(ReturnPolicy.return_shipping_paid_by == "seller")))
    if limits.blocked_seller_ids:
        query = query.where(Offer.seller_id.not_in(limits.blocked_seller_ids))

    return {row.product_id: row for row in await db.execute(query)}