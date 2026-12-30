import uuid

from pydantic import BaseModel, Field
from qdrant_client import models


class Limits(BaseModel):
    min_price_minor: int | None = Field(None, ge=0)
    max_price_minor: int | None = Field(None, ge=0)
    category: str | None = None
    brand: str | None = None
    min_rating: float | None = Field(None, ge=0, le=5)
    condition: str | None = None
    max_delivery_days: int | None = Field(None, gt=0)
    free_returns: bool = False
    blocked_seller_ids: list[uuid.UUID] = []

# Filter rules
def build_filter(limits: Limits) -> models.Filter:
    def equals(key, value):
        return models.FieldCondition(key = key, match = models.MatchValue(value = value))

    must = [equals("in_stock", True)]

    if limits.category:
        must.append(equals("category", limits.category))
    if limits.brand:
        must.append(equals("brand", limits.brand))
    if limits.min_rating is not None:
        must.append(models.FieldCondition(key="rating", range = models.Range(gte = limits.min_rating)))
    if limits.condition:
        must.append(equals("conditions", limits.condition))
    if limits.max_delivery_days is not None:
        must.append(models.FieldCondition(key="delivery_days", range = models.Range(lte = limits.max_delivery_days)))
    if limits.free_returns:
        must.append(equals("free_returns", True))
    if limits.max_price_minor is not None:
        must.append(models.FieldCondition(key="price_minor",range = models.Range(lte = limits.max_price_minor)))

    return models.Filter(must=must)