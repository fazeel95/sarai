import uuid
from pydantic import BaseModel, ConfigDict, Field
from srv.rag.retrieval.filters import Limits


class SearchRequest(Limits):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=300)
    top: int = Field(10, ge=1, le=50)


class SearchItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    product_id: uuid.UUID
    offer_id: uuid.UUID
    title: str
    seller: str
    price_minor: int
    delivery_days: int | None
    score: float


class SearchResponse(BaseModel):
    results: list[SearchItem]