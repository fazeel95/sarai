import re

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from srv.agents.discovery.model import prompt_model
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings
from srv.rag.retrieval.filters import Limits
from srv.rag.retrieval.search import SearchResult, search

RULES = """Transform the buyer message into a product search.
query: consider only the product words without price or delivery words.
max_price: highest price in dollars, or 0 if not given.
max_delivery_days: 0 if not given."""

PRICE = r"(?:under|below|less than|up to)\s*\$?\s*(\d+(?:\.\d+)?)"
DAYS = r"(?:in|within)\s+(\d+)\s+days?"


# Response format of the model
class SearchIntent(BaseModel):
    query: str
    max_price: float
    max_delivery_days: int


# Schema of agent
class State(BaseModel):
    question: str
    query: str = ""
    limits: Limits = Limits()
    products: list[SearchResult] = []


# Check for the limits
def read_limits(question: str) -> Limits:
    text = question.lower().replace(",", "")
    limits = Limits()

    price = re.search(PRICE, text)
    if price:
        limits.max_price_minor = round(float(price.group(1)) * 100)   # Convert dollars to cents

    days = re.search(DAYS, text)
    if days and int(days.group(1)) > 0:
        limits.max_delivery_days = int(days.group(1))

    return limits


# Prompt model to find the product
async def search_query(state: State) -> dict:
    reply = await prompt_model(RULES, state.question, SearchIntent.model_json_schema())
    intent = SearchIntent.model_validate(reply)

    return {"query": intent.query.strip() or state.question, "limits": read_limits(state.question)}


# Search and rank
async def search_and_rank(state: State) -> dict:
    settings = get_settings()
    engine = create_async_engine(settings.database_url.get_secret_value())
    qdrant, embedder = qdrant_client(settings), Embedder(settings)

    try:
        async with AsyncSession(engine) as db:
            products = await search(db, qdrant, embedder, settings, state.query, state.limits, top = 5)
    finally:
        await embedder.close()
        await qdrant.close()
        await engine.dispose()

    return {"products": products}


# Results
def results(products: list[SearchResult]) -> str:
    if not products:
        return "No products match. Try a higher budget or other keywords."

    lines = []
    for number, item in enumerate(products, start=1):
        lines.append(f"{number}. {item.title} - ${item.price_minor / 100:.2f}, "
                     f"{item.delivery_days} days, {item.seller}")
    return "\n".join(lines)