from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from srv.api.buy import search
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings
from srv.rag.retrieval.rerank import load_reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = create_async_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)
    app.state.settings = settings
    app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.qdrant = qdrant_client(settings)
    app.state.embedder = Embedder(settings)
    app.state.reranker = load_reranker()
    yield
    await app.state.embedder.close()
    await app.state.qdrant.close()
    await engine.dispose()


app = FastAPI(title="Sarai", lifespan=lifespan)
app.include_router(search.router)

@app.get("/health")
async def health():
    return {"status": "ok"}