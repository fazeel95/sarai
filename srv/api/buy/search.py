import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from srv.api.deps import get_db
from srv.clients.errors import is_outage
from srv.rag.retrieval.search import search
from srv.schemas.search import SearchRequest, SearchResponse

log = logging.getLogger(__name__)
router = APIRouter(tags=["buy"])


@router.post("/search", response_model=SearchResponse)
async def search_products(body: SearchRequest, request: Request, db: AsyncSession = Depends(get_db)):
    state = request.app.state
    try:
        results = await search(db, state.qdrant, state.embedder, state.settings, body.query, body, top = body.top, reranker = state.reranker)
    except Exception as error:
        if not is_outage(error):
            raise
        log.error("The search is not found: %r", error)
        raise HTTPException(503, "The search is temporarily unavailable") from error
    
    return {"results": results}