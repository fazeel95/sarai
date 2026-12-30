from qdrant_client import AsyncQdrantClient
from srv.config import Settings


def qdrant_client(settings: Settings) -> AsyncQdrantClient:
    key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    
    return AsyncQdrantClient(url=settings.qdrant_url, api_key=key, timeout=30)