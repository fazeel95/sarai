import httpx
from srv.config import Settings


class Embedder:
    def __init__(self, settings: Settings):
        self.model = settings.embedding_model
        self.size = settings.embedding_size
        self.http = httpx.AsyncClient(base_url=settings.ollama_url, timeout=httpx.Timeout(120, connect=5))

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        reply = await self.http.post("/api/embed", json={"model": self.model, "input": texts})
        reply.raise_for_status()
        vectors = reply.json()["embeddings"]
        if len(vectors) != len(texts) or any(len(v) != self.size for v in vectors):
            raise ValueError("embeddings has the wrong count or size")
        return vectors

    async def documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def query(self, text: str) -> list[float]:
        return (await self._embed([f"task: search result | query: {text}"]))[0]

    async def close(self) -> None:
        await self.http.aclose()