import re
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    database_url: SecretStr
    qdrant_api_key: SecretStr | None = None

    ollama_url: str
    qdrant_url: str

    embedding_model: str
    embedding_size: int
    collection_id: str
    alias: str

    batch_size: int
    max_attempts: int
    poll_seconds: float

    @property
    def collection(self) -> str:
        model = re.sub(r"[^a-z0-9]+", "_", self.embedding_model.lower()).strip("_")
        return f"{self.alias}_{model}_{self.collection_id}"


@lru_cache
def get_settings() -> Settings:
    return Settings()