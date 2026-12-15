"""Centralized typed configuration powered by pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    app_name: str = "CiteGraph-RAG"
    app_port: int = 8000
    log_level: str = "INFO"

    # PostgreSQL + pgvector
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "citegraph"
    postgres_password: str = "citegraph_dev_pwd"
    postgres_db: str = "citegraph_rag"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600

    # LLM Routing (Fast vs Strong)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_fast_model: str = "deepseek-chat"
    llm_strong_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2

    # Embedding & Reranker
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    rerank_api_key: str = ""
    rerank_base_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Retrieval & CRAG hyper-parameters
    parent_chunk_tokens: int = 1200
    child_chunk_tokens: int = 300
    retrieval_top_k_recall: int = 20
    retrieval_top_k_final: int = 5
    rrf_k: int = 60
    crag_max_retries: int = 1
    crag_relevance_threshold: float = 0.45

    @property
    def async_database_url(self) -> str:
        pwd = quote_plus(self.postgres_password)
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
