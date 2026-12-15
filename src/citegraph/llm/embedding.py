"""Async batched Embedding client (OpenAI-compatible, default SiliconFlow BAAI/bge-m3)."""

from __future__ import annotations

import asyncio
import logging

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from citegraph.core.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Async batched embedding wrapper with semaphore concurrency limiting and backoff retries."""

    def __init__(
        self,
        settings: Settings,
        batch_size: int = 16,
        max_concurrency: int = 3,
        max_retries: int = 4,
        max_chars_per_text: int = 6000,
    ) -> None:
        if not settings.embedding_api_key or settings.embedding_api_key.startswith("your_"):
            raise ValueError(
                "EMBEDDING_API_KEY is not configured. Please set it in .env before embedding."
            )
        self.model = settings.embedding_model
        self.expected_dim = settings.embedding_dim
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.max_chars_per_text = max_chars_per_text
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client = AsyncOpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            timeout=60.0,
        )

    async def close(self) -> None:
        await self._client.close()

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        sanitized = [t[: self.max_chars_per_text] if t.strip() else " " for t in batch]
        async with self._semaphore:
            last_exc: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await self._client.embeddings.create(
                        model=self.model,
                        input=sanitized,
                    )
                    items = sorted(resp.data, key=lambda x: x.index)
                    vectors = [item.embedding for item in items]
                    if vectors and len(vectors[0]) != self.expected_dim:
                        raise ValueError(
                            f"Embedding dim mismatch: expected {self.expected_dim}, "
                            f"got {len(vectors[0])} from {self.model}"
                        )
                    return vectors
                except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                    last_exc = exc
                except APIStatusError as exc:
                    if exc.status_code not in (429, 500, 502, 503, 504):
                        raise
                    last_exc = exc

                if attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Embedding batch failed (attempt %d/%d): %s; retrying in %ds",
                        attempt + 1,
                        self.max_retries,
                        last_exc,
                        delay,
                    )
                    await asyncio.sleep(delay)

            raise RuntimeError(f"Embedding batch failed after retries: {last_exc}") from last_exc

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts concurrently in batches, preserving exact input order."""
        if not texts:
            return []
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        results = await asyncio.gather(*(self._embed_batch(b) for b in batches))
        return [vec for batch_vecs in results for vec in batch_vecs]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        vectors = await self.embed_texts([query])
        return vectors[0]
