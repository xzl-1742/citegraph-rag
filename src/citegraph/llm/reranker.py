"""Async Cross-Encoder Reranker client (SiliconFlow BAAI/bge-reranker-v2-m3) with graceful fallback."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx

from citegraph.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Ordered `(original_index, relevance_score)` pairs plus degradation telemetry."""

    items: list[tuple[int, float]]
    degraded: bool
    latency_ms: float
    error: str | None = None


class RerankerClient:
    """Cross-Encoder reranker with 8s timeout, 1 retry on transient error, and RRF fallback."""

    def __init__(
        self,
        settings: Settings,
        timeout_seconds: float = 8.0,
        max_retries: int = 1,
    ) -> None:
        self.api_key = settings.rerank_api_key
        self.base_url = settings.rerank_base_url
        self.model = settings.rerank_model
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    async def close(self) -> None:
        await self._client.aclose()

    def _fallback(self, doc_count: int, top_n: int, start: float, reason: str) -> RerankResult:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning("Reranker degraded to RRF order (%s) in %.1fms", reason, latency_ms)
        return RerankResult(
            items=[(i, 0.0) for i in range(min(top_n, doc_count))],
            degraded=True,
            latency_ms=latency_ms,
            error=reason,
        )

    async def rerank(self, query: str, documents: list[str], top_n: int = 5) -> RerankResult:
        """Score `[query, document]` pairs via Cross-Encoder; gracefully fall back on failure."""
        start = time.perf_counter()
        if not documents:
            return RerankResult(items=[], degraded=False, latency_ms=0.0)

        if not self.api_key or self.api_key.startswith("your_"):
            return self._fallback(len(documents), top_n, start, "RERANK_API_KEY not configured")

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(self.base_url, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    results = data.get("results", [])
                    items = [
                        (int(item["index"]), float(item["relevance_score"]))
                        for item in results
                    ]
                    items.sort(key=lambda pair: pair[1], reverse=True)
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    return RerankResult(items=items, degraded=False, latency_ms=latency_ms)

                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in (429, 500, 502, 503, 504):
                    return self._fallback(len(documents), top_n, start, last_err)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                await asyncio.sleep(0.5)

        return self._fallback(len(documents), top_n, start, last_err)
