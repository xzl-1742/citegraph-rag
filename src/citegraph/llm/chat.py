"""Async OpenAI-compatible LLM client with fast/strong model routing, retries, and streaming."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from citegraph.core.config import Settings

logger = logging.getLogger(__name__)

ModelTier = Literal["fast", "strong"]


@dataclass
class ChatCompletionResult:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMClient:
    """Routes fast grading/rewrite calls vs strong grounded generation with backoff retries."""

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key or settings.llm_api_key.startswith("your_"):
            raise ValueError(
                "LLM_API_KEY is not configured. Please set it in .env before calling chat LLM."
            )
        self.fast_model = settings.llm_fast_model
        self.strong_model = settings.llm_strong_model
        self.max_retries = settings.llm_max_retries
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )

    def resolve_model(self, tier: ModelTier) -> str:
        return self.fast_model if tier == "fast" else self.strong_model

    async def close(self) -> None:
        await self._client.close()

    async def complete(
        self,
        messages: list[dict[str, str]],
        tier: ModelTier = "fast",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ChatCompletionResult:
        """Execute a non-streaming chat completion with exponential backoff on 429/5xx/timeout."""
        model = self.resolve_model(tier)
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                content = (resp.choices[0].message.content or "").strip()
                usage = resp.usage
                return ChatCompletionResult(
                    content=content,
                    model=model,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                )
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code not in (429, 500, 502, 503, 504):
                    raise
                last_exc = exc

            if attempt < self.max_retries:
                delay = 2**attempt
                logger.warning(
                    "LLM complete (%s) failed attempt %d/%d: %s; retrying in %ds",
                    model,
                    attempt + 1,
                    self.max_retries,
                    last_exc,
                    delay,
                )
                await asyncio.sleep(delay)

        raise RuntimeError(f"LLM completion failed after retries: {last_exc}") from last_exc

    async def stream(
        self,
        messages: list[dict[str, str]],
        tier: ModelTier = "strong",
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncGenerator[tuple[str, ChatCompletionResult | None], None]:
        """Yield `(delta_text, None)` chunks, then a final `("", ChatCompletionResult)` with usage."""
        model = self.resolve_model(tier)
        full_chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        stream_resp = await self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream_resp:
            if chunk.usage is not None:
                prompt_tokens = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                total_tokens = int(getattr(chunk.usage, "total_tokens", 0) or 0)
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    full_chunks.append(delta)
                    yield delta, None

        full_text = "".join(full_chunks)
        yield "", ChatCompletionResult(
            content=full_text,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
