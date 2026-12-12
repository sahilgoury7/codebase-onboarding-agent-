"""Explicit Gemini Embedding wrapper with batching and 429 exponential backoff."""

from collections.abc import Callable
import logging
import random
import re
import time
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_DELAY_SEC = 1.0
MAX_SERVER_RETRY_DELAY_SEC = 65.0
# Keep every HTTP batch safely below Gemini Free Tier's 30,000 TPM ceiling.
# Code tokenizes densely (~2.5-3 chars/token), so we estimate conservatively at // 3.
DEFAULT_MAX_TOKENS_PER_BATCH = 8000
RETRY_IN_PATTERN = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _is_retryable_error(exc: Exception) -> bool:
    """Return True only for transient rate-limit (429) or 5xx server errors."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in {429, 500, 502, 503, 504}:
            return True
    message = str(exc).lower()
    return "429" in message or "resource_exhausted" in message or "rate limit" in message


def _extract_server_retry_delay(exc: Exception) -> float | None:
    """Parse provider-suggested retry delay (e.g. 'Please retry in 37.1s') if present."""
    match = RETRY_IN_PATTERN.search(str(exc))
    if not match:
        return None
    return min(float(match.group(1)), MAX_SERVER_RETRY_DELAY_SEC)


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma-compatible Gemini API embedding function (keeps local RAM < 50 MB).

    Passing an explicit EmbeddingFunction prevents ChromaDB from silently
    downloading and running its local ONNX model on CPU.
    """

    def __init__(
        self,
        model: str | None = None,
        batch_size: int | None = None,
        max_tokens_per_batch: int = DEFAULT_MAX_TOKENS_PER_BATCH,
        output_dimensionality: int | None = 768,
        api_key: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_sec: float = DEFAULT_BASE_DELAY_SEC,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.max_tokens_per_batch = max_tokens_per_batch
        # 768-dim Matryoshka vectors cut disk/HNSW RAM by 4x vs 3072-dim on 8 GB machines.
        self.output_dimensionality = output_dimensionality
        self.max_retries = max_retries
        self.base_delay_sec = base_delay_sec
        self._sleep = sleep_fn

        resolved_key = api_key or settings.gemini_api_key.get_secret_value()
        self._client = client if client is not None else genai.Client(api_key=resolved_key)

    @staticmethod
    def name() -> str:
        """Unique identifier used by ChromaDB when persisting collection config."""
        return "gemini-api-embedding"

    def default_space(self) -> Space:
        """Use cosine distance by default because direction matters more than magnitude."""
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        """Return non-secret configuration for ChromaDB metadata serialization."""
        return {
            "model": self.model,
            "batch_size": self.batch_size,
            "output_dimensionality": self.output_dimensionality,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "GeminiEmbeddingFunction":
        """Reconstruct the embedding function using `.env` credentials at runtime."""
        return GeminiEmbeddingFunction(
            model=config.get("model"),
            batch_size=config.get("batch_size"),
            output_dimensionality=config.get("output_dimensionality", 768),
        )

    def _embed_batch_with_retry(
        self,
        batch: list[str],
        task_type: str,
    ) -> list[list[float]]:
        """Call Gemini `embed_content` for one batch with jittered exponential backoff."""
        embed_config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.output_dimensionality,
        )

        for attempt in range(self.max_retries):
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=embed_config,
                )
                return [list(item.values) for item in response.embeddings]
            except Exception as exc:
                is_last_attempt = attempt >= self.max_retries - 1
                if not _is_retryable_error(exc) or is_last_attempt:
                    raise

                # Honor provider retry-delay hints (e.g. 30k TPM reset windows) when available.
                suggested = _extract_server_retry_delay(exc)
                if suggested is not None:
                    delay = min(suggested + random.uniform(0.5, 1.5), MAX_SERVER_RETRY_DELAY_SEC)
                else:
                    delay = self.base_delay_sec * (2**attempt) + random.uniform(0.0, 0.5)
                logger.warning(
                    "Gemini embedding rate-limited/transient error (attempt %d/%d); "
                    "retrying in %.2fs: %s",
                    attempt + 1,
                    self.max_retries,
                    delay,
                    exc,
                )
                self._sleep(delay)

        raise RuntimeError("Unreachable: retry loop exhausted without raising.")

    def _iter_token_aware_batches(self, texts: Documents) -> list[list[str]]:
        """Group texts respecting both `batch_size` and `max_tokens_per_batch`."""
        batches: list[list[str]] = []
        current_batch: list[str] = []
        current_tokens = 0

        for text in texts:
            est_tokens = max(1, len(text) // 3)
            exceeds_count = len(current_batch) >= self.batch_size
            exceeds_tokens = current_batch and (current_tokens + est_tokens > self.max_tokens_per_batch)
            if exceeds_count or exceeds_tokens:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.append(text)
            current_tokens += est_tokens

        if current_batch:
            batches.append(current_batch)
        return batches

    def _embed_texts(self, texts: Documents, task_type: str) -> Embeddings:
        """Split inputs into token-safe batches (`<= 20` chunks, `<= 8k` est. tokens)."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for batch in self._iter_token_aware_batches(texts):
            all_vectors.extend(self._embed_batch_with_retry(batch, task_type=task_type))
        return all_vectors  # type: ignore[return-value]

    def __call__(self, input: Documents) -> Embeddings:
        """Embed code chunks for indexing (`RETRIEVAL_DOCUMENT`)."""
        return self._embed_texts(input, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, input: Documents) -> Embeddings:
        """Embed user search queries (`RETRIEVAL_QUERY`) for asymmetric retrieval."""
        return self._embed_texts(input, task_type="RETRIEVAL_QUERY")
