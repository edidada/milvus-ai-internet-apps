"""Embedding providers. The built-in hashing embedder is dependency-free and offline."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from milvus_ai_apps.http_json import JsonTransport, post_json

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize English words and CJK characters/bigrams for hashing and lexical scoring."""

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        chunk = match.group(0)
        if chunk[0].isascii():
            tokens.append(chunk)
        else:
            tokens.extend(chunk)
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic signed feature-hashing embedder.

    It produces unit-norm vectors from token counts and needs no model download or
    network access, which keeps local development and CI hermetic. Production
    deployments can inject any ``Embedder`` implementation (for example a BGE or
    OpenAI-compatible model) as long as ``dim`` matches the Milvus collection.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        counts = Counter(tokenize(text))
        if not counts:
            counts = Counter([text.strip().lower() or "<empty>"])
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vector[index] += sign * float(count)

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dim] = 1.0
            norm = 1.0
        return [value / norm for value in vector]


class OpenAICompatibleEmbedder:
    """Embedder adapter for OpenAI-compatible ``POST /embeddings`` services.

    Works with OpenAI, vLLM, Xinference, TEI gateways and other compatible
    endpoints. ``dim`` is configured explicitly so the Milvus collection schema
    is deterministic and validated before ingestion.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        timeout: float = 30.0,
        batch_size: int = 64,
        transport: JsonTransport | None = None,
    ) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dim = dim
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.batch_size = batch_size
        self._transport = transport

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, headers, payload)
        return post_json(url, headers, payload, timeout=self.timeout)

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = self._post(
            f"{self.base_url}/embeddings",
            headers,
            {"model": self.model, "input": list(texts)},
        )
        entries = response.get("data")
        if not isinstance(entries, list) or len(entries) != len(texts):
            actual = len(entries) if isinstance(entries, list) else "non-list"
            raise RuntimeError(
                "embedding endpoint returned an unexpected number of vectors: "
                f"expected {len(texts)}, got {actual}"
            )
        try:
            ordered = sorted(entries, key=lambda item: int(item.get("index", 0)))
            vectors = [[float(value) for value in item["embedding"]] for item in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("embedding endpoint returned malformed vectors") from exc
        for vector in vectors:
            if len(vector) != self.dim:
                raise RuntimeError(
                    f"embedding dimension mismatch: expected {self.dim}, got {len(vector)}"
                )
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[offset : offset + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]