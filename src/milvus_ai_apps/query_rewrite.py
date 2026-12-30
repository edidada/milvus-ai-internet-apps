"""Optional query rewriting / HyDE adapter backed by OpenAI-compatible chat APIs."""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

from milvus_ai_apps.http_json import JsonTransport, post_json


@runtime_checkable
class QueryRewriter(Protocol):
    def rewrite(self, query: str) -> list[str]: ...


class NoopQueryRewriter:
    def rewrite(self, query: str) -> list[str]:
        return []


class OpenAICompatibleQueryRewriter:
    """Ask a chat model for paraphrases plus a HyDE hypothetical answer.

    The model is prompted to return a JSON array of strings. Parse failures
    degrade gracefully to no additional queries so retrieval still runs with
    the original query.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        variants: int = 3,
        timeout: float = 30.0,
        transport: JsonTransport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if variants < 1:
            raise ValueError("variants must be positive")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.variants = variants
        self.timeout = timeout
        self._transport = transport

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, headers, payload)
        return post_json(url, headers, payload, timeout=self.timeout)

    def rewrite(self, query: str) -> list[str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        system_prompt = (
            "You rewrite search queries for retrieval-augmented generation. "
            f"Return only a JSON array of {self.variants} strings: short paraphrases "
            "of the query plus one concise hypothetical answer sentence (HyDE). "
            "Keep the same language as the query."
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            "temperature": 0.2,
        }
        response = self._post(f"{self.base_url}/chat/completions", headers, payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("query rewriter returned no choices")
        try:
            content = choices[0]["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError("query rewriter returned malformed message") from exc
        variants = self._parse_variants(str(content))
        return [item for item in variants if item and item != query][: self.variants]

    def _parse_variants(self, content: str) -> list[str]:
        text = content.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        parsed: Any | None = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("[")
            end = text.rfind("]")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    parsed = None
        if isinstance(parsed, dict):
            parsed = parsed.get("queries") or parsed.get("variants")
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
        lines = [line.strip(" -\"'").strip() for line in text.splitlines()]
        return [line for line in lines if line and not line.startswith("[")]