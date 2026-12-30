"""Small JSON-over-HTTP transport helpers for third-party model APIs."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

JsonTransport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 30.0,
) -> dict[str, Any]:
    """POST JSON and return the decoded object, raising a concise RuntimeError."""

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from model endpoint: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"failed to reach model endpoint: {exc.reason}") from exc
    try:
        decoded = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("model endpoint returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise RuntimeError("model endpoint returned a non-object JSON payload")
    return decoded