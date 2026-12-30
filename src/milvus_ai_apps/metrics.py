"""Lightweight in-process Prometheus metrics for the HTTP layer."""

from __future__ import annotations

import threading
from collections import defaultdict


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._request_counts: dict[tuple[str, str, str], int] = defaultdict(int)
        self._duration_sums: dict[tuple[str, str], float] = defaultdict(float)
        self._duration_counts: dict[tuple[str, str], int] = defaultdict(int)

    def observe(self, method: str, route: str, status: int, duration_ms: float) -> None:
        with self._lock:
            self._request_counts[(method, route, str(status))] += 1
            self._duration_sums[(method, route)] += duration_ms
            self._duration_counts[(method, route)] += 1

    def render(self) -> str:
        with self._lock:
            request_counts = dict(self._request_counts)
            duration_sums = dict(self._duration_sums)
            duration_counts = dict(self._duration_counts)
        lines = [
            "# HELP milvus_ai_apps_http_requests_total Total HTTP requests.",
            "# TYPE milvus_ai_apps_http_requests_total counter",
        ]
        for (method, route, status), count in sorted(request_counts.items()):
            labels = (
                f'method="{_escape_label(method)}",'
                f'route="{_escape_label(route)}",'
                f'status="{_escape_label(status)}"'
            )
            lines.append(f"milvus_ai_apps_http_requests_total{{{labels}}} {count}")
        lines.extend(
            [
                (
                    "# HELP milvus_ai_apps_http_request_duration_ms_sum "
                    "Total request duration in milliseconds."
                ),
                "# TYPE milvus_ai_apps_http_request_duration_ms_sum counter",
            ]
        )
        for (method, route), total in sorted(duration_sums.items()):
            labels = (
                f'method="{_escape_label(method)}",'
                f'route="{_escape_label(route)}"'
            )
            lines.append(
                f"milvus_ai_apps_http_request_duration_ms_sum{{{labels}}} {total:.3f}"
            )
        lines.extend(
            [
                "# HELP milvus_ai_apps_http_request_duration_ms_count Total observed requests.",
                "# TYPE milvus_ai_apps_http_request_duration_ms_count counter",
            ]
        )
        for (method, route), count in sorted(duration_counts.items()):
            labels = (
                f'method="{_escape_label(method)}",'
                f'route="{_escape_label(route)}"'
            )
            lines.append(
                f"milvus_ai_apps_http_request_duration_ms_count{{{labels}}} {count}"
            )
        return "\n".join(lines) + "\n"