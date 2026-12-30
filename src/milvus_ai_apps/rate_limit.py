"""Simple in-process per-tenant fixed-window rate limiter."""

from __future__ import annotations

import threading
import time


class FixedWindowRateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute < 0:
            raise ValueError("requests_per_minute must be non-negative")
        self.requests_per_minute = requests_per_minute
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.requests_per_minute == 0:
            return True
        timestamp = time.time() if now is None else now
        window = int(timestamp // 60)
        with self._lock:
            current = self._windows.get(key)
            if current is None or current[0] != window:
                self._windows[key] = (window, 1)
                return True
            if current[1] >= self.requests_per_minute:
                return False
            self._windows[key] = (window, current[1] + 1)
            return True