"""Bound concurrent model work. Queued callers wait; none are dropped."""

from __future__ import annotations

import threading


class Limiter:
    def __init__(self, max_concurrency: int) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.max_concurrency = max_concurrency
        self._condition = threading.Condition()
        self._active = 0
        self._peak = 0
        self._closed = False

    def __enter__(self) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("engine closed")
            while self._active >= self.max_concurrency:
                self._condition.wait()
                if self._closed:
                    raise RuntimeError("engine closed")
            self._active += 1
            self._peak = max(self._peak, self._active)

    def __exit__(self, *_exc: object) -> None:
        with self._condition:
            self._active -= 1
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def summary(self) -> dict[str, int]:
        with self._condition:
            return {
                "max_concurrency": self.max_concurrency,
                "active": self._active,
                "peak_active": self._peak,
            }
