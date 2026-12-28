"""Thread-safe in-process metrics. They reset when the process restarts."""

import threading


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0
        self._successful = 0
        self._latency_sum_ms = 0.0
        self._latency_max_ms = 0.0

    def record(self, success: bool, latency_ms: float) -> None:
        with self._lock:
            self._total += 1
            self._successful += int(success)
            self._latency_sum_ms += latency_ms
            self._latency_max_ms = max(self._latency_max_ms, latency_ms)

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            average = self._latency_sum_ms / self._total if self._total else 0.0
            return {
                "total_requests": self._total,
                "successful_predictions": self._successful,
                "failed_requests": self._total - self._successful,
                "average_latency_ms": average,
                "max_latency_ms": self._latency_max_ms,
            }
