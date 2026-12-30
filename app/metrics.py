import math
import threading
import time
from collections import defaultdict, deque

WINDOW = 1000   # keep the most recent N latency samples per endpoint/stage


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile on an already-sorted list."""
    rank = max(1, math.ceil(p / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def latency_stats(values) -> dict:
    if not values:
        return {"samples": 0}
    s = sorted(values)
    return {
        "samples": len(s),
        "avg_ms": round(sum(s) / len(s), 1),
        "p50_ms": round(percentile(s, 50), 1),
        "p95_ms": round(percentile(s, 95), 1),
        "max_ms": round(s[-1], 1),
    }


class MetricsRegistry:
    def __init__(self, window: int = WINDOW):
        self._window = window
        self._lock = threading.Lock()   # FastAPI runs sync endpoints in many threads
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._started = time.time()
            self._total = 0
            self._errors_5xx = 0
            self._errors_4xx = 0
            self._counts = defaultdict(lambda: {"requests": 0, "errors_5xx": 0})
            self._latencies = defaultdict(lambda: deque(maxlen=self._window))
            self._stages = defaultdict(lambda: deque(maxlen=self._window))
            self._recent = deque()      # timestamps of the last 60 s

    def record_request(self, endpoint: str, latency_ms: float, status: int) -> None:
        with self._lock:
            now = time.time()
            self._total += 1
            self._counts[endpoint]["requests"] += 1
            if status >= 500:
                self._errors_5xx += 1
                self._counts[endpoint]["errors_5xx"] += 1
            elif status >= 400:
                self._errors_4xx += 1
            else:
                # latency percentiles describe *successful* requests only,
                # otherwise instant 404/422 responses would drag them down
                self._latencies[endpoint].append(latency_ms)
            self._recent.append(now)
            while self._recent and self._recent[0] < now - 60:
                self._recent.popleft()

    def record_stages(self, timings: dict) -> None:
        with self._lock:
            for name, value in timings.items():
                if value is not None:
                    self._stages[name].append(value)

    def snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            uptime = max(now - self._started, 1e-9)
            recent = sum(1 for t in self._recent if t >= now - 60)
            return {
                "uptime_s": round(uptime, 1),
                "overall": {
                    "total_requests": self._total,
                    "errors_5xx": self._errors_5xx,
                    "errors_4xx": self._errors_4xx,
                    "error_rate_5xx": round(self._errors_5xx / self._total, 4)
                    if self._total else 0.0,
                    "throughput_rps_lifetime": round(self._total / uptime, 3),
                    "throughput_rps_last_60s": round(recent / min(60, uptime), 3),
                },
                "endpoints": {
                    ep: {**c, "latency": latency_stats(self._latencies[ep])}
                    for ep, c in self._counts.items()
                },
                "stages": {name: latency_stats(vals)
                           for name, vals in self._stages.items()},
            }


metrics = MetricsRegistry()   # single shared instance (module-level singleton)