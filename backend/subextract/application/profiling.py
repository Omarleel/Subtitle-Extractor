"""Bounded, per-job wall-clock profiling with no external dependencies.

A collector has one writer (the job worker) and may have concurrent snapshot
readers. Context-local activation keeps cached adapters independent of jobs.
Never leave a span open across a generator yield: use ``iterate`` instead.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter_ns
from typing import Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")


class _NoSpan:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


_NO_SPAN = _NoSpan()


class NullProfiler:
    """Disabled path: no clocks, locks, samples, or report allocations."""

    enabled = False

    def span(self, name: str):
        return _NO_SPAN

    def increment(self, name: str, value: int = 1) -> None:
        pass

    def annotate(self, **values) -> None:
        pass

    def iterate(self, name: str, values: Iterable[T]) -> Iterator[T]:
        return iter(values)


@dataclass
class _Stats:
    calls: int = 0
    errors: int = 0
    total_ns: int = 0
    self_ns: int = 0
    min_ns: int | None = None
    max_ns: int = 0
    # Fixed logarithmic histogram, not an unbounded list of frame timings.
    buckets: list[int] = field(default_factory=lambda: [0] * 64)

    def add(self, elapsed: int, own: int, failed: bool) -> None:
        self.calls += 1
        self.errors += int(failed)
        self.total_ns += elapsed
        self.self_ns += own
        self.min_ns = elapsed if self.min_ns is None else min(self.min_ns, elapsed)
        self.max_ns = max(self.max_ns, elapsed)
        self.buckets[min(63, elapsed.bit_length())] += 1

    def report(self, elapsed_ns: int) -> dict:
        target = (95 * self.calls + 99) // 100
        cumulative = 0
        upper = 0
        for index, count in enumerate(self.buckets):
            cumulative += count
            if cumulative >= target:
                upper = min(self.max_ns, (1 << index) - 1)
                if index == 63:
                    upper = self.max_ns
                break
        return {
            "calls": self.calls,
            "errors": self.errors,
            "total_ms": self.total_ns / 1_000_000,
            "self_ms": self.self_ns / 1_000_000,
            "mean_ms": self.total_ns / self.calls / 1_000_000,
            "min_ms": (self.min_ns or 0) / 1_000_000,
            "max_ms": self.max_ns / 1_000_000,
            "p95_upper_ms": upper / 1_000_000,
            "self_pct": 100 * self.self_ns / elapsed_ns if elapsed_ns else 0.0,
        }


class _Span:
    __slots__ = ("profiler", "name", "path", "start", "children_ns")

    def __init__(self, profiler: "Profiler", name: str):
        self.profiler = profiler
        self.name = name
        self.children_ns = 0

    def __enter__(self):
        stack = self.profiler._stack
        self.path = f"{stack[-1].path}.{self.name}" if stack else self.name
        stack.append(self)
        self.start = self.profiler._clock()
        return self

    def __exit__(self, exc_type, exc, traceback):
        elapsed = max(0, self.profiler._clock() - self.start)
        stack = self.profiler._stack
        stack.pop()
        if stack:
            stack[-1].children_ns += elapsed
        with self.profiler._lock:
            stats = self.profiler._stages.get(self.path)
            if stats is None:
                stats = self.profiler._stages[self.path] = _Stats()
            stats.add(elapsed, max(0, elapsed - self.children_ns), exc_type is not None)
        return False


class Profiler:
    enabled = True

    def __init__(self, metadata: dict | None = None, *, clock: Callable[[], int] = perf_counter_ns):
        self._clock = clock
        self._lock = Lock()
        self._stack: list[_Span] = []
        self._stages: dict[str, _Stats] = {}
        self._counters: dict[str, int] = {}
        self._metadata = deepcopy(metadata or {})
        self._queued_ns = clock()
        self._started_ns: int | None = None
        self._finished_ns: int | None = None
        self._status = "queued"
        self._error_type: str | None = None
        self._created_at = datetime.now(timezone.utc).isoformat()

    def start(self) -> None:
        with self._lock:
            self._started_ns = self._clock()
            self._status = "running"

    def finish(self, status: str, error_type: str | None = None) -> None:
        with self._lock:
            self._finished_ns = self._clock()
            self._status = status
            self._error_type = error_type

    def span(self, name: str) -> _Span:
        return _Span(self, name)

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def annotate(self, **values) -> None:
        with self._lock:
            self._metadata.update(deepcopy(values))

    def iterate(self, name: str, values: Iterable[T]) -> Iterator[T]:
        iterator = iter(values)
        while True:
            with self.span(name):
                try:
                    value = next(iterator)
                except StopIteration:
                    return  # Exhaustion costs time but is not an error.
            yield value

    def snapshot(self) -> dict:
        """Detached, atomic snapshot; only completed spans enter the aggregates."""
        with self._lock:
            now = self._finished_ns if self._finished_ns is not None else self._clock()
            started = self._started_ns
            elapsed = max(0, now - started) if started is not None else 0
            queue = max(0, (started if started is not None else now) - self._queued_ns)
            stages = [
                {"name": name, **stats.report(elapsed)}
                for name, stats in self._stages.items()
            ]
            stages.sort(key=lambda stage: (-stage["self_ms"], stage["name"]))
            frames = self._counters.get("frames.processed", 0)
            return {
                "schema_version": 1,
                "created_at": self._created_at,
                "status": self._status,
                "error_type": self._error_type,
                "clock": "perf_counter_ns",
                "timing": "host_wall_time",
                "percentile_method": "log2_histogram_upper_bound_ns",
                "queue_ms": queue / 1_000_000,
                "elapsed_ms": elapsed / 1_000_000,
                "frames_per_second": frames * 1_000_000_000 / elapsed if elapsed else 0.0,
                "metadata": deepcopy(self._metadata),
                "counters": dict(self._counters),
                "stages": stages,
            }


_CURRENT: ContextVar[Profiler | NullProfiler] = ContextVar("subtitle_profiler", default=NullProfiler())


def get_profiler() -> Profiler | NullProfiler:
    return _CURRENT.get()


@contextmanager
def profiling(profiler: Profiler | NullProfiler):
    token = _CURRENT.set(profiler)
    try:
        yield profiler
    finally:
        _CURRENT.reset(token)
