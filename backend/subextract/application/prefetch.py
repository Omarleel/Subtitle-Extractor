"""Bounded video read-ahead; the producer owns and closes the source iterator."""

from queue import Full, Queue
from threading import Event, Thread
from typing import Iterable, Iterator, TypeVar

from .profiling import NullProfiler, Profiler, get_profiler, profiling

T = TypeVar('T')
_FRAME, _ERROR, _END = range(3)


def prefetch(values: Iterable[T], capacity: int = 2) -> Iterator[T]:
    if capacity < 1:
        raise ValueError('Prefetch capacity must be positive')
    parent = get_profiler()
    producer = Profiler({'capacity': capacity}) if parent.enabled else NullProfiler()
    queue = Queue(maxsize=capacity)
    stop = Event()

    def put(kind, value=None):
        while not stop.is_set():
            try:
                queue.put((kind, value), timeout=.05)
                return
            except Full:
                continue

    def produce():
        status = 'completed'
        error_type = None
        if producer.enabled:
            producer.start()
        try:
            with profiling(producer):
                source = iter(values)
                try:
                    while not stop.is_set():
                        with producer.span('video_next'):
                            try:
                                value = next(source)
                            except StopIteration:
                                break
                        with producer.span('queue_put'):
                            put(_FRAME, value)
                finally:
                    close = getattr(source, 'close', None)
                    if close:
                        with producer.span('cleanup'):
                            close()
        except BaseException as exc:
            status = 'failed'
            error_type = type(exc).__name__
            put(_ERROR, exc)
        finally:
            if producer.enabled:
                producer.finish('stopped' if stop.is_set() and status != 'failed' else status, error_type)
            put(_END)

    worker = Thread(target=produce, name='subtitle-video-prefetch', daemon=False)
    worker.start()
    try:
        while True:
            kind, value = queue.get()
            if kind == _END:
                break
            if kind == _ERROR:
                raise value
            yield value
    finally:
        stop.set()
        worker.join()
        if producer.enabled:
            report = producer.snapshot()
            # Overlapping worker times cannot be added to consumer self times.
            parent.annotate(video_prefetch=report)
            for name, count in report['counters'].items():
                parent.increment(name, count)
