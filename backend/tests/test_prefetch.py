from pathlib import Path
from threading import Event, current_thread

import pytest

from subextract.application.prefetch import prefetch
from subextract.application.profiling import Profiler, profiling, get_profiler
from subextract.application.extract import ExtractSubtitles, Cancelled
from subextract.application.ports import Frame
from subextract.domain.models import Options, Reading, Region, VideoInfo


def test_order_and_thread_local_profile():
    parent = Profiler()
    parent.start()
    owners = []

    def source():
        owners.append(current_thread().ident)
        assert get_profiler() is not parent
        for index in range(10):
            get_profiler().increment('frames.decoded')
            yield index

    with profiling(parent), parent.span('consumer'):
        assert list(prefetch(source())) == list(range(10))
    parent.finish('completed')
    report = parent.snapshot()
    assert owners[0] != current_thread().ident
    assert report['counters']['frames.decoded'] == 10
    assert report['metadata']['video_prefetch']['status'] == 'completed'
    assert {s['name'] for s in report['stages']} == {'consumer'}


def test_early_close_unblocks_full_queue_and_closes_on_owner_thread():
    closed = Event()
    read_ahead = Event()
    visited = []
    owner = []

    def source():
        owner.append(current_thread().ident)
        try:
            for index in range(100):
                visited.append(index)
                if index == 3:
                    read_ahead.set()
                yield index
        finally:
            assert current_thread().ident == owner[0]
            closed.set()

    stream = prefetch(source(), capacity=2)
    assert next(stream) == 0
    assert read_ahead.wait(5)
    stream.close()
    assert closed.is_set()
    assert len(visited) <= 4  # yielded + bounded queue + producer's current item


def test_source_exception_propagates_after_queued_frames():
    closed = Event()

    def source():
        try:
            yield 1
            yield 2
            raise RuntimeError('decode failed')
        finally:
            closed.set()

    stream = prefetch(source())
    assert next(stream) == 1
    assert next(stream) == 2
    with pytest.raises(RuntimeError, match='decode failed'):
        next(stream)
    assert closed.is_set()


def test_empty_and_invalid_capacity():
    assert list(prefetch([])) == []
    with pytest.raises(ValueError):
        list(prefetch([], capacity=0))


def test_close_failure_propagates_and_keeps_failed_worker_profile():
    def source():
        try:
            yield 1
        finally:
            raise OSError('close failed')

    parent = Profiler()
    with profiling(parent):
        with pytest.raises(OSError, match='close failed'):
            list(prefetch(source()))
    assert parent.snapshot()['metadata']['video_prefetch']['status'] == 'failed'


@pytest.mark.parametrize('cancel', [False, True])
def test_gpu_extraction_equivalence_and_cleanup(cancel):
    class Video:
        closed = False

        def info(self, path):
            return VideoInfo(100, 100, .4, 25)

        def frames(self, *args):
            try:
                for index, text in enumerate(['hello', 'hello', '', '']):
                    yield Frame(index * 100, (index + 1) * 100, text)
            finally:
                self.closed = True

    class OCR:
        def create(self, *args):
            return self

        def recognize(self, pixels):
            return Reading(pixels, .95)

    results = []
    for device in ('cpu', 'gpu:0'):
        video = Video()
        extractor = ExtractSubtitles(video, OCR())
        opts = Options(Region(0, 0, 1, 1), device=device)
        if cancel:
            with pytest.raises(Cancelled):
                extractor.run(Path('unused'), opts, lambda *args: None, lambda: True)
        else:
            results.append(extractor.run(Path('unused'), opts, lambda *args: None, lambda: False))
        assert video.closed
    if not cancel:
        assert results[0] == results[1]
