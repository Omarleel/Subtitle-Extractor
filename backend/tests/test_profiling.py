"""Regression tests for timing attribution, isolation, and extraction parity."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from subextract.adapters.http import build_api
from subextract.adapters.jobs import LocalJobs
from subextract.adapters.ocr import PaddleFactory, PaddleRecognizer
from subextract.adapters.profile_store import write_profile
from subextract.application.extract import Cancelled, ExtractSubtitles
from subextract.application.ports import Frame
from subextract.application.profiling import NullProfiler, Profiler, get_profiler, profiling
from subextract.domain.models import Options, Reading, Region, VideoInfo
from subextract.domain.srt import render


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def advance(self, ns):
        self.now += ns


def stages(profiler):
    return {stage['name']: stage for stage in profiler.snapshot()['stages']}


def test_nested_times_queue_errors_and_frozen_snapshot():
    clock = Clock()
    profiler = Profiler({'options': {'model': 'small'}}, clock=clock)
    clock.advance(20_000_000)
    profiler.start()
    with profiler.span('job'):
        clock.advance(2_000_000)
        with profiler.span('ocr'):
            clock.advance(7_000_000)
        with pytest.raises(RuntimeError), profiler.span('decode'):
            clock.advance(3_000_000)
            raise RuntimeError('failure')
        clock.advance(1_000_000)
    profiler.finish('completed')
    report = profiler.snapshot()
    metrics = stages(profiler)
    assert report['queue_ms'] == 20
    assert report['elapsed_ms'] == 13
    assert metrics['job']['total_ms'] == 13
    assert metrics['job']['self_ms'] == 3
    assert metrics['job.decode']['errors'] == 1
    assert sum(s['self_ms'] for s in metrics.values()) == 13
    assert sum(s['self_pct'] for s in metrics.values()) == pytest.approx(100)
    assert [s['name'] for s in report['stages']][0] == 'job.ocr'
    report['metadata']['options']['model'] = 'changed'
    clock.advance(99_000_000)
    assert profiler.snapshot()['elapsed_ms'] == 13
    assert profiler.snapshot()['metadata']['options']['model'] == 'small'
    json.dumps(profiler.snapshot(), allow_nan=False)


def test_histogram_p95_is_an_upper_bound_and_all_calls_are_counted():
    clock = Clock()
    profiler = Profiler(clock=clock)
    profiler.start()
    durations = list(range(1, 101))
    for duration in durations:
        with profiler.span('sample'):
            clock.advance(duration * 1_000)
    profiler.finish('completed')
    metric = stages(profiler)['sample']
    assert metric['calls'] == 100
    assert metric['total_ms'] == sum(durations) / 1000
    assert .095 <= metric['p95_upper_ms'] <= .1
    assert metric['min_ms'] == .001
    assert metric['max_ms'] == .1


def test_lazy_iterator_excludes_consumer_and_counts_exhaustion_without_error():
    clock = Clock()
    profiler = Profiler(clock=clock)

    def source():
        for value in range(2):
            clock.advance(7_000_000)
            yield value
        clock.advance(3_000_000)

    profiler.start()
    for _ in profiler.iterate('decode', source()):
        clock.advance(1_000_000_000)
    profiler.finish('completed')
    metric = stages(profiler)['decode']
    assert metric['total_ms'] == 17
    assert metric['calls'] == 3
    assert metric['errors'] == 0


def test_context_isolation_across_workers_and_exception_reset():
    barrier = Barrier(2)

    def worker(index):
        profiler = Profiler({'worker': index})
        profiler.start()
        with profiling(profiler):
            barrier.wait(timeout=5)
            assert get_profiler() is profiler
            with profiler.span(f'worker_{index}'):
                profiler.increment('processed', index + 1)
            with pytest.raises(ValueError):
                with profiling(NullProfiler()):
                    assert not get_profiler().enabled
                    raise ValueError()
            assert get_profiler() is profiler
        assert not get_profiler().enabled
        profiler.finish('completed')
        return profiler.snapshot()

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(worker, range(2)))
    for index, report in enumerate(reports):
        assert report['counters'] == {'processed': index + 1}
        assert [stage['name'] for stage in report['stages']] == [f'worker_{index}']


def test_snapshots_are_consistent_while_worker_records():
    profiler = Profiler()
    ready = Event()
    resume = Event()

    def worker():
        profiler.start()
        with profiler.span('job'):
            for index in range(100):
                with profiler.span('frame'):
                    profiler.increment('frames.processed')
                if index == 49:
                    ready.set()
                    assert resume.wait(5)
        profiler.finish('completed')

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker)
        try:
            assert ready.wait(5)
            report = profiler.snapshot()
            assert report['status'] == 'running'
            assert report['counters']['frames.processed'] == 50
            assert report['stages'][0]['calls'] == 50
        finally:
            resume.set()
        future.result(timeout=5)
    assert profiler.snapshot()['counters']['frames.processed'] == 100
    assert report['counters']['frames.processed'] == 50


class Video:
    def __init__(self):
        self.closed = False

    def info(self, path):
        return VideoInfo(160, 80, .5, 25)

    def frames(self, path, region, interval_ms):
        try:
            for index, text in enumerate(('', 'Hello\nworld', 'Hello\nworld', '', '')):
                yield Frame(index * 100, (index + 1) * 100, text)
        finally:
            self.closed = True


class Factory:
    def create(self, model, device):
        return self

    def recognize(self, pixels):
        return Reading(pixels, .95) if pixels else Reading()


@pytest.mark.parametrize('interval', [0, 100])
@pytest.mark.parametrize('offset', [-120, 0, 250])
def test_profiling_preserves_cues_srt_and_progress(interval, offset):
    opts = Options(Region(0, 0, 1, 1), interval_ms=interval, offset_ms=offset)
    results = []
    events = []
    for profiler in (NullProfiler(), Profiler()):
        video = Video()
        progress = []
        with profiling(profiler):
            results.append(ExtractSubtitles(video, Factory()).run(
                Path('unused'), opts, lambda *args: progress.append(args), lambda: False,
            ))
        assert video.closed
        events.append(progress)
    assert results[0] == results[1]
    assert render(results[0]).encode('utf-8') == render(results[1]).encode('utf-8')
    assert events[0] == events[1]
    assert profiler.snapshot()['counters']['frames.processed'] == 5


@pytest.mark.parametrize('failure', [Cancelled, RuntimeError])
def test_extraction_closes_video_on_cancel_or_error_with_profiling(failure):
    video = Video()

    class FailingOCR(Factory):
        def recognize(self, pixels):
            raise failure()

    with profiling(Profiler()), pytest.raises(failure):
        ExtractSubtitles(video, FailingOCR()).run(
            Path('unused'), Options(Region(0, 0, 1, 1)), lambda *args: None, lambda: False,
        )
    assert video.closed
    assert not get_profiler().enabled


def test_cached_ocr_uses_current_job_and_times_lazy_prediction():
    clock = Clock()

    class Pipeline:
        def predict(self, pixels):
            clock.advance(50_000_000)
            yield {'rec_texts': ['Hello'], 'rec_scores': [.95],
                   'rec_polys': [[[0, 0], [30, 0], [30, 12], [0, 12]]]}
            clock.advance(5_000_000)

    ocr = PaddleRecognizer.__new__(PaddleRecognizer)
    ocr.pipeline = Pipeline()
    ocr.last_key = None
    ocr.last_read = Reading()
    image = np.zeros((50, 120, 3), dtype=np.uint8)
    first = Profiler(clock=clock)
    with profiling(first):
        reading = ocr.recognize(image)
    second = Profiler(clock=clock)
    with profiling(second):
        cached = ocr.recognize(image.copy())
    assert reading == cached == Reading('Hello', .95)
    assert first.snapshot()['counters']['ocr.inferences'] == 1
    assert stages(first)['predict_next']['total_ms'] == 55
    assert stages(first)['predict_next']['errors'] == 0
    assert second.snapshot()['counters'] == {'ocr.cache_hits': 1}
    assert set(stages(second)) == {'cache_key'}


def test_model_cache_counters_do_not_force_reload(monkeypatch):
    monkeypatch.setattr('subextract.adapters.ocr.PaddleRecognizer', lambda *args: object())
    factory = PaddleFactory()
    with profiling(Profiler()) as cold:
        first = factory.create('small', 'cpu')
    with profiling(Profiler()) as warm:
        second = factory.create('small', 'cpu')
    assert first is second
    assert cold.snapshot()['counters'] == {'model.cache_misses': 1}
    assert warm.snapshot()['counters'] == {'model.cache_hits': 1}


def test_exact_pixel_cache_handles_mutated_buffers_and_shapes():
    class Pipeline:
        calls = 0

        def predict(self, pixels):
            self.calls += 1
            return []

    ocr = PaddleRecognizer.__new__(PaddleRecognizer)
    ocr.pipeline = Pipeline()
    ocr.last_key = None
    ocr.last_read = Reading()
    pixels = np.zeros((100, 100, 3), dtype=np.uint8)
    ocr.recognize(pixels)
    ocr.recognize(pixels.copy())
    assert ocr.pipeline.calls == 1
    pixels[99, 99, 2] = 1
    ocr.recognize(pixels)
    assert ocr.pipeline.calls == 2
    ocr.recognize(pixels.reshape(200, 50, 3))
    assert ocr.pipeline.calls == 3


@pytest.fixture
def jobs_factory():
    instances = []

    def make(extractor=None, **kwargs):
        jobs = LocalJobs(extractor or ExtractSubtitles(Video(), Factory()), **kwargs)
        instances.append(jobs)
        return jobs

    yield make
    for jobs in instances:
        jobs.pool.shutdown(wait=True)


def test_api_profile_opt_in_export_and_disabled_compatibility(tmp_path, jobs_factory):
    jobs = jobs_factory(profile_dir=tmp_path / 'profiles')
    video_id = 'a' * 32
    (tmp_path / video_id).write_bytes(b'video')
    body = {'video_id': video_id, 'region': {'x': 0, 'y': 0, 'w': 1, 'h': 1}}
    with TestClient(build_api(Video(), jobs, tmp_path)) as client:
        plain = client.post('/api/jobs', json=body).json()['id']
        measured = client.post('/api/jobs', json={**body, 'profile': True}).json()['id']
        jobs.pool.shutdown(wait=True)
        assert client.get(f'/api/jobs/{plain}/profile').status_code == 409
        assert client.get('/api/jobs/missing/profile').status_code == 404
        a = client.get(f'/api/jobs/{plain}').json()
        b = client.get(f'/api/jobs/{measured}').json()
        assert a['status'] == b['status'] == 'completed'
        assert a['cues'] == b['cues']
        response = client.get(f'/api/jobs/{measured}/profile')
        assert response.headers['cache-control'] == 'no-store'
        report = response.json()
        assert report['counters']['frames.processed'] == 5
        assert report['status'] == 'completed'
        assert report['metadata']['options']['region'] == body['region']
        assert report == json.loads((tmp_path / 'profiles' / f'{measured}.json').read_text('utf-8'))
        assert 'Hello' not in json.dumps(report)
        assert not (tmp_path / 'profiles' / f'{plain}.json').exists()


@pytest.mark.parametrize('exception,status', [(RuntimeError, 'failed'), (Cancelled, 'cancelled')])
def test_failed_and_cancelled_jobs_keep_partial_profiles(tmp_path, jobs_factory, exception, status):
    class FailingExtractor:
        def run(self, *args):
            with get_profiler().span('attempt'):
                get_profiler().increment('attempted')
                raise exception('sensitive text')

    jobs = jobs_factory(FailingExtractor(), profile_dir=tmp_path)
    key = jobs.start(Path('unused'), Options(Region(0, 0, 1, 1)), 'video', profile=True)
    jobs.pool.shutdown(wait=True)
    assert jobs.get(key)['status'] == status
    report = jobs.get_profile(key)
    assert report['status'] == status
    assert report['counters']['attempted'] == 1
    assert all(stage['errors'] == 1 for stage in report['stages'])
    assert 'sensitive text' not in json.dumps(report)
    assert (tmp_path / f'{key}.json').exists()


def test_queued_cancel_does_not_load_ocr_and_keeps_profile(jobs_factory):
    jobs = jobs_factory(profile_default=True)
    release = Event()
    jobs.pool.submit(release.wait, 5)
    try:
        key = jobs.start(Path('unused'), Options(Region(0, 0, 1, 1)), 'video')
        assert jobs.get_profile(key)['status'] == 'queued'
        jobs.cancel(key)
    finally:
        release.set()
    jobs.pool.shutdown(wait=True)
    assert jobs.get(key)['status'] == 'cancelled'
    assert jobs.get_profile(key)['counters'] == {}
    assert len(jobs.get_profile(key)['stages']) == 1


def test_profile_default_can_be_disabled_per_job(jobs_factory):
    jobs = jobs_factory(profile_default=True)
    key = jobs.start(Path('unused'), Options(Region(0, 0, 1, 1)), 'video', profile=False)
    jobs.pool.shutdown(wait=True)
    assert jobs.get(key)['status'] == 'completed'
    with pytest.raises(ValueError):
        jobs.get_profile(key)


def test_cancellation_during_ocr_closes_stream_and_records_partial_work(jobs_factory):
    started = Event()
    release = Event()
    video = Video()

    class BlockingOCR(Factory):
        def recognize(self, pixels):
            started.set()
            assert release.wait(5)
            return super().recognize(pixels)

    jobs = jobs_factory(ExtractSubtitles(video, BlockingOCR()))
    key = jobs.start(Path('unused'), Options(Region(0, 0, 1, 1)), 'video', profile=True)
    try:
        assert started.wait(5)
        assert jobs.get_profile(key)['status'] == 'running'
        jobs.cancel(key)
    finally:
        release.set()
    jobs.pool.shutdown(wait=True)
    assert video.closed
    assert jobs.get(key)['status'] == 'cancelled'
    assert jobs.get_profile(key)['counters']['frames.processed'] == 1
    assert jobs.get_profile(key)['status'] == 'cancelled'


def test_profile_write_failure_preserves_successful_extraction(monkeypatch, tmp_path, jobs_factory):
    def fail(*args):
        raise OSError('disk full')

    monkeypatch.setattr('subextract.adapters.jobs.write_profile', fail)
    jobs = jobs_factory(profile_dir=tmp_path)
    key = jobs.start(Path('unused'), Options(Region(0, 0, 1, 1)), 'video', profile=True)
    jobs.pool.shutdown(wait=True)
    result = jobs.get(key)
    assert result['status'] == 'completed'
    assert result['cues'][0]['text'] == 'Hello\nworld'
    assert result['profile_error'] == 'OSError'
    assert jobs.get_profile(key)['status'] == 'completed'


def test_atomic_report_failure_preserves_previous_file_and_cleans_temp(monkeypatch, tmp_path):
    destination = tmp_path / 'profile.json'
    write_profile(destination, {'version': 1})

    def fail_replace(source, target):
        assert json.loads(Path(source).read_text('utf-8')) == {'version': 2}
        assert json.loads(Path(target).read_text('utf-8')) == {'version': 1}
        raise OSError('replace denied')

    monkeypatch.setattr('subextract.adapters.profile_store.os.replace', fail_replace)
    with pytest.raises(OSError):
        write_profile(destination, {'version': 2})
    assert json.loads(destination.read_text('utf-8')) == {'version': 1}
    assert list(tmp_path.iterdir()) == [destination]
