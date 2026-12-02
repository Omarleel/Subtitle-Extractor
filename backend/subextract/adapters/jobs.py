import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from ..application.extract import Cancelled
from ..application.profiling import NullProfiler, Profiler, profiling
from .profile_store import runtime_metadata, write_profile

logger = logging.getLogger(__name__)


class LocalJobs:
    def __init__(self, extractor, *, profile_default: bool = False, profile_dir: Path | None = None):
        self.extractor = extractor
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = Lock()
        self.jobs = {}
        self.profile_default = profile_default
        self.profile_dir = Path(profile_dir) if profile_dir is not None else None

    def start(self, path, opts, video_id, *, profile: bool | None = None, on_complete=None, post_process=None):
        key = uuid4().hex
        event = Event()
        enabled = self.profile_default if profile is None else profile
        profiler = (
            Profiler({
                'job_id': key,
                'video_id': video_id,
                'options': asdict(opts),
                'runtime': runtime_metadata(),
            })
            if enabled else NullProfiler()
        )
        with self.lock:
            self.jobs[key] = {
                'id': key,
                'video_id': video_id,
                'status': 'queued',
                'progress': 0,
                'message': 'En cola',
                'frames': 0,
                'cues': [],
                'event': event,
                'profiling': enabled,
                'profiler': profiler,
                'profile_error': None,
            }

        def update(**kwargs):
            with self.lock:
                self.jobs[key].update(kwargs)

        def report(fraction, message, frames):
            update(progress=fraction, message=message, frames=frames)

        def work():
            status = 'failed'
            error_type = None
            result = {}
            if enabled:
                profiler.start()
            try:
                with profiling(profiler), profiler.span('job'):
                    if event.is_set():
                        raise Cancelled()
                    update(status='running')
                    with profiler.span('extract'):
                        cues = self.extractor.run(path, opts, report, event.is_set)
                    if post_process is not None and not event.is_set():
                        report(0.99, 'Autocorrigiendo subtítulos con modelo liviano', len(cues))
                        with profiler.span('autocorrect'):
                            cues = post_process(cues)
                    with profiler.span('serialize_cues'):
                        cues_data = [asdict(c) for c in cues]
                        result = {'cues': cues_data, 'progress': 1}
                    if on_complete is not None:
                        try:
                            on_complete(cues_data)
                        except Exception:
                            logger.exception('No se pudo persistir los subtítulos del trabajo %s', key)
                    status = 'completed'
            except Cancelled:
                status = 'cancelled'
                result = {'message': 'Cancelado'}
            except Exception as exc:
                error_type = type(exc).__name__
                result = {'message': f'{error_type}: {exc}'}
            finally:
                if enabled:
                    profiler.finish(status, error_type)
                    if self.profile_dir is not None:
                        try:
                            write_profile(self.profile_dir / f'{key}.json', profiler.snapshot())
                        except Exception as exc:
                            # Observability persistence must not discard extracted cues.
                            logger.exception('No se pudo guardar el perfil del trabajo %s', key)
                            result['profile_error'] = type(exc).__name__
                update(status=status, **result)

        self.pool.submit(work)
        return key

    def get(self, key):
        with self.lock:
            job = self.jobs.get(key)
            if job is None:
                raise KeyError(key)
            return {k: v for k, v in job.items() if k not in ('event', 'profiler')}

    def get_profile(self, key):
        with self.lock:
            profiler = self.jobs[key]['profiler']
        if not profiler.enabled:
            raise ValueError('El profiler no estaba activado para este trabajo')
        return profiler.snapshot()

    def cancel(self, key):
        with self.lock:
            job = self.jobs[key]
            if job['status'] in ('queued', 'running'):
                job['event'].set()
                job['message'] = 'Cancelación solicitada'

    def active_for(self, video_id):
        with self.lock:
            return any(
                job['video_id'] == video_id and job['status'] in ('queued', 'running')
                for job in self.jobs.values()
            )

    def latest_for(self, video_id):
        with self.lock:
            for job in reversed(list(self.jobs.values())):
                if job['video_id'] == video_id and job['status'] in ('queued', 'running'):
                    return {k: v for k, v in job.items() if k not in ('event', 'profiler')}
            return None
