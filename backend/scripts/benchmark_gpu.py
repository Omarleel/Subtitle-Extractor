"""Reproducible GPU benchmark; original media is read without transcoding."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from subextract.adapters.ocr import PaddleFactory
from subextract.adapters.profile_store import runtime_metadata, write_profile
from subextract.adapters.video import PyAVVideo
from subextract.application.extract import ExtractSubtitles
from subextract.application.profiling import Profiler, profiling
from subextract.domain.models import Options, Region
from subextract.domain.srt import render


class LimitedVideo(PyAVVideo):
    def __init__(self, seconds, *, tail=False):
        self.limit_ms = round(seconds * 1000)
        self.tail = tail
        self.start_ms = 0

    def info(self, path):
        info = super().info(path)
        if self.tail:
            self.start_ms = max(0, round(info.duration * 1000) - self.limit_ms)
            return info
        return replace(info, duration=min(info.duration, self.limit_ms / 1000))

    def frames(self, *args):
        stream = super().frames(*args, start_ms=self.start_ms)
        try:
            for frame in stream:
                if frame.ms >= self.start_ms + self.limit_ms:
                    break
                yield replace(frame, end_ms=min(frame.end_ms, self.start_ms + self.limit_ms))
        finally:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--tail', action='store_true', help='Benchmark the last --seconds, keeping source timestamps')
    parser.add_argument('--no-prefetch', action='store_true', help='Disable GPU video read-ahead for A/B comparisons')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--region', type=float, nargs=4, default=[.05, .65, .9, .3])
    parser.add_argument('--interval-ms', type=int, default=100)
    parser.add_argument('--model', choices=['small', 'medium', 'english'], default='small')
    parser.add_argument('--reference', type=Path, help='Previous cues JSON; require exact equality')
    args = parser.parse_args()
    if not args.video.is_file() or args.seconds <= 0 or args.repeats < 1:
        parser.error('Require an existing video, positive seconds and at least one repetition')
    opts = Options(Region(*args.region), interval_ms=args.interval_ms, model=args.model, device='gpu:0')
    reference = json.loads(args.reference.read_text('utf-8')) if args.reference else None
    extractor = ExtractSubtitles(LimitedVideo(args.seconds, tail=args.tail), PaddleFactory(), prefetch_gpu=not args.no_prefetch)
    args.output.mkdir(parents=True, exist_ok=True)
    for repetition in range(args.repeats):
        profiler = Profiler({'options': asdict(opts), 'seconds': args.seconds, 'tail': args.tail, 'prefetch_gpu': not args.no_prefetch,
                             'repetition': repetition, 'runtime': runtime_metadata()})
        profiler.start()
        status = 'failed'
        error_type = None
        try:
            with profiling(profiler), profiler.span('job'):
                cues = extractor.run(args.video, opts, lambda *args: None, lambda: False)
            status = 'completed'
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            profiler.finish(status, error_type)
            report = profiler.snapshot()
            write_profile(args.output / f'profile-{repetition}.json', report)
        values = [asdict(cue) for cue in cues]
        (args.output / f'cues-{repetition}.json').write_text(
            json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.output / f'result-{repetition}.srt').write_text(render(cues), encoding='utf-8')
        if reference is not None and reference != values:
            raise RuntimeError('Output differs from reference, including timestamps or confidence')
        print(json.dumps({'repetition': repetition, 'elapsed_ms': report['elapsed_ms'],
                          'frames': report['counters'].get('frames.processed', 0),
                          'cues': len(cues), 'reference_equal': True if reference is not None else None}), flush=True)


if __name__ == '__main__':
    main()
