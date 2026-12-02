from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable
from .ports import VideoReader, RecognizerFactory
from .profiling import get_profiler
from .prefetch import prefetch
from ..domain.models import Options, Reading, Cue
from ..domain.timeline import Timeline

class Cancelled(Exception): pass

class ExtractSubtitles:
    def __init__(self, video: VideoReader, factory: RecognizerFactory, *, prefetch_gpu: bool = True, color_filter_factory=None):
        self.video=video; self.factory=factory
        self.prefetch_gpu = prefetch_gpu
        self.color_filter_factory = color_filter_factory

    def run(self, path: Path, opts: Options, progress: Callable[[float,str,int],None], cancelled: Callable[[],bool]) -> list[Cue]:
        profiler = get_profiler()
        with profiler.span('video_info'):
            info=self.video.info(path)
        if profiler.enabled:
            profiler.annotate(video=asdict(info))
        with profiler.span('progress'):
            progress(0,'Cargando modelo OCR (la primera vez puede descargar archivos)',0)
        with profiler.span('model_acquire'):
            ocr=self.factory.create(opts.model,opts.device)
        if opts.color_mode != 'off' and self.color_filter_factory is not None:
            progress(0,'Muestreando color del subtítulo objetivo',0)
            with profiler.span('color_sample'):
                ocr = self.color_filter_factory(self.video, path, opts, ocr)
        timeline=Timeline(opts.confirmations,opts.similarity,opts.interval_ms==0)
        end=0; last_report=-1000; frames=0
        stream=self.video.frames(path,opts.region,opts.interval_ms)
        if self.prefetch_gpu and opts.device.startswith('gpu:'):
            stream=prefetch(stream)
        try:
            for frame in profiler.iterate('video_next', stream):
                if cancelled(): raise Cancelled()
                with profiler.span('ocr'):
                    reading=ocr.recognize(frame.pixels)
                with profiler.span('confidence_filter'):
                    if reading.confidence<opts.min_confidence:
                        profiler.increment('readings.below_threshold')
                        reading=Reading()
                with profiler.span('timeline_feed'):
                    timeline.feed(frame.ms,reading)
                end=max(end,frame.end_ms); frames+=1
                profiler.increment('frames.processed')
                if frame.ms-last_report>=500:
                    with profiler.span('progress'):
                        progress(min(.99,frame.ms/max(1,info.duration*1000)),'Reconociendo subtítulos',frames)
                    last_report=frame.ms
        finally:
            close=getattr(stream,'close',None)
            if close:
                with profiler.span('video_cleanup'):
                    close()
        if cancelled(): raise Cancelled()
        if not frames: raise ValueError('No se pudieron decodificar fotogramas')
        with profiler.span('timeline_finish'):
            raw_cues=timeline.finish(end)
        with profiler.span('apply_offset'):
            cues=[]
            for cue in raw_cues:
                a=max(0,cue.start_ms+opts.offset_ms); b=max(0,cue.end_ms+opts.offset_ms)
                if b>a: cues.append(replace(cue,start_ms=a,end_ms=b))
        profiler.increment('cues.output', len(cues))
        with profiler.span('progress'):
            progress(1,'Completado',frames)
        return cues
