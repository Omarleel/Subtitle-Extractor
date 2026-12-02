import os
from pathlib import Path
from .adapters.video import PyAVVideo
from .adapters.ocr import PaddleFactory
from .adapters.color_filter import ColorIsolatedRecognizer, ColorSampler, hex_to_bgr
from .adapters.corrector import LlamaCorrector
from .adapters.jobs import LocalJobs
from .adapters.http import build_api
from .application.autocorrect import AutocorrectSubtitles
from .application.extract import ExtractSubtitles

reader=PyAVVideo()
ocr_factory=PaddleFactory()
color_sampler=ColorSampler()

def build_color_recognizer(video, path, opts, ocr):
    if opts.color_mode == 'manual' and opts.color_hex:
        return ColorIsolatedRecognizer(ocr, hex_to_bgr(opts.color_hex), opts.color_tolerance)
    if opts.color_mode == 'auto':
        detected = color_sampler.detect(
            video,
            path,
            opts.region,
            target_language=opts.target_language,
            recognizer=ocr,
            tolerance=opts.color_tolerance,
        )
        if detected is not None:
            return ColorIsolatedRecognizer(ocr, tuple(detected['bgr']), opts.color_tolerance)
    return ocr

video_root=Path(os.getenv('SUBEXTRACT_DATA','data/videos'))
corrector=AutocorrectSubtitles(LlamaCorrector())
jobs=LocalJobs(
    ExtractSubtitles(
        reader,
        ocr_factory,
        prefetch_gpu=os.getenv('SUBEXTRACT_GPU_PREFETCH','1').strip().lower() not in ('0','false','no','off'),
        color_filter_factory=build_color_recognizer,
    ),
    profile_default=os.getenv('SUBEXTRACT_PROFILE','0').strip().lower() in ('1','true','yes','on'),
    profile_dir=Path(os.getenv('SUBEXTRACT_PROFILE_DIR',str(video_root.parent/'profiles'))),
)
app=build_api(reader,jobs,video_root,corrector=corrector,color_sampler=color_sampler,ocr_factory=ocr_factory)
