from typing import Protocol, Iterator, Any
from dataclasses import dataclass
from pathlib import Path
from ..domain.models import Region, Reading, VideoInfo, Cue

@dataclass(frozen=True)
class Frame:
    ms: int
    end_ms: int
    pixels: Any

class VideoReader(Protocol):
    def info(self, path: Path) -> VideoInfo: ...
    def frames(self, path: Path, region: Region, interval_ms: int) -> Iterator[Frame]: ...

class TextRecognizer(Protocol):
    def recognize(self, pixels: Any) -> Reading: ...

class RecognizerFactory(Protocol):
    def create(self, model: str, device: str) -> TextRecognizer: ...

class SubtitleCorrector(Protocol):
    def correct(self, cues: list[Cue], target_language: str) -> list[Cue]: ...
