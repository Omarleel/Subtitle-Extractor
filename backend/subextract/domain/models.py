from dataclasses import dataclass
from math import isfinite
import re

_HEX_COLOR = re.compile(r'^#[0-9a-fA-F]{6}$')

SUPPORTED_LANGUAGES: dict[str, str] = {
    'auto': 'Sin filtro (todos los idiomas)',
    'en': 'Inglés',
    'es': 'Español',
    'ja': 'Japonés',
    'zh': 'Chino',
    'ko': 'Coreano',
    'fr': 'Francés',
    'de': 'Alemán',
    'pt': 'Portugués',
    'it': 'Italiano',
}

@dataclass(frozen=True)
class Region:
    x: float
    y: float
    w: float
    h: float
    def __post_init__(self):
        if not all(isfinite(v) for v in (self.x,self.y,self.w,self.h)) or min(self.x,self.y)<0 or min(self.w,self.h)<=0 or self.x+self.w>1.000001 or self.y+self.h>1.000001:
            raise ValueError('Región fuera del fotograma')

@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float

@dataclass(frozen=True)
class Reading:
    text: str = ''
    confidence: float = 0.0

@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str
    confidence: float = 1.0

@dataclass(frozen=True)
class Options:
    region: Region
    interval_ms: int = 100  # zero: every decoded frame
    confirmations: int = 2
    min_confidence: float = 0.5
    model: str = 'small'
    device: str = 'cpu'
    offset_ms: int = 0
    similarity: float = 0.96
    color_mode: str = 'off'  # 'off' | 'auto' | 'manual'
    color_hex: str = ''
    color_tolerance: int = 36
    target_language: str = 'auto'
    def __post_init__(self):
        if (
            self.interval_ms not in range(0,1001)
            or not 1<=self.confirmations<=5
            or not 0<=self.min_confidence<=1
            or not 0.8<=self.similarity<=1
            or self.model not in ('small','medium','english')
            or self.device not in ('cpu','gpu:0')
            or self.color_mode not in ('off','auto','manual')
            or (self.color_hex and not _HEX_COLOR.match(self.color_hex))
            or (self.color_mode=='manual' and not self.color_hex)
            or not 15<=self.color_tolerance<=80
            or self.target_language not in SUPPORTED_LANGUAGES
        ):
            raise ValueError('Configuración no válida')
