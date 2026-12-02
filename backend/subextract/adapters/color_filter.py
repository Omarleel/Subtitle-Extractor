"""Automatic subtitle color sampling and perceptual Lab color isolation for OCR."""

from pathlib import Path
import re
import cv2
import numpy as np

from ..domain.cleanup import clean_text
from ..domain.models import Reading, Region

_HEX_COLOR = re.compile(r'^#[0-9a-fA-F]{6}$')
_KERNEL_7 = np.ones((7, 7), np.uint8)


def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    if not _HEX_COLOR.match(color_hex):
        raise ValueError('Color hexadecimal no válido (usa #RRGGBB)')
    r = int(color_hex[1:3], 16)
    g = int(color_hex[3:5], 16)
    b = int(color_hex[5:7], 16)
    return (b, g, r)


def bgr_to_hex(bgr: tuple[int, int, int] | list[int]) -> str:
    b, g, r = (max(0, min(255, int(v))) for v in bgr[:3])
    return f'#{r:02x}{g:02x}{b:02x}'


def isolate_color_bgr(
    bgr: np.ndarray,
    target_bgr: tuple[int, int, int],
    tolerance: float = 36.0,
) -> tuple[np.ndarray, int]:
    """Isolate pixels perceptually close to target_bgr onto a black background."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    t_lab = cv2.cvtColor(np.uint8([[list(target_bgr)]]), cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
    chroma = float(np.hypot(t_lab[1] - 128.0, t_lab[2] - 128.0))
    w_l, w_ab = (1.1, 1.1) if chroma < 15.0 else (0.55, 1.35)

    dl = (lab[:, :, 0] - t_lab[0]) * w_l
    da = (lab[:, :, 1] - t_lab[1]) * w_ab
    db = (lab[:, :, 2] - t_lab[2]) * w_ab
    dist = np.sqrt(dl * dl + da * da + db * db)

    soft_inner = tolerance * 0.4
    soft_width = max(1.0, tolerance * 0.75)
    mask = np.clip(1.0 - np.maximum(0.0, dist - soft_inner) / soft_width, 0.0, 1.0)
    fg_pixels = int((mask > 0.35).sum())
    gray = (mask * 255.0).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), fg_pixels


class ColorIsolatedRecognizer:
    """Wrap a TextRecognizer with raw-ROI caching and target-color isolation."""

    def __init__(self, inner, target_bgr: tuple[int, int, int], tolerance: float = 36.0, min_fg_pixels: int = 30):
        self.inner = inner
        self.target_bgr = tuple(int(v) for v in target_bgr)
        self.tolerance = float(tolerance)
        self.min_fg_pixels = min_fg_pixels
        self.last_key = None
        self.last_read = Reading()

    def recognize(self, pixels) -> Reading:
        key = (pixels.shape, pixels.tobytes())
        if key == self.last_key:
            return self.last_read
        filtered, fg_pixels = isolate_color_bgr(pixels, self.target_bgr, self.tolerance)
        if fg_pixels < self.min_fg_pixels:
            self.last_key = key
            self.last_read = Reading()
            return self.last_read
        result = self.inner.recognize(filtered)
        self.last_key = key
        self.last_read = result
        return result


class ColorSampler:
    """Sample rendered subtitle stroke colors across a video ROI."""

    def __init__(self, max_samples: int = 20):
        self.max_samples = max_samples

    def _collect_samples(self, reader, path: Path, region: Region, focus_ms: int | None) -> list[np.ndarray]:
        info = reader.info(path)
        duration_ms = max(1, int(info.duration * 1000))
        timestamps: list[int] = []
        if focus_ms is not None and 0 <= focus_ms < duration_ms:
            timestamps.append(int(focus_ms))
        count = max(1, self.max_samples)
        for i in range(count):
            ms = int((0.01 + 0.90 * i / max(1, count - 1)) * duration_ms)
            if ms not in timestamps:
                timestamps.append(ms)

        samples: list[np.ndarray] = []
        for ms in timestamps[: self.max_samples + 1]:
            stream = reader.frames(path, region, 0, start_ms=ms)
            try:
                for frame in stream:
                    samples.append(frame.pixels)
                    break
            finally:
                close = getattr(stream, 'close', None)
                if close:
                    close()
        return samples

    @staticmethod
    def _cluster_strokes(samples: list[np.ndarray]) -> list[dict]:
        bins: dict[int, dict] = {}
        for idx, bgr in enumerate(samples):
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            local_min = cv2.erode(gray, _KERNEL_7)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
            mask = (lab[:, :, 0] >= 185) & ((gray.astype(np.int16) - local_min.astype(np.int16)) >= 75)
            if not mask.any():
                continue
            pts_lab = lab[mask]
            pts_bgr = bgr[mask]
            quant = (
                (pts_lab[:, 0] // 20).astype(np.int32) * 10000
                + (pts_lab[:, 1] // 12).astype(np.int32) * 100
                + (pts_lab[:, 2] // 12).astype(np.int32)
            )
            uniq, counts = np.unique(quant, return_counts=True)
            for key, cnt in zip(uniq, counts):
                if cnt < 40:
                    continue
                entry = bins.setdefault(int(key), {'frames': {}, 'bgrs': [], 'labs': []})
                entry['frames'][idx] = int(cnt)
                sel = quant == key
                entry['bgrs'].append(pts_bgr[sel][:200])
                entry['labs'].append(pts_lab[sel][:200])

        ranked = sorted(
            bins.items(),
            key=lambda kv: (len(kv[1]['frames']), sum(kv[1]['frames'].values())),
            reverse=True,
        )
        clusters: list[dict] = []
        for _, entry in ranked:
            med_lab = np.median(np.vstack(entry['labs']), axis=0)
            med_bgr = np.median(np.vstack(entry['bgrs']), axis=0).astype(int).tolist()
            merged = False
            for cl in clusters:
                if float(np.linalg.norm(med_lab - cl['lab'])) < 28.0:
                    for f_idx, cnt in entry['frames'].items():
                        cl['frames'][f_idx] = cl['frames'].get(f_idx, 0) + cnt
                    merged = True
                    break
            if not merged:
                chroma = float(np.hypot(med_lab[1] - 128.0, med_lab[2] - 128.0))
                clusters.append({
                    'lab': med_lab,
                    'bgr': med_bgr,
                    'hex': bgr_to_hex(med_bgr),
                    'chroma': chroma,
                    'frames': dict(entry['frames']),
                })
            if len(clusters) >= 6:
                break

        clusters.sort(
            key=lambda cl: (
                sum(cl['frames'].values()) * (1.0 + min(2.5, cl['chroma'] / 35.0)),
                len(cl['frames']),
            ),
            reverse=True,
        )
        return clusters[:4]

    def detect(
        self,
        reader,
        path: Path,
        region: Region,
        *,
        target_language: str = 'auto',
        recognizer=None,
        focus_ms: int | None = None,
        tolerance: float = 36.0,
    ) -> dict | None:
        samples = self._collect_samples(reader, path, region, focus_ms)
        if not samples:
            return None
        clusters = self._cluster_strokes(samples)
        if not clusters:
            return None

        chosen = clusters[0]
        if recognizer is not None and len(clusters) >= 2 and target_language != 'auto':
            best_score = -1.0
            for cl in clusters:
                top_frames = sorted(cl['frames'].items(), key=lambda kv: -kv[1])[:2]
                score = 0.0
                for f_idx, _ in top_frames:
                    iso, fg_px = isolate_color_bgr(samples[f_idx], tuple(cl['bgr']), tolerance)
                    if fg_px < 30:
                        continue
                    res = recognizer.recognize(iso)
                    kept = clean_text(res.text, target_language)
                    score += len(kept) * res.confidence
                if score > best_score:
                    best_score = score
                    chosen = cl

        return {
            'bgr': chosen['bgr'],
            'hex': chosen['hex'],
            'candidates': [
                {'hex': cl['hex'], 'chroma': round(cl['chroma'], 1), 'frames': len(cl['frames'])}
                for cl in clusters
            ],
        }
