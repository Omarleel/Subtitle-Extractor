from pathlib import Path
from fastapi.testclient import TestClient
import cv2
import numpy as np

from subextract.adapters.color_filter import (
    ColorIsolatedRecognizer,
    ColorSampler,
    bgr_to_hex,
    hex_to_bgr,
    isolate_color_bgr,
)
from subextract.adapters.http import build_api
from subextract.application.ports import Frame
from subextract.domain.models import Reading, Region, VideoInfo


def _make_mixed_frame(include_yellow: bool = True) -> np.ndarray:
    img = np.full((120, 480, 3), 25, dtype=np.uint8)
    # White background sign text
    cv2.putText(img, 'SIGN', (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 3)
    if include_yellow:
        # Yellow target subtitle in BGR
        cv2.putText(img, 'HELLO', (160, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 235, 245), 3)
    return img


def test_hex_conversions_and_color_isolation():
    assert hex_to_bgr('#f2ec5b') == (91, 236, 242)
    assert bgr_to_hex((91, 236, 242)) == '#f2ec5b'

    mixed = _make_mixed_frame(include_yellow=True)
    isolated, fg_pixels = isolate_color_bgr(mixed, (80, 235, 245), tolerance=36.0)
    assert fg_pixels > 200
    # Yellow region should be bright white, while white sign region should be suppressed to black.
    assert isolated[65:110, 150:330].max() > 220
    assert isolated[15:55, 15:130].max() < 20


def test_color_isolated_recognizer_caches_and_skips_empty_frames():
    class CountingOCR:
        calls = 0

        def recognize(self, pixels):
            self.calls += 1
            return Reading('HELLO', 0.99)

    inner = CountingOCR()
    wrapped = ColorIsolatedRecognizer(inner, (80, 235, 245), tolerance=36.0)

    no_yellow = _make_mixed_frame(include_yellow=False)
    assert wrapped.recognize(no_yellow) == Reading()
    assert inner.calls == 0

    with_yellow = _make_mixed_frame(include_yellow=True)
    first = wrapped.recognize(with_yellow)
    second = wrapped.recognize(with_yellow.copy())
    assert first == Reading('HELLO', 0.99)
    assert second == first
    assert inner.calls == 1


def test_color_sampler_and_endpoint_disambiguate_target_language(tmp_path):
    class SyntheticVideo:
        def info(self, path):
            return VideoInfo(480, 120, 4.0, 25.0)

        def frames(self, path, region, interval_ms, *, start_ms=0):
            yield Frame(start_ms, start_ms + 40, _make_mixed_frame(include_yellow=True))

    class DualColorOCR:
        def create(self, model, device):
            return self

        def recognize(self, pixels):
            # Yellow region is lower half; white sign region is upper half.
            lower_active = pixels[60:, :].mean() > 2
            upper_active = pixels[:55, :].mean() > 2
            if lower_active and not upper_active:
                return Reading('Hello world', 0.98)
            if upper_active and not lower_active:
                return Reading('案内看板', 0.98)
            return Reading()

    vid = 'c' * 32
    (tmp_path / vid).write_bytes(b'video')
    sampler = ColorSampler(max_samples=4)
    ocr_factory = DualColorOCR()

    with TestClient(build_api(SyntheticVideo(), None, tmp_path, color_sampler=sampler, ocr_factory=ocr_factory)) as client:
        resp_en = client.post(
            f'/api/videos/{vid}/sample-color',
            json={'region': {'x': 0, 'y': 0, 'w': 1, 'h': 1}, 'target_language': 'en'},
        )
        assert resp_en.status_code == 200
        # Should pick the yellow text color (#f5eb50-ish, high R & G, low B)
        bgr_en = hex_to_bgr(resp_en.json()['hex'])
        assert bgr_en[2] > 200 and bgr_en[1] > 200 and bgr_en[0] < 130

        resp_ja = client.post(
            f'/api/videos/{vid}/sample-color',
            json={'region': {'x': 0, 'y': 0, 'w': 1, 'h': 1}, 'target_language': 'ja'},
        )
        assert resp_ja.status_code == 200
        bgr_ja = hex_to_bgr(resp_ja.json()['hex'])
        assert min(bgr_ja) > 190
