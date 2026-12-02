"""Optional synthetic real-video integration test (requires PyAV)."""
from fractions import Fraction
import pytest
av=pytest.importorskip('av')
import numpy as np
from subextract.adapters.video import PyAVVideo
from subextract.domain.models import Region
from subextract.application.profiling import Profiler, profiling


def test_decoded_pts_and_roi(tmp_path):
    path=tmp_path/'test.mp4'
    with av.open(str(path),'w') as out:
        stream=out.add_stream('mpeg4',rate=25);stream.width=160;stream.height=80;stream.pix_fmt='yuv420p'
        for i in range(10):
            image=np.full((80,160,3),i*20,dtype=np.uint8)
            frame=av.VideoFrame.from_ndarray(image,format='bgr24');frame.pts=i;frame.time_base=Fraction(1,25)
            for packet in stream.encode(frame):out.mux(packet)
        for packet in stream.encode():out.mux(packet)
    reader=PyAVVideo();roi=Region(.25,.5,.5,.5)
    frames=list(reader.frames(path,roi,0)); assert len(frames)==10
    assert [f.ms for f in frames]==list(range(0,400,40))
    assert frames[-1].end_ms==400 and frames[0].pixels.shape==(40,80,3)
    sampled=list(reader.frames(path,roi,100));assert sampled[-1].ms==360
    jpg,actual=reader.preview(path,.15);assert jpg.startswith(b'\xff\xd8') and actual>=.15
    for interval, reference in ((0, frames), (100, sampled)):
        tail = list(reader.frames(path, roi, interval, start_ms=200))
        expected = [f for f in reference if f.ms >= 200]
        assert [(f.ms, f.end_ms) for f in tail] == [(f.ms, f.end_ms) for f in expected]
        for actual_frame, expected_frame in zip(tail, expected):
            np.testing.assert_array_equal(actual_frame.pixels, expected_frame.pixels)
    with pytest.raises(ValueError):
        list(reader.frames(path, roi, 100, start_ms=-1))
    for interval, reference in ((0, frames), (100, sampled)):
        profiler = Profiler()
        with profiling(profiler):
            measured = list(reader.frames(path, roi, interval))
        assert [(f.ms, f.end_ms) for f in measured] == [(f.ms, f.end_ms) for f in reference]
        for actual_frame, expected_frame in zip(measured, reference):
            np.testing.assert_array_equal(actual_frame.pixels, expected_frame.pixels)
        report = profiler.snapshot()
        assert report['counters']['frames.decoded'] == 10
        assert report['counters']['frames.selected'] == len(reference)
        assert all(stage['errors'] == 0 for stage in report['stages'])
