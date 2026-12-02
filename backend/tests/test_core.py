from pathlib import Path
import pytest
from subextract.domain.models import Region, Reading, Cue, Options, VideoInfo
from subextract.domain.timeline import Timeline
from subextract.domain.srt import render
from subextract.application.extract import ExtractSubtitles, Cancelled
from subextract.application.ports import Frame

R=lambda text: Reading(text,.95) if text else Reading()

def timeline(items, exact=False, confirmations=2, end=1000):
    t=Timeline(confirmations=confirmations,exact=exact)
    for ms,text in items: t.feed(ms,R(text))
    return [(c.start_ms,c.end_ms,c.text) for c in t.finish(end)]

def test_sampled_midpoint():
    assert timeline([(0,''),(100,'Hello'),(200,'Hello'),(300,''),(400,'')])==[(50,250,'Hello')]

def test_exact_transitions_and_final():
    assert timeline([(0,'A'),(40,'A'),(80,'B'),(120,'B')],True,end=160)==[(0,80,'A'),(80,160,'B')]

def test_single_dropout():
    assert timeline([(0,'Hello'),(100,'Hello'),(200,''),(300,'Hello'),(400,''),(500,'')])==[(0,350,'Hello')]

def test_final_blank():
    assert timeline([(0,'Hello'),(100,'Hello'),(200,'')],end=250)==[(0,150,'Hello')]

def test_distinct_similar_high_confidence():
    assert timeline([(0,'I really like you.'),(100,'I really like you.'),(200,'I really hate you.'),(300,'I really hate you.')],end=400)==[(0,150,'I really like you.'),(150,400,'I really hate you.')]

def test_low_confidence_typo():
    t=Timeline(confirmations=1,exact=True)
    t.feed(0,Reading('This is a rather long subtitle.',.95));t.feed(40,Reading('This is a rather long subtitIe.',.6))
    assert t.finish(80)==[Cue(0,80,'This is a rather long subtitle.',.95)]

def test_multiline_and_hours():
    assert render([Cue(3600001,3601001,'First line\nSecond line')])=='1\n01:00:00,001 --> 01:00:01,001\nFirst line\nSecond line\n'

def test_invalid_srt():
    with pytest.raises(ValueError): render([Cue(0,100,'a'),Cue(99,200,'b')])
    with pytest.raises(ValueError): render([Cue(0,100,'   ')])

def test_invalid_region():
    with pytest.raises(ValueError): Region(.9,.1,.2,.2)

class FakeVideo:
    def info(self,path): return VideoInfo(1920,1080,.4,25)
    def frames(self,path,region,interval_ms):
        for ms,text in [(0,''),(100,'Hi'),(200,'Hi'),(300,'')]: yield Frame(ms,ms+100,text)
class FakeOCR:
    def recognize(self,pixels): return R(pixels)
class Factory:
    def create(self,model,device): return FakeOCR()

def test_use_case_offset():
    x=ExtractSubtitles(FakeVideo(),Factory()); events=[]
    result=x.run(Path('unused'),Options(Region(0,0,1,1),offset_ms=-100),lambda *v:events.append(v),lambda:False)
    assert result==[Cue(0,150,'Hi',.95)] and events[-1][0]==1

def test_cancel():
    with pytest.raises(Cancelled): ExtractSubtitles(FakeVideo(),Factory()).run(Path('unused'),Options(Region(0,0,1,1)),lambda *v:None,lambda:True)

def test_api_export(tmp_path):
    from fastapi.testclient import TestClient
    from subextract.adapters.http import build_api
    client=TestClient(build_api(FakeVideo(),None,tmp_path))
    r=client.post('/api/export',json={'cues':[{'start_ms':0,'end_ms':1000,'text':'Hello!'}]})
    assert r.status_code==200 and '00:00:01,000' in r.text
    assert client.post('/api/export',json={'cues':[{'start_ms':100,'end_ms':1,'text':'Hi'}]}).status_code==422

def test_ocr_adapter_line_order_and_cache():
    import numpy as np
    from subextract.adapters.ocr import PaddleRecognizer
    class Pipeline:
        calls=0
        def predict(self,pixels):
            self.calls+=1
            def box(x,y): return [[x,y],[x+30,y],[x+30,y+12],[x,y+12]]
            return [{'rec_texts':['world','Second line','Hello'],'rec_scores':[.9,.95,.98],'rec_polys':[box(60,20),box(20,50),box(10,20)]}]
    ocr=PaddleRecognizer.__new__(PaddleRecognizer);ocr.pipeline=Pipeline();ocr.last_key=None;ocr.last_read=Reading()
    image=np.zeros((150,400,3),dtype=np.uint8)
    first=ocr.recognize(image)
    assert first.text=='Hello world\nSecond line' and first.confidence>.9
    assert ocr.recognize(image)==first and ocr.pipeline.calls==1

def test_job_end_to_end_with_fake_adapters(tmp_path):
    import time
    from fastapi.testclient import TestClient
    from subextract.adapters.http import build_api
    from subextract.adapters.jobs import LocalJobs
    reader=FakeVideo();jobs=LocalJobs(ExtractSubtitles(reader,Factory()))
    try:
        with TestClient(build_api(reader,jobs,tmp_path)) as client:
            v=client.post('/api/videos',files={'file':('clip.mp4',b'fake-video','video/mp4')}).json()
            j=client.post('/api/jobs',json={'video_id':v['id'],'region':{'x':0,'y':0,'w':1,'h':1}})
            assert j.status_code==202
            key=j.json()['id']
            for _ in range(100):
                result=client.get('/api/jobs/'+key).json()
                if result['status'] not in ('queued','running'):break
                time.sleep(.01)
            assert result['status']=='completed' and result['cues'][0]['text']=='Hi'
            assert client.post('/api/export',json={'cues':result['cues']}).status_code==200
            assert client.delete('/api/videos/'+v['id']).status_code==200
    finally: jobs.pool.shutdown(wait=True)
