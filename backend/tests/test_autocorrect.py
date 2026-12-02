from fastapi.testclient import TestClient

from subextract.adapters.corrector import _sanitize_output
from subextract.adapters.http import build_api
from subextract.adapters.jobs import LocalJobs
from subextract.application.autocorrect import AutocorrectSubtitles
from subextract.application.extract import ExtractSubtitles
from subextract.application.ports import Frame
from subextract.domain.cleanup import clean_text, consolidate_cues, is_ocr_garbage, prepare_text_for_model
from subextract.domain.models import Cue, Reading, VideoInfo


def test_is_ocr_garbage():
    assert is_ocr_garbage('「')
    assert is_ocr_garbage('7')
    assert is_ocr_garbage('12')
    assert is_ocr_garbage('---')
    assert is_ocr_garbage('ıı')
    assert not is_ocr_garbage('No.')
    assert not is_ocr_garbage('Hola')
    assert not is_ocr_garbage('注意')


def test_clean_text_filters_foreign_telops_and_keeps_mixed_english():
    assert clean_text('案内②\n駅AからB行きの電車に乗ってください', 'en') == ''
    assert clean_text('注意 How are you?', 'en') == 'How are you?'
    assert clean_text('あHeyAreyouready?いA', 'en') == 'HeyAreyouready?'
    assert clean_text(
        '案内③ Come along quickly\n逆に駅Bは、駅Aにa町りmihutesthēを案内する',
        'en',
    ) == 'Come along quickly'
    assert clean_text('駅AからBへhú向かivekます、ご注意ください', 'en') == ''
    assert clean_text('EXIT ONLY', 'ja') == ''
    assert clean_text('注意', 'ja') == '注意'
    assert clean_text('注意 How are you?', 'auto') == '注意 How are you?'


def test_consolidate_cues_merges_duplicates_and_tails():
    cues = [
        Cue(1000, 1500, 'Wait for the bus. On the', 0.9),
        Cue(1500, 2200, 'Wait for the bus, On the', 0.95),
        Cue(3000, 3400, 'I told him yesterday-\nPlease wait outside.', 0.95),
        Cue(3400, 3600, 'I told him yesterday', 0.8),
    ]
    merged = consolidate_cues(cues)
    assert merged == [
        Cue(1000, 2200, 'Wait for the bus, On the', 0.95),
        Cue(3000, 3600, 'I told him yesterday-\nPlease wait outside.', 0.95),
    ]


def test_sanitize_output_guards_hallucinations():
    assert _sanitize_output('DROP', 'EXIT ONLY') == ''
    assert _sanitize_output('"Hey, are you ready?"', 'HeyAreyouready?') == 'Hey, are you ready?'
    assert _sanitize_output("That's right, I'm not going anywhere today.", "That's right I") == "That's right I"
    assert _sanitize_output('Meanwhile, we will continue.', 'Meanwhile ł wéwill continue') == (
        'Meanwhile, we will continue.'
    )


def test_prepare_text_for_model_keeps_overlapped_line_only_with_target_signal():
    prepared, overlap = prepare_text_for_model('(At the station, their train\n結局駅のefaはfder到着してしまった', 'en')
    assert overlap is True
    assert prepared == '(At the station, their train\n結局駅のefaはfder到着してしまった'

    pure_foreign, overlap2 = prepare_text_for_model('結局駅の電車はほぼ到着してしまった', 'en')
    assert pure_foreign == ''
    assert overlap2 is False


def test_run_with_plan_tracks_dropped_modified_and_consolidated():
    class FakeLLM:
        def correct(self, cues, target_language):
            return [
                Cue(
                    c.start_ms,
                    c.end_ms,
                    '(At the station, their train\nwas almost ready.)' if 'their train' in c.text else 'Hey, are you ready?',
                    c.confidence,
                )
                for c in cues
            ]

    cues = [
        Cue(0, 200, '結局駅の電車はほぼ到着してしまった', 0.99),
        Cue(200, 400, '「', 0.9),
        Cue(500, 700, '(At the station, their train\n結局駅のefaはfder到着してしまった', 0.91),
        Cue(700, 900, '(At the station, their train\n結局駅のweはaはte到着してしまった', 0.93),
        Cue(1500, 2000, 'HeyAreyouready?', 0.9),
    ]
    res = AutocorrectSubtitles(FakeLLM()).run_with_plan(cues, 'en', use_model=True)
    assert res.stats == {'before': 5, 'after': 2, 'modified': 1, 'consolidated': 1, 'dropped': 2, 'unchanged': 0}
    assert [p.kind for p in res.plan] == ['dropped', 'dropped', 'consolidated', 'modified']
    assert res.plan[2].source_indices == [3, 4]
    assert 'Recuperación de texto superpuesto' in res.plan[2].reason
    assert res.cues[0].text == '(At the station, their train\nwas almost ready.)'
    assert res.cues[1].text == 'Hey, are you ready?'


def test_autocorrect_endpoint_and_job_post_process(tmp_path):
    class FakeVideo:
        def info(self, path):
            return VideoInfo(1920, 1080, 0.5, 25)

        def frames(self, path, region, interval_ms):
            for ms, text in [
                (0, '案内②\n駅AからB行きの電車'),
                (100, 'あHeyAreyouready?いA'),
                (200, 'あHeyAreyouready?いA'),
                (300, '「'),
                (400, '7'),
            ]:
                yield Frame(ms, ms + 100, text)

    class FakeOCR:
        def create(self, model, device):
            return self

        def recognize(self, pixels):
            return Reading(pixels, 0.95)

    class FakeLLM:
        def correct(self, cues, target_language):
            return [
                Cue(c.start_ms, c.end_ms, 'Hey, are you ready?' if 'HeyAreyouready' in c.text else c.text, c.confidence)
                for c in cues
            ]

    reader = FakeVideo()
    corrector = AutocorrectSubtitles(FakeLLM())
    jobs = LocalJobs(ExtractSubtitles(reader, FakeOCR()))
    try:
        with TestClient(build_api(reader, jobs, tmp_path, corrector=corrector)) as client:
            langs = client.get('/api/languages').json()
            assert any(item['code'] == 'en' for item in langs)

            resp = client.post('/api/autocorrect', json={
                'target_language': 'en',
                'cues': [
                    {'start_ms': 0, 'end_ms': 500, 'text': 'あHeyAreyouready?いA', 'confidence': 0.9},
                    {'start_ms': 600, 'end_ms': 800, 'text': '「', 'confidence': 0.8},
                ],
            })
            assert resp.status_code == 200
            payload = resp.json()
            assert payload['cues'] == [
                {'start_ms': 0, 'end_ms': 500, 'text': 'Hey, are you ready?', 'confidence': 0.9}
            ]
            assert payload['stats']['dropped'] == 1
            assert payload['stats']['modified'] == 1
            assert [p['kind'] for p in payload['plan']] == ['modified', 'dropped']

            assert client.post('/api/autocorrect', json={'target_language': 'xx', 'cues': []}).status_code == 422

            vid = client.post('/api/videos', files={'file': ('clip.mp4', b'video', 'video/mp4')}).json()['id']
            client.post('/api/jobs', json={
                'video_id': vid,
                'region': {'x': 0, 'y': 0, 'w': 1, 'h': 1},
                'target_language': 'en',
                'autocorrect': True,
            })
            jobs.pool.shutdown(wait=True)
            project = client.get(f'/api/videos/{vid}/project').json()
            assert project['options']['target_language'] == 'en'
            assert project['options']['autocorrect'] is True
            assert len(project['cues']) == 1
            assert project['cues'][0]['text'] == 'Hey, are you ready?'
    finally:
        jobs.pool.shutdown(wait=True)
