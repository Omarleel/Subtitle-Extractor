import time
from fastapi.testclient import TestClient

from subextract.adapters.http import build_api
from subextract.adapters.jobs import LocalJobs
from subextract.application.extract import ExtractSubtitles
from subextract.application.ports import Frame
from subextract.domain.models import Reading, VideoInfo


class FakeVideo:
    def info(self, path):
        return VideoInfo(1920, 1080, 0.4, 25)

    def frames(self, path, region, interval_ms):
        for ms, text in [(0, ''), (100, 'Hola'), (200, 'Hola'), (300, '')]:
            yield Frame(ms, ms + 100, text)


class FakeOCR:
    def create(self, model, device):
        return self

    def recognize(self, pixels):
        return Reading(pixels, 0.95) if pixels else Reading()


def test_upload_deduplicates_identical_videos_and_legacy_files(tmp_path):
    legacy_id = 'b' * 32
    payload = b'same-video-bytes-123456'
    (tmp_path / legacy_id).write_bytes(payload)

    with TestClient(build_api(FakeVideo(), None, tmp_path)) as client:
        reused_legacy = client.post('/api/videos', files={'file': ('dup1.mp4', payload, 'video/mp4')})
        assert reused_legacy.status_code == 200
        assert reused_legacy.json()['id'] == legacy_id
        assert reused_legacy.json()['reused'] is True

        other = b'brand-new-video-bytes'
        created = client.post('/api/videos', files={'file': ('new.mp4', other, 'video/mp4')})
        assert created.status_code == 200
        new_id = created.json()['id']
        assert created.json()['reused'] is False
        assert new_id != legacy_id

        reused_new = client.post('/api/videos', files={'file': ('renamed.mp4', other, 'video/mp4')})
        assert reused_new.status_code == 200
        assert reused_new.json()['id'] == new_id
        assert reused_new.json()['reused'] is True

        top_files = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
        assert top_files == sorted([legacy_id, new_id])


def test_project_persists_cues_edits_and_deletes_cleanly(tmp_path):
    reader = FakeVideo()
    jobs = LocalJobs(ExtractSubtitles(reader, FakeOCR()))
    try:
        with TestClient(build_api(reader, jobs, tmp_path)) as client:
            video = client.post('/api/videos', files={'file': ('ep01.mp4', b'video-data', 'video/mp4')}).json()
            video_id = video['id']

            job_resp = client.post('/api/jobs', json={
                'video_id': video_id,
                'region': {'x': 0.1, 'y': 0.7, 'w': 0.8, 'h': 0.2},
                'model': 'medium',
                'device': 'gpu:0',
            })
            assert job_resp.status_code == 202
            jobs.pool.shutdown(wait=True)

            # Simulate closing/reopening browser: fetch video list and saved project.
            listed = client.get('/api/videos').json()
            assert len(listed) == 1
            assert listed[0]['id'] == video_id
            assert listed[0]['cues_count'] == 1

            project = client.get(f'/api/videos/{video_id}/project').json()
            assert project['video']['name'] == 'ep01.mp4'
            assert project['region'] == {'x': 0.1, 'y': 0.7, 'w': 0.8, 'h': 0.2}
            assert project['options']['model'] == 'medium'
            assert project['options']['device'] == 'gpu:0'
            assert project['cues'][0]['text'] == 'Hola'

            edited_cues = [{'start_ms': 50, 'end_ms': 260, 'text': 'Hola editado', 'confidence': 1.0}]
            save_resp = client.put(f'/api/videos/{video_id}/project', json={'cues': edited_cues})
            assert save_resp.status_code == 200

            reloaded = client.get(f'/api/videos/{video_id}/project').json()
            assert reloaded['cues'] == edited_cues

            assert client.delete(f'/api/videos/{video_id}').status_code == 200
            assert client.get('/api/videos').json() == []
            assert client.get(f'/api/videos/{video_id}/project').status_code == 404
    finally:
        jobs.pool.shutdown(wait=True)
