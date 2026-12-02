"""Persistent per-video metadata, deduplication, and review state."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from .profile_store import write_profile

_HEX32 = re.compile(r'^[a-f0-9]{32}$')
_DEFAULT_REGION = {'x': 0.08, 'y': 0.68, 'w': 0.84, 'h': 0.28}
_DEFAULT_OPTIONS = {
    'interval_ms': 100,
    'confirmations': 2,
    'min_confidence': 0.5,
    'similarity': 0.96,
    'model': 'small',
    'device': 'cpu',
    'offset_ms': 0,
    'target_language': 'auto',
    'autocorrect': False,
    'color_mode': 'off',
    'color_hex': '',
    'color_tolerance': 36,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ProjectStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta_dir = self.root / '.projects'
        self.lock = Lock()

    def _meta_path(self, key: str) -> Path:
        return self.meta_dir / f'{key}.json'

    def _read_meta(self, key: str) -> dict | None:
        path = self._meta_path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text('utf-8'))
        except (OSError, ValueError):
            return None

    def _write_meta(self, key: str, data: dict) -> dict:
        write_profile(self._meta_path(key), data)
        return data

    @staticmethod
    def _video_payload(meta: dict, *, reused: bool | None = None) -> dict:
        payload = {
            'id': meta['id'],
            'name': meta['name'],
            'width': meta['width'],
            'height': meta['height'],
            'duration': meta['duration'],
            'fps': meta['fps'],
        }
        if reused is not None:
            payload['reused'] = reused
        return payload

    def _ensure_meta(self, key: str, reader, *, compute_hash: bool = False) -> dict | None:
        video_path = self.root / key
        if not video_path.is_file():
            return None
        meta = self._read_meta(key)
        if meta is None:
            try:
                info = reader.info(video_path)
            except Exception:
                return None
            stat = video_path.stat()
            meta = {
                'id': key,
                'name': f'video-{key[:8]}',
                'sha256': _sha256_file(video_path) if compute_hash else None,
                'size': stat.st_size,
                **asdict(info),
                'region': dict(_DEFAULT_REGION),
                'options': dict(_DEFAULT_OPTIONS),
                'cues': [],
                'updated_at': datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            }
            self._write_meta(key, meta)
        elif compute_hash and not meta.get('sha256'):
            meta['sha256'] = _sha256_file(video_path)
            meta['size'] = video_path.stat().st_size
            self._write_meta(key, meta)
        return meta

    def _video_keys(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return [p.name for p in self.root.iterdir() if p.is_file() and _HEX32.match(p.name)]

    def _find_duplicate_locked(self, sha256: str, size: int, reader) -> dict | None:
        for key in self._video_keys():
            video_path = self.root / key
            try:
                if video_path.stat().st_size != size:
                    continue
            except OSError:
                continue
            meta = self._ensure_meta(key, reader, compute_hash=True)
            if meta is not None and meta.get('sha256') == sha256:
                return meta
        return None

    def register_upload(self, temp_path: Path, filename: str, sha256: str, size: int, reader) -> dict:
        with self.lock:
            existing = self._find_duplicate_locked(sha256, size, reader)
            if existing is not None:
                temp_path.unlink(missing_ok=True)
                return self._video_payload(existing, reused=True)

            info = reader.info(temp_path)
            key = sha256[:32]
            if (self.root / key).exists():
                key = uuid4().hex
            target = self.root / key
            os.replace(temp_path, target)
            meta = {
                'id': key,
                'name': Path(filename or 'video').name,
                'sha256': sha256,
                'size': size,
                **asdict(info),
                'region': dict(_DEFAULT_REGION),
                'options': dict(_DEFAULT_OPTIONS),
                'cues': [],
                'updated_at': _now(),
            }
            self._write_meta(key, meta)
            return self._video_payload(meta, reused=False)

    def list_videos(self, reader, jobs=None) -> list[dict]:
        with self.lock:
            items = []
            for key in self._video_keys():
                meta = self._ensure_meta(key, reader)
                if meta is None:
                    continue
                active = jobs.latest_for(key) if jobs is not None else None
                items.append({
                    **self._video_payload(meta),
                    'cues_count': len(meta.get('cues') or []),
                    'updated_at': meta.get('updated_at') or '',
                    'active_job_id': active['id'] if active else None,
                })
            items.sort(key=lambda item: item['updated_at'], reverse=True)
            return items

    def get_project(self, key: str, reader, jobs=None) -> dict:
        with self.lock:
            meta = self._ensure_meta(key, reader)
            if meta is None:
                raise FileNotFoundError(key)
            active = jobs.latest_for(key) if jobs is not None else None
            return {
                'video': self._video_payload(meta),
                'region': meta.get('region') or dict(_DEFAULT_REGION),
                'options': {**_DEFAULT_OPTIONS, **(meta.get('options') or {})},
                'cues': meta.get('cues') or [],
                'updated_at': meta.get('updated_at') or '',
                'active_job': active,
            }

    def save_project(
        self,
        key: str,
        reader,
        *,
        region: dict | None = None,
        options: dict | None = None,
        cues: list[dict] | None = None,
    ) -> dict:
        with self.lock:
            meta = self._ensure_meta(key, reader)
            if meta is None:
                raise FileNotFoundError(key)
            if region is not None:
                meta['region'] = region
            if options is not None:
                meta['options'] = {**_DEFAULT_OPTIONS, **(meta.get('options') or {}), **options}
            if cues is not None:
                meta['cues'] = cues
            meta['updated_at'] = _now()
            self._write_meta(key, meta)
            return meta

    def delete(self, key: str) -> None:
        with self.lock:
            (self.root / key).unlink(missing_ok=True)
            self._meta_path(key).unlink(missing_ok=True)
