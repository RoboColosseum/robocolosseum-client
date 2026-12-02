"""Send a scored AI drive to the Router as an individual drive.

The operator page saves every AI drive under ``<evaluation_dir>/ai-drives/<run_id>.json`` with its camera
recordings in ``<evaluation_dir>/ai-drives/<run_id>/``. After the operator scores it, this module registers the
drive on the Router (``POST /api/eval/individual``), uploads each recording, and submits it. The Router then adds
the FrodoBots ride's GPS track and drive commands and keeps the drive unpublished until an admin approves it.
Every step is idempotent, so a failed send can simply be repeated. Progress is written back into the record.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .evaluation import EvalAPI

CAMERA_ORDER = ('front', 'rear')
MAX_HARNESS_BYTES = 1_800_000  # the Router accepts up to 2 MiB
HARNESS_FIELDS = ('model_id', 'provider', 'mission', 'phase', 'error', 'outcome', 'success', 'stages', 'note', 'step',
                  'max_steps', 'max_run_s', 'elapsed_s', 'usage', 'recording', 'log')


class NotSendable(ValueError):
    pass


def load(path):
    return json.loads(Path(path).read_text())


def save(path, record):
    path = Path(path)
    temp = path.with_name(path.name + '.part')
    temp.write_text(json.dumps(record, indent=2, default=str))
    temp.replace(path)


def videos(record):
    """The drive's recordings that exist on disk, front first."""
    found = {name: info for name, info in (record.get('videos') or {}).items() if Path(info.get('path', '')).is_file()}
    return {name: found[name] for name in sorted(found, key=lambda n: (CAMERA_ORDER + (n,)).index(n))}


def harness_log(record):
    """The driver's record without the score; the oldest log entries go first if it is too big to send."""
    harness = {key: record.get(key) for key in HARNESS_FIELDS if key in record}
    log = list(harness.get('log') or [])
    while log and len(json.dumps(harness, default=str)) > MAX_HARNESS_BYTES:
        log = log[len(log) // 10 + 1:]
        harness['log'] = log
        harness['log_trimmed'] = True
    return json.loads(json.dumps(harness, default=str))


def payload(record, config, score):
    """The Router's DriveCreate body for a saved drive and the operator's score."""
    if not record.get('run_id') or not record.get('ride_id'):
        raise NotSendable('No ride was opened for this drive, so there is nothing to send')
    if not record.get('started') or not record.get('ended'):
        raise NotSendable('The drive has not ended yet')
    found = videos(record)
    if not found:
        raise NotSendable('This drive has no camera recording to send')
    success = bool(score['success'])
    partial = 1.0 if success else max(0.0, min(1.0, float(score['partial']) / 100))
    instructions = record.get('instructions') or [record.get('prompt') or '']
    return {
        'run_id': record['run_id'], 'ride_id': str(record['ride_id']), 'bot': record.get('bot') or '',
        'robot_id': config.robot_type,
        'model': {'id': record.get('model') or record.get('model_id') or '', 'provider': record.get('provider') or '',
                  'name': record.get('label') or record.get('model_id') or ''},
        'instructions': [str(text) for text in instructions],
        'scene': (config.scene or '')[:4000], 'evaluator': (config.evaluator or '')[:200],
        'started_at': float(record['started']), 'ended_at': float(record['ended']),
        'success': success, 'partial_success': round(partial, 4), 'comment': (score.get('comment') or '').strip()[:4000],
        'self_report': {'outcome': str(record.get('outcome') or '')[:40],
                        'note': str(record.get('note') or record.get('error') or '')[:4000],
                        'steps': int(record.get('step') or 0)},
        'cameras': list(found), 'test': bool(config.test), 'harness': harness_log(record),
    }


def send(path, config, score=None, api=None, progress=lambda text: None):
    """Register, upload and submit one drive; returns the Router's drive. ``score`` is saved first when given."""
    record = load(path)
    if score is not None:
        sent = record.get('router') or {}
        if sent.get('state') not in (None, '', 'uploading', 'failed') and record.get('operator') != score:
            raise NotSendable('This drive was already sent with another score')
        record['operator'] = {**score, 'scored_at': time.time()}
        save(path, record)
    score = record.get('operator')
    if not score:
        raise NotSendable('Score the drive first')
    body = payload(record, config, score)
    api = api or EvalAPI(config)
    record['router'] = {**(record.get('router') or {}), 'state': 'sending', 'error': ''}
    save(path, record)
    try:
        progress('Registering the drive on the Router')
        drive = api.request('POST', '/individual', body)
        record['router'].update(drive_id=drive['id'], state=drive['state'])
        save(path, record)
        if drive['state'] == 'uploading':
            for index, (name, info) in enumerate(videos(record).items(), 1):
                progress(f'Uploading the {name} camera ({index}/{len(body["cameras"])})')
                api.upload_to(f"/individual/{drive['id']}/videos/{name}", Path(info['path']))
            progress('Submitting the drive')
            drive = api.request('POST', f"/individual/{drive['id']}/submit")
        record['router'].update(state=drive['state'], review=drive.get('review'), sent_at=time.time(), error='')
        save(path, record)
        return drive
    except Exception as exc:
        record['router'].update(state='failed', error=f'{type(exc).__name__}: {exc}'[:300])
        save(path, record)
        raise
