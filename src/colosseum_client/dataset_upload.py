"""Restartable dataset backfill; never executes robot actions."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

from .dataset_paths import exported_dataset
from .evaluation import EvalAPI, save, export_expanded_run, expanded_recording
from .robot_config import RobotClientConfig

_DEFAULT_EVAL_API = EvalAPI


def emit(event, **fields):
    print(json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'event': event, **fields},
                     ensure_ascii=False), flush=True)


def safe_detail(response):
    # Validation input/context can contain credentials: retain only field locations/types/messages.
    try:
        detail = response.json().get('detail')
    except (ValueError, AttributeError):
        return None

    def clean(value):
        text = str(value)[:500]
        text = re.sub(r'https?://\S+', '[url]', text)
        text = re.sub(r'(?i)(bearer\s+|token[=: ]+|password[=: ]+)\S+', r'\1[redacted]', text)
        return text

    if isinstance(detail, list):
        return [{k: ([clean(x) for x in d[k]] if k == 'loc' and isinstance(d[k], list) else clean(d[k]))
                 for k in ('loc', 'type', 'msg') if k in d} for d in detail[:12] if isinstance(d, dict)]
    return clean(detail) if isinstance(detail, str) else None


@contextmanager
def _file_lock(path: Path, *, nonblocking: bool = False):
    with path.open('a') as handle:
        if fcntl is not None:
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
            fcntl.flock(handle, flags)
        try:
            yield handle
        finally:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)


class UploadAPI(EvalAPI):
    def __init__(self, config):
        super().__init__(config)
        self.last_request = None
        self.last_error = None
        self.client.event_hooks['response'].append(self._diagnostic)

    def _diagnostic(self, response):
        if response.is_error:
            response.read()
            self.last_error = {'status': response.status_code, 'detail': safe_detail(response)}

    def request(self, method, path, body=None):
        self.last_request = {'method': method, 'route': path.split('?')[0]}
        self.last_error = None
        return super().request(method, path, body)


def _create_api(config):
    return UploadAPI(config) if EvalAPI is _DEFAULT_EVAL_API else EvalAPI(config)


def upload_batch(root, manifests, api, *, retry_confirmed=False, limit=None, config=None):
    counts = Counter()
    failures = []
    for manifest in manifests:
        ev = manifest.parent.name
        if limit is not None and counts['attempted_runs'] >= limit:
            break
        try:
            local = json.loads(manifest.read_text())
            paths = list(manifest.parent.glob('*/lerobot/meta/info.json'))
            expanded = expanded_recording(manifest.parent, local.get('assignment', {}))
            if not paths and not expanded:
                counts['no_dataset_evals'] += 1
                continue
            local_runs = local.get('assignment', {}).get('runs', [])
            if not retry_confirmed and local_runs and all(
                    local.get('datasets_uploaded', {}).get(r['id']) is True for r in local_runs):
                counts['already_confirmed_runs'] += len(local_runs)
                continue
            assignment = api.request('GET', f'/assignments/{ev}')
        except Exception as exc:
            counts['failed_evals'] += 1
            failure = {
                'evaluation_id': ev,
                'stage': 'assignment_or_local_read',
                'error_type': type(exc).__name__,
                'request': getattr(api, 'last_request', None),
                'http': getattr(api, 'last_error', None),
            }
            failures.append(failure)
            emit('failure', **failure)
            continue

        for run in assignment['runs']:
            if limit is not None and counts['attempted_runs'] >= limit:
                break
            rid = run['id']
            if local.get('datasets_uploaded', {}).get(rid) is True and not retry_confirmed:
                counts['already_confirmed_runs'] += 1
                continue
            try:
                if expanded:
                    if not local.get('submitted') or not local.get('result'):
                        raise ValueError('Expanded backfill requires confirmed final result')
                    dataset = export_expanded_run(config, local['assignment'], run, manifest.parent, local['result'])
                else:
                    dataset = exported_dataset(manifest.parent / rid, local.get('dataset_exports', {}).get(rid))
                if not dataset.is_dir():
                    continue
                counts['attempted_runs'] += 1
                emit('run_start', evaluation_id=ev, run_id=rid, side=run.get('side'))
                api.upload_dataset(rid, dataset)
                with _file_lock(manifest.parent / '.ui-operation.lock'):
                    current = json.loads(manifest.read_text())
                    current.setdefault('datasets_uploaded', {})[rid] = True
                    save(manifest, current)
                    local = current
                counts['succeeded_runs'] += 1
                emit('run_success', evaluation_id=ev, run_id=rid)
            except Exception as exc:
                counts['failed_runs'] += 1
                failure = {
                    'evaluation_id': ev,
                    'run_id': rid,
                    'stage': 'upload_or_confirmation',
                    'error_type': type(exc).__name__,
                    'request': getattr(api, 'last_request', None),
                    'http': getattr(api, 'last_error', None),
                }
                failures.append(failure)
                emit('failure', **failure)
            save(root / 'dataset-upload-progress.json', {
                'counts': dict(counts),
                'failures': failures,
                'updated_at': datetime.now(timezone.utc).isoformat(),
                'complete': False,
            })

    result = {
        'counts': dict(counts),
        'failures': failures,
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'complete': True,
    }
    save(root / 'dataset-upload-progress.json', result)
    emit('summary', **result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--evaluation-id', help='Upload one evaluation; defaults to all local datasets')
    parser.add_argument('--retry-confirmed', action='store_true', help='Revalidate even locally confirmed uploads')
    parser.add_argument('--limit-runs', type=int, help='Bound actual upload attempts for validation')
    args = parser.parse_args()
    if args.evaluation_id and not re.fullmatch(r'[A-Za-z0-9_-]+', args.evaluation_id):
        parser.error('Invalid evaluation ID')
    if args.limit_runs is not None and args.limit_runs < 1:
        parser.error('--limit-runs must be positive')
    config = RobotClientConfig.from_yaml(args.config)
    root = Path(config.evaluation_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        lock_ctx = _file_lock(root / '.dataset-upload.lock', nonblocking=True)
        with lock_ctx:
            manifests = ([root / args.evaluation_id / 'manifest.json'] if args.evaluation_id
                         else sorted(root.glob('*/manifest.json')))
            emit('batch_start', manifests=len(manifests),
                 retry_confirmed=args.retry_confirmed, limit_runs=args.limit_runs)
            api = _create_api(config)
            try:
                result = upload_batch(
                    root, manifests, api,
                    retry_confirmed=args.retry_confirmed, limit=args.limit_runs, config=config,
                )
            finally:
                api.close()
            print(f"Uploaded and verified {result['counts'].get('succeeded_runs', 0)} LeRobot datasets.")
            return 1 if result['failures'] else 0
    except BlockingIOError:
        emit('already_running', message='Another upload batch holds the lock; no duplicate started')
        return 0


if __name__ == '__main__':
    sys.exit(main())
