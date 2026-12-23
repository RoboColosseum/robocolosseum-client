"""Offline tests for dataset_upload batch/redaction and ActionSkipped stop guard."""
import json
from types import SimpleNamespace

from colosseum_client import dataset_upload as upload
from colosseum_client.diagnostics import ActionSkipped
from colosseum_client.evaluation import INTERRUPT, execution_stop_requested


def test_safe_detail_redacts_urls_and_tokens():
    class FakeResponse:
        def json(self):
            return {
                'detail': [
                    {'loc': ['body', 'url'], 'type': 'value_error', 'msg': 'bad https://secret.example/x bearer abc123'},
                    {'loc': ['header'], 'type': 'auth', 'msg': 'token=topsecret password=pw'},
                ]
            }

    cleaned = upload.safe_detail(FakeResponse())
    assert len(cleaned) == 2
    assert 'https://secret.example/x' not in cleaned[0]['msg']
    assert 'abc123' not in cleaned[0]['msg']
    assert 'topsecret' not in cleaned[1]['msg']
    assert 'pw' not in cleaned[1]['msg']


def test_upload_batch_skips_confirmed_honors_limit_and_writes_progress(tmp_path):
    ev = tmp_path / 'eval-1'
    for rid in ('run-a', 'run-b', 'run-c'):
        (ev / rid / 'lerobot' / 'meta').mkdir(parents=True)
        (ev / rid / 'lerobot' / 'meta' / 'info.json').write_text('{}')
    assignment = {'id': 'eval-1', 'runs': [{'id': 'run-a'}, {'id': 'run-b'}, {'id': 'run-c'}]}
    manifest = ev / 'manifest.json'
    manifest.write_text(json.dumps({'assignment': assignment, 'datasets_uploaded': {'run-a': True}}))

    uploaded = []

    class FakeAPI:
        last_request = None
        last_error = None

        def request(self, method, path):
            self.last_request = {'method': method, 'route': path}
            return assignment

        def upload_dataset(self, run_id, dataset):
            uploaded.append(run_id)

    result = upload.upload_batch(tmp_path, [manifest], FakeAPI(), limit=1)
    assert uploaded == ['run-b']
    assert result['counts']['already_confirmed_runs'] == 1
    assert result['counts']['succeeded_runs'] == 1
    assert result['complete'] is True
    assert json.loads(manifest.read_text())['datasets_uploaded'] == {'run-a': True, 'run-b': True}
    progress = json.loads((tmp_path / 'dataset-upload-progress.json').read_text())
    assert progress['complete'] is True


def test_execution_stop_requested_and_action_skipped():
    import asyncio
    from colosseum_client.diagnostics import ACTION_EXECUTION_SKIPPED, execute_robot_action_async

    INTERRUPT.clear()
    assert execution_stop_requested() is False
    INTERRUPT.set()
    try:
        assert execution_stop_requested() is True
    finally:
        INTERRUPT.clear()

    class _StopRobot:
        def execute(self, action):
            raise ActionSkipped('operator stopped')

    async def _run_sync(fn, *args):
        return fn(*args)

    result = asyncio.run(execute_robot_action_async(_StopRobot(), [0.0], 0, _run_sync, True))
    assert result is ACTION_EXECUTION_SKIPPED
