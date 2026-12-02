"""AI drives: camera recording, the operator's score and sending the drive to the Router as an individual drive."""
import json
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from colosseum_client import individual_drives, rover_ui
from colosseum_client.drive_recorder import DriveRecorder
from colosseum_client.navigation import FRONT_CAMERA, REAR_CAMERA
from colosseum_client.rover_harness import MODELS

from test_rover_harness import SCRIPTED, Scripted, drive, finish
from test_rover_ui import config, connect, page, state, wait_until  # noqa: F401  (the page fixture)

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                          'stream=width,height,nb_read_frames', '-of', 'json', str(path)], capture_output=True, text=True)
    return json.loads(out.stdout)['streams'][0]


class Frames:
    """A link's latest_frames(): the front changes every call, the rear changes size half-way."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        front = np.full((48, 64, 3), self.calls % 255, dtype=np.uint8)
        rear = np.zeros((24, 32, 3) if self.calls < 4 else (30, 40, 3), dtype=np.uint8)
        return {FRONT_CAMERA: (front, float(self.calls)), REAR_CAMERA: (rear, 1.0)}


def test_the_recorder_writes_one_mp4_per_camera_at_a_fixed_rate(tmp_path):
    frames = Frames()
    recorder = DriveRecorder(frames, tmp_path / 'run', {'front': FRONT_CAMERA, 'rear': REAR_CAMERA}, fps=10)
    recorder.start()
    time.sleep(0.8)
    videos = recorder.stop()
    assert set(videos) == {'front', 'rear'} and not recorder.errors
    front, rear = videos['front'], videos['rear']
    assert front['frames'] >= 5 and front['unique_frames'] == front['frames']
    assert rear['unique_frames'] == 1 and rear['frames'] == front['frames']  # a stalled stream repeats its frame
    assert probe(front['path']) == {'width': 64, 'height': 48, 'nb_read_frames': str(front['frames'])}
    assert probe(rear['path'])['width'] == 32  # later frames of another size are scaled to the first one
    assert front['first_frame_at'] >= recorder.started_at


def test_a_camera_that_never_delivers_has_no_file(tmp_path):
    recorder = DriveRecorder(lambda: {}, tmp_path / 'run', {'front': FRONT_CAMERA}, fps=20).start()
    time.sleep(0.2)
    assert recorder.stop() == {}


def mp4(path):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=black:s=32x32:d=0.2',
                    '-c:v', 'libx264', str(path)], check=True)
    return str(path)


def saved_drive(tmp_path, **changes):
    folder = tmp_path / 'ai-drives'
    (folder / 'rc-1').mkdir(parents=True)
    record = {'run_id': 'rc-1', 'ride_id': 156341, 'bot': 'rover-one', 'label': 'Model X', 'model_id': 'model-x',
              'model': 'model-x-001', 'provider': 'google', 'instructions': ['Drive to the tree.', 'Come back.'],
              'started': 1796159340.5, 'ended': 1796159440.25, 'outcome': 'done', 'note': 'Back at the start.',
              'step': 12, 'stages': [], 'log': [{'step': 1, 'text': 'forward'}],
              'videos': {'rear': {'path': mp4(folder / 'rc-1' / 'rear.mp4')}, 'front': {'path': mp4(folder / 'rc-1' / 'front.mp4')}}}
    record.update(changes)
    path = folder / 'rc-1.json'
    path.write_text(json.dumps(record))
    return path


class FakeRouter:
    def __init__(self, state='uploading'):
        self.calls, self.state = [], state

    def request(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path == '/individual':
            return {'id': 'drv_1', 'state': self.state, 'review': 'pending'}
        return {'id': 'drv_1', 'state': 'collecting', 'review': 'pending'}

    def upload_to(self, route, path):
        self.calls.append(('UPLOAD', route, Path(path).name))


def test_a_scored_drive_is_registered_uploaded_and_submitted(tmp_path):
    path = saved_drive(tmp_path)
    cfg = replace(config(tmp_path), scene='Park', evaluator='Operator')
    router = FakeRouter()
    drive = individual_drives.send(path, cfg, {'success': False, 'partial': 40, 'comment': ' Missed the way back. '},
                                   api=router)
    assert drive['state'] == 'collecting'
    (_, route, body), up_front, up_rear, submit = router.calls
    assert route == '/individual' and body['run_id'] == 'rc-1' and body['ride_id'] == '156341'
    assert body['model'] == {'id': 'model-x-001', 'provider': 'google', 'name': 'Model X'}
    assert body['partial_success'] == 0.4 and body['success'] is False and body['comment'] == 'Missed the way back.'
    assert body['cameras'] == ['front', 'rear'] and body['robot_id'] == cfg.robot_type and body['scene'] == 'Park'
    assert body['self_report'] == {'outcome': 'done', 'note': 'Back at the start.', 'steps': 12}
    assert body['harness']['log'] == [{'step': 1, 'text': 'forward'}] and 'operator' not in body['harness']
    assert up_front == ('UPLOAD', '/individual/drv_1/videos/front', 'front.mp4') and up_rear[2] == 'rear.mp4'
    assert submit[:2] == ('POST', '/individual/drv_1/submit')
    record = json.loads(path.read_text())
    assert record['operator']['partial'] == 40 and record['router']['state'] == 'collecting'
    assert record['router']['drive_id'] == 'drv_1'
    # a second send of the same drive (already submitted) only registers it again; the Router returns it as is
    router = FakeRouter(state='collecting')
    individual_drives.send(path, cfg, api=router)
    assert [call[1] for call in router.calls] == ['/individual']


def test_a_success_counts_as_full_progress_and_a_huge_log_is_trimmed(tmp_path):
    path = saved_drive(tmp_path, log=[{'step': i, 'text': 'x' * 2000} for i in range(2000)])
    body = individual_drives.payload(json.loads(path.read_text()), config(tmp_path), {'success': True, 'partial': 0})
    assert body['partial_success'] == 1.0
    assert body['harness']['log_trimmed'] and len(json.dumps(body['harness'])) <= individual_drives.MAX_HARNESS_BYTES


@pytest.mark.parametrize('changes, reason', [({'ride_id': None}, 'No ride'), ({'ended': None}, 'not ended'),
                                             ({'videos': {}}, 'no camera recording')])
def test_drives_that_cannot_be_sent(tmp_path, changes, reason):
    path = saved_drive(tmp_path, **changes)
    with pytest.raises(individual_drives.NotSendable, match=reason):
        individual_drives.payload(json.loads(path.read_text()), config(tmp_path), {'success': True, 'partial': 0})


def test_a_failed_send_is_recorded_and_can_be_repeated(tmp_path):
    path = saved_drive(tmp_path)

    class Down(FakeRouter):
        def request(self, method, path, body=None):
            raise RuntimeError('Evaluation API 503: unavailable')

    with pytest.raises(RuntimeError):
        individual_drives.send(path, config(tmp_path), {'success': True, 'partial': 100, 'comment': ''}, api=Down())
    assert json.loads(path.read_text())['router']['state'] == 'failed'
    assert individual_drives.send(path, config(tmp_path), api=FakeRouter())['state'] == 'collecting'


def test_the_page_records_both_cameras_then_scores_and_sends_the_drive(page, monkeypatch):
    operator, call = page
    assert operator.record_drives
    connect(call)
    assert set(operator.link.cameras) == {FRONT_CAMERA, REAR_CAMERA}  # the rear camera is captured for recording
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED,))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: Scripted([drive(seconds=0.5), finish()]))
    status, body = call('/api/harness/start', {'model': 'scripted-1', 'instruction': 'Drive to the tree.'})
    assert status == 200, body
    assert wait_until(lambda: (state(call)['harness'].get('result') or {}).get('send', {}).get('state') == 'unscored', 15)
    result = state(call)['harness']['result']
    assert set(result['videos']) == {'front', 'rear'} and result['videos']['front']['frames'] > 0
    assert result['router_ready'] and result['score'] is None
    record = json.loads(Path(state(call)['harness']['ride']['record']).read_text())
    assert Path(record['videos']['front']['path']).is_file() and record['recording']['started_at']
    status, body = call('/api/harness/score', {'run_id': result['run_id'], 'success': False, 'partial': 150})
    assert status == 409 and 'between 0 and 100' in json.loads(body)['error']
    status, body = call('/api/harness/score', {'run_id': 'rc-other', 'success': True, 'partial': 100})
    assert status == 409 and 'no longer the last one' in json.loads(body)['error']
    router = FakeRouter()
    monkeypatch.setattr(individual_drives, 'EvalAPI', lambda cfg: router)
    status, body = call('/api/harness/score', {'run_id': result['run_id'], 'success': False, 'partial': 50,
                                               'comment': 'Stopped short of the tree.'})
    assert status == 200, body
    assert wait_until(lambda: state(call)['harness']['result']['send']['state'] == 'sent', 10)
    sent = state(call)['harness']['result']
    assert sent['send']['drive_id'] == 'drv_1' and sent['score']['comment'] == 'Stopped short of the tree.'
    assert router.calls[0][2]['partial_success'] == 0.5 and router.calls[0][2]['cameras'] == ['front', 'rear']
    status, body = call('/api/harness/score', {'run_id': result['run_id'], 'success': True, 'partial': 100})
    assert status == 409 and 'already sent' in json.loads(body)['error']
    html = call('/open')[1].decode()
    assert 'id="aiScore"' in html and 'Send to the Router' in html
