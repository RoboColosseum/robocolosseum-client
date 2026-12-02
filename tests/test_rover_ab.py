"""Open track comparisons the operator page runs itself: the 10 Hz recording, the run's LeRobot dataset, the Router's
local run protocol, and the page flow (Policy A, reset, Policy B, compare, submit)."""
import json
import math
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from websockets.sync.server import serve

from colosseum_client import rover_ab, rover_dataset, rover_ui
from colosseum_client.local_protocol import decode_control, encode_control
from colosseum_client.navigation import FRONT_CAMERA, REAR_CAMERA
from colosseum_client.rover_harness import MODELS
from colosseum_client.run_recorder import RunRecorder

from test_rover_harness import SCRIPTED, Scripted, drive, finish
from test_rover_ui import connect, page, state, wait_until  # noqa: F401  (the page fixture)

pytestmark = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')

ROUTER_FILES = {'data/chunk-000/file-000.parquet', 'meta/info.json', 'meta/stats.json', 'meta/tasks.parquet',
                'meta/episodes/chunk-000/file-000.parquet', 'meta/colosseum.json',
                'videos/observation.images.front_image/chunk-000/file-000.mp4',
                'videos/observation.images.rear_image/chunk-000/file-000.mp4'}
WUHAN_FEATURES = {'action', 'observation.state', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index',
                  'extra.gps', 'extra.gps_quality', 'extra.goal_gps', 'extra.position_m', 'extra.goal_m',
                  'extra.camera_valid', 'extra.capture_time_ms', 'extra.bot_index', 'extra.control_age_s',
                  'observation.images.front_image', 'observation.images.rear_image'}


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                          'stream=width,height,nb_read_frames', '-of', 'json', str(path)], capture_output=True, text=True)
    stream = json.loads(out.stdout)['streams'][0]
    return int(stream['width']), int(stream['height']), int(stream['nb_read_frames'])


class Rover:
    """What a link gives the recorder: frames (the rear arrives late), the rover's reports and the held command."""

    def __init__(self):
        self.calls = 0
        self.lat = 9.7915

    def frames(self):
        self.calls += 1
        now = time.monotonic()
        frames = {FRONT_CAMERA: (np.full((576, 1024, 3), self.calls % 255, dtype=np.uint8), now)}
        if self.calls > 3:
            frames[REAR_CAMERA] = (np.zeros((270, 480, 3), dtype=np.uint8), now)
        return frames

    def report(self):
        self.lat += 0.00001
        return ({'latitude': self.lat, 'longitude': -84.1059, 'orientation': 120.0, 'speed': 0.4, 'battery': 87,
                 'gps_signal': 31.5, 'signal_level': 4, 'vibration': 0.02, 'lamp': 0, 'timestamp': time.time(),
                 'accels': [[0.1, 0.0, 9.8, 1.0], [0.11, 0.01, 9.81, 1.1]], 'gyros': [[0.0, 0.2, 0.0, 1.1]],
                 'mags': [[30, -2, -20, 1.1]], 'rpms': [[10, 11, 12, 13, 1.1]]}, time.monotonic())

    def command(self):
        return 0.5, -0.25, time.time() - 0.2


def record(folder, seconds=0.8):
    rover = Rover()
    recorder = RunRecorder(rover.frames, rover.report, rover.command, folder).start()
    time.sleep(seconds)
    return recorder.stop()


def test_the_recorder_writes_both_cameras_at_640x480_with_one_row_per_frame(tmp_path):
    recording = record(tmp_path / 'run')
    rows = recording['rows']
    assert len(rows) >= 5 and not recording['errors']
    for camera in ('front_image', 'rear_image'):
        assert probe(recording['videos'][camera]) == (640, 480, len(rows))
        assert recording['stats'][camera]['count'] == [len(rows)]
    assert not rows[0]['cameras']['rear_image']['valid'] and rows[-1]['cameras']['rear_image']['valid']
    assert rows[0]['cameras']['front_image']['valid'] and rows[-1]['report']['rpms'] == [10, 11, 12, 13, 1.1]
    assert rows[-1]['command'][:2] == [0.5, -0.25]


def test_a_run_becomes_a_lerobot_episode_in_the_router_layout(tmp_path):
    recording = record(tmp_path / 'run')
    root = rover_dataset.build(recording, tmp_path / 'run' / 'lerobot', task='Drive to the nearest tree.',
                               context={'run_id': 'run_1', 'assignment_id': 'ev_1', 'side': 'A'})
    assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == ROUTER_FILES
    info = json.loads((root / 'meta/info.json').read_text())
    count = len(recording['rows'])
    assert info['robot_type'] == 'earth_rover_mini_plus' and info['fps'] == 10 and info['total_frames'] == count
    assert set(info['features']) == WUHAN_FEATURES
    assert info['features']['observation.state']['names'] == list(rover_dataset.STATE_NAMES)
    assert info['features']['observation.images.front_image']['shape'] == [480, 640, 3]
    table = pq.read_table(root / 'data/chunk-000/file-000.parquet').to_pylist()
    assert len(table) == count
    last = table[-1]
    state = dict(zip(rover_dataset.STATE_NAMES, last['observation.state']))
    assert state['speed'] == pytest.approx(0.4) and state['battery_level'] == 87 and state['orientation'] == 120
    assert state['accelerometer_z'] == pytest.approx(9.81) and state['gyroscope_y'] == pytest.approx(0.2)
    assert state['magnetometer_filtered_x'] == 30 and state['wheel_rpm_3'] == 13 and state['gps_signal'] == pytest.approx(31.5)
    assert last['action'] == pytest.approx([0.5, -0.25]) and last['extra.control_age_s'] >= 0.15
    final = table[-1]['extra.gps'][:2]
    assert all(row['extra.goal_gps'] == final for row in table)  # no navigation goal: the run's final fix
    assert table[0]['extra.position_m'] == pytest.approx([0.0, 0.0]) and table[-1]['extra.position_m'][1] > 0
    assert table[-1]['extra.goal_m'] == pytest.approx(table[-1]['extra.position_m'], abs=1e-3)
    assert table[0]['extra.camera_valid'] == [1.0, 0.0] and table[-1]['extra.camera_valid'] == [1.0, 1.0]
    assert table[-1]['extra.capture_time_ms'] > 1.7e12 and table[-1]['extra.bot_index'] == 0
    context = json.loads((root / 'meta/colosseum.json').read_text())
    assert (context['run_id'], context['assignment_id'], context['side']) == ('run_1', 'ev_1', 'A')
    assert context['published_names']['observation.images.front_image'] == 'observation.images.front'
    assert json.loads((root / 'meta/stats.json').read_text())['observation.images.rear_image']['count'] == [count]


def test_missing_report_fields_are_zero():
    assert rover_dataset.state_vector(None) == [0.0] * 22
    partial = rover_dataset.state_vector({'latitude': 1.5, 'rpms': [[5, 6]], 'speed': float('nan')})
    assert partial[3] == 1.5 and partial[18:22] == [5.0, 6.0, 0.0, 0.0] and partial[0] == 0.0
    assert len(rover_dataset.STATE_NAMES) == 22 and math.isclose(rover_dataset.metres((0, 0), (0, 1))[0], 111194.9, rel_tol=1e-4)


def test_run_control_speaks_the_routers_local_protocol():
    seen = {'heartbeats': 0, 'headers': None, 'ready': None}
    model = {'model_type': 'llm', 'name': 'scripted-1', 'url': 'https://api.example.com/v1', 'revision': 'rover-v3',
             'action_space': 'base_velocity', 'action_dim': 2, 'control_hz': 10, 'max_horizon': 50}

    def router(ws):
        seen['headers'] = ws.request.headers
        ws.send(encode_control({'type': 'prepare', 'protocol_version': 1, 'run_id': 'run_A', 'preparation_id': 'p1',
                                'model': model, 'test': False}))
        seen['ready'] = decode_control(ws.recv())
        ws.send(encode_control({'type': 'started', 'run_id': 'run_A'}))
        while True:
            message = decode_control(ws.recv())
            if message['type'] == 'heartbeat':
                seen['heartbeats'] += 1
                ws.send(encode_control({'type': 'heartbeat', 'run_id': 'run_A'}))
            elif message['type'] == 'finish':
                ws.send(encode_control({'type': 'finished', 'run_id': 'run_A'}))
                return

    with serve(router, '127.0.0.1', 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'ws://127.0.0.1:{server.socket.getsockname()[1]}/api/eval/runs/run_A/local'
        control = rover_ab.RunControl(url, {'Authorization': 'Bearer t', 'X-Colosseum-Institution': 'Lab'}, 'run_A',
                                      heartbeat_s=0.1)
        assert control.start()['name'] == 'scripted-1'
        time.sleep(0.45)
        control.finish()
        server.shutdown()
    assert seen['ready']['type'] == 'ready' and seen['ready']['preparation_id'] == 'p1'
    assert seen['ready']['model']['name'] == 'scripted-1' and seen['heartbeats'] >= 2
    assert seen['headers'].get('Authorization') == 'Bearer t' and not control.error


SCRIPTED_B = replace(SCRIPTED, id='scripted-2', model='scripted-2', label='Scripted B')


class FakeRouter:
    """RouterComparison's calls, recorded: the page never talks to a real Router in these tests."""

    def __init__(self):
        self.calls = []
        self.datasets = {}
        self.models = {}

    def deployments(self):
        return [{'id': f'dep-{name}', 'model': {'name': name, 'revision': 'rover-v3'}} for name in ('scripted-1', 'scripted-2')]

    def create(self, a, b, **kwargs):
        self.calls.append(('create', a, b, kwargs))
        self.models = {'run_A': a.removeprefix('dep-'), 'run_B': b.removeprefix('dep-')}
        return {'id': 'ev_test', 'runs': [{'id': 'run_A', 'side': 'A'}, {'id': 'run_B', 'side': 'B'}]}

    def control(self, run_id):
        router = self

        class Control:
            model = None

            def start(self):
                router.calls.append(('start', run_id))
                self.model = {'name': router.models[run_id]}
                return self.model

            def finish(self):
                router.calls.append(('finish', run_id))

            def close(self):
                router.calls.append(('close', run_id))
        return Control()

    def upload_videos(self, run_id, videos):
        self.calls.append(('videos', run_id, sorted(videos)))
        assert all(Path(path).is_file() for path in videos.values())

    def upload_dataset(self, run_id, root):
        self.datasets[run_id] = {str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file()}

    def source(self, run_id, **kwargs):
        self.calls.append(('source', run_id, kwargs))

    def result(self, assignment_id, outcomes, preference, feedback):
        self.calls.append(('result', assignment_id, outcomes, preference, feedback))

    def abort(self, assignment_id, reason):
        self.calls.append(('abort', assignment_id, reason))


def ab(call):
    return state(call)['ab']


def uploaded(call, side):
    return all(value == 'done' for value in ab(call)['sides'][side]['uploads'].values())


@pytest.fixture
def comparison(page, monkeypatch):
    operator, call = page
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED, SCRIPTED_B))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: Scripted([drive(seconds=0.4), finish()], spec=spec))
    router = FakeRouter()
    monkeypatch.setattr(rover_ab, 'RouterComparison', lambda config: router)
    connect(call)
    return operator, call, router


def start(call, **extra):
    body = {'model_a': 'scripted-1', 'model_b': 'scripted-2', 'instruction': 'Drive to the nearest tree.',
            'scene': 'Garden', 'max_steps': 20, 'max_minutes': 5, **extra}
    return call('/api/ab/start', body)


def test_the_page_runs_policy_a_then_b_and_submits_the_comparison(comparison):
    operator, call, router = comparison
    status, body = start(call, model_b='scripted-1')
    assert status == 409 and 'two different models' in json.loads(body)['error']
    assert call('/api/ab/run_b', {})[0] == 409
    status, body = start(call)
    assert status == 200, body
    assert router.calls[0][:3] == ('create', 'dep-scripted-1', 'dep-scripted-2')
    assert router.calls[0][3]['instruction'] == 'Drive to the nearest tree.' and router.calls[0][3]['scene'] == 'Garden'
    assert wait_until(lambda: ab(call)['phase'] == 'reset', 15)
    assert start(call)[0] == 409  # one comparison at a time
    assert wait_until(lambda: uploaded(call, 'A'), 20)
    a = ab(call)['sides']['A']
    assert a['outcome'] == 'done' and a['ride_id'] and a['frodobots_run_id'].startswith('rc-')
    assert not operator.link.riding  # the reset happens with no ride open
    assert ('start', 'run_A') in router.calls and ('finish', 'run_A') in router.calls
    status, body = call('/api/ab/submit', {'scores': {}, 'preference': 'A'})
    assert status == 409 and 'Both policies must run' in json.loads(body)['error']
    assert call('/api/ab/run_b', {})[0] == 200
    assert wait_until(lambda: ab(call)['phase'] == 'compare' and uploaded(call, 'B'), 25)
    assert router.datasets['run_A'] == ROUTER_FILES and router.datasets['run_B'] == ROUTER_FILES
    sources = {call_[1]: call_[2] for call_ in router.calls if call_[0] == 'source'}
    assert sources['run_A']['frodobots_run_id'] == a['frodobots_run_id'] and sources['run_A']['ride_id'] == a['ride_id']
    assert sources['run_B']['ended_at'] > sources['run_B']['started_at']
    status, body = call('/api/ab/submit', {'scores': {'A': {'success': False, 'partial': 40}, 'B': {'success': True}},
                                           'preference': 'maybe'})
    assert status == 409 and 'A, B or tie' in json.loads(body)['error']
    status, body = call('/api/ab/submit', {'scores': {'A': {'success': False, 'partial': 40}, 'B': {'success': True}},
                                           'preference': 'B', 'comment': 'B reached the tree.'})
    assert status == 200, body
    result = next(call_ for call_ in router.calls if call_[0] == 'result')
    assert result[1:] == ('ev_test', {'A': {'success': False, 'partial_success': 0.4},
                                      'B': {'success': True, 'partial_success': 1.0}}, 'B', 'B reached the tree.')
    assert ab(call)['phase'] == 'submitted'
    record = json.loads(Path(state(call)['harness']['ride']['record']).read_text())
    assert record['recording']['frames'] > 0 and set(record['videos']) == {'front_image', 'rear_image'}


def test_a_comparison_can_be_discarded_between_runs(comparison):
    operator, call, router = comparison
    assert start(call)[0] == 200
    assert wait_until(lambda: ab(call)['phase'] == 'reset', 15)
    assert call('/api/ab/discard', {})[0] == 200
    assert ab(call) is None and router.calls[-1][:2] == ('abort', 'ev_test')


def test_a_policy_the_router_does_not_serve_is_refused(comparison, monkeypatch):
    operator, call, router = comparison
    monkeypatch.setattr(router, 'deployments', lambda: [])
    status, body = start(call)
    assert status == 409 and 'not registered on the Router' in json.loads(body)['error']
    assert ab(call) is None
