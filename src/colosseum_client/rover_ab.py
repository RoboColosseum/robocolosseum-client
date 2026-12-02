"""The Router side of an Open track comparison the operator page runs itself.

The operator chooses Policy A and Policy B; the page drives each one with its own AI driver (rover_harness) on its own
FrodoBots ride. The Router still runs the comparison as an ordinary Open assignment, so it reaches the leaderboard:

1. ``GET /api/eval/deployments/available`` → the deployment of each chosen model (revision ``rover-v3``);
2. ``POST /api/eval/next`` with ``deployment_ids: [A, B]`` (local inference; the Router keeps the order);
3. per run, the local control WebSocket (prepare → ready → started → heartbeats → finish), then the run's videos,
   its LeRobot dataset and its FrodoBots ride (``/runs/{run}/source``);
4. ``POST /api/eval/assignments/{id}/result`` with both outcomes and the preference.
"""
from __future__ import annotations

import threading
from urllib.parse import quote, urlsplit, urlunsplit

from websockets.sync.client import connect

from .evaluation import EvalAPI
from .local_protocol import decode_control, encode_control
from .navigation import ROVER_TYPE

HARNESS_REVISION = 'rover-v3'  # the deployments whose model this page's AI drivers serve
CAMERAS = ['front_image', 'rear_image']
HEARTBEAT_S = 15.0  # the Router drops a run that is silent for 60 s
PROVIDERS = ('openai', 'anthropic', 'google')


class ComparisonError(RuntimeError):
    pass


def deployment_for(spec, deployments, revision=HARNESS_REVISION):
    """The Router deployment that serves ``spec`` (a rover_harness ModelSpec) with this page's driver."""
    matches = [item for item in deployments
               if (item.get('model') or {}).get('name') == spec.model and (item.get('model') or {}).get('revision') == revision]
    if not matches:
        raise ComparisonError(f'{spec.label} is not registered on the Router for this client ({spec.model}, {revision})')
    return matches[0]['id']


class RunControl:
    """One run's local control WebSocket: it marks the run started on the Router and keeps it alive until finish."""

    def __init__(self, url, headers, run_id, *, open_timeout=20, heartbeat_s=HEARTBEAT_S):
        self.url, self.headers, self.run_id = url, headers, run_id
        self.open_timeout, self.heartbeat_s = open_timeout, heartbeat_s
        self.connection = None
        self.model = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._beat = None
        self.error = ''

    def _receive(self, timeout):
        message = decode_control(self.connection.recv(timeout=timeout))
        if message.get('type') == 'error':
            raise ComparisonError(f"Router refused the run: {message.get('message', 'error')}")
        return message

    def start(self):
        """prepare → ready → started; returns the model the Router assigned to this run."""
        self.connection = connect(self.url, additional_headers=self.headers, open_timeout=self.open_timeout,
                                  max_size=65536, proxy=None)
        prepare = self._receive(self.open_timeout)
        if prepare.get('type') != 'prepare' or prepare.get('run_id') != self.run_id:
            raise ComparisonError('Unexpected preparation from the Router')
        self.model = prepare.get('model') or {}
        with self._lock:
            self.connection.send(encode_control({**prepare, 'type': 'ready'}))
            started = self._receive(self.open_timeout)
        if started.get('type') != 'started' or started.get('run_id') != self.run_id:
            raise ComparisonError('The Router did not start the run')
        self._beat = threading.Thread(target=self._heartbeats, name='colosseum-run-heartbeat', daemon=True)
        self._beat.start()
        return self.model

    def _heartbeats(self):
        while not self._stop.wait(self.heartbeat_s):
            try:
                with self._lock:
                    self.connection.send(encode_control({'type': 'heartbeat', 'run_id': self.run_id}))
                    self._receive(30)
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'[:200]
                return

    def finish(self):
        """Tell the Router the run ended; it then accepts the run's videos and dataset."""
        self._stop.set()
        if self._beat is not None:
            self._beat.join(timeout=35)
        with self._lock:
            self.connection.send(encode_control({'type': 'finish', 'run_id': self.run_id}))
            finished = self._receive(30)
        if finished.get('type') != 'finished':
            raise ComparisonError('The Router did not confirm the end of the run')
        self.close()

    def close(self):
        self._stop.set()
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass


class RouterComparison:
    """HTTP and WebSocket calls to the Router for one client-chosen Open comparison."""

    def __init__(self, config, api=None):
        self.config = config
        self.api = api or EvalAPI(config)

    def deployments(self):
        return self.api.request('GET', f'/deployments/available?robot_id={ROVER_TYPE}&track=open')['deployments']

    def create(self, deployment_a, deployment_b, *, instruction, scene='', bot='', max_steps=3000):
        body = {'robot_id': ROVER_TYPE, 'track': 'open', 'inference_mode': 'local', 'llm_providers': list(PROVIDERS),
                'instruction': instruction, 'scene': scene, 'evaluator': self.config.evaluator or '', 'bot': bot,
                'cameras': CAMERAS, 'recording': True, 'test': False, 'max_steps': max_steps,
                'deployment_ids': [deployment_a, deployment_b]}
        return self.api.request('POST', '/next', body)

    def control(self, run_id):
        parts = urlsplit(self.config.url)
        url = urlunsplit((parts.scheme, parts.netloc, f'/api/eval/runs/{run_id}/local', '', ''))
        headers = {'Authorization': f'Bearer {self.config.token}',
                   'X-Colosseum-Institution': quote(self.config.institution.strip(), safe='')}
        return RunControl(url, headers, run_id)

    def upload_videos(self, run_id, videos):
        for camera in CAMERAS:
            self.api.upload(run_id, camera, videos[camera])

    def upload_dataset(self, run_id, root):
        self.api.upload_dataset(run_id, root)

    def source(self, run_id, *, frodobots_run_id, ride_id, bot, started_at, ended_at):
        return self.api.request('POST', f'/runs/{run_id}/source', {
            'frodobots_run_id': frodobots_run_id, 'ride_id': str(ride_id or ''), 'bot': bot or '',
            'started_at': float(started_at), 'ended_at': float(ended_at)})

    def result(self, assignment_id, outcomes, preference, feedback):
        return self.api.request('POST', f'/assignments/{assignment_id}/result',
                                {'outcomes': outcomes, 'preference': preference, 'feedback': feedback})

    def abort(self, assignment_id, reason):
        return self.api.request('POST', f'/assignments/{assignment_id}/abort', {'reason': reason[:2000]})
