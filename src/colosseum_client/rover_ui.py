"""Local operator page for Earth Rover trials.

It runs the same evaluation flow as ``colosseum-robot`` in a background thread;
every question the terminal would ask is shown as a form on the page, with the
rover's live camera, telemetry, a map, manual drive controls for positioning the
rover between trials, an abort button and the submitted results. Serves on
localhost only, like the Earth Rovers SDK dashboard.

Each track has its own page: /open runs Open track A/B comparisons as steps
(instruction, Trial A, drive back, Trial B, compare, submitted) with each
side's model, path and result; /fine-tuning runs one policy per trial on a
mission's fixed task. / lets the operator pick one. Both pages take the Router
and Policy Server URLs pasted by the operator; see docs/earth-rover-open-track.md.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import queue
import re
import secrets
import sys
import threading
import time
import webbrowser
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx

from . import evaluation, rover_ab, rover_dataset
from .run_recorder import RunRecorder, available as recorder_available
from .navigation import FRONT_CAMERA, REAR_CAMERA, ROVER_TYPE
from .rover_harness import MODELS, HarnessRun, find, make_harness
from .rover_harness.base import MAX_RUN_S, MAX_STAGES, MAX_STEPS, instruction_list
from .rover_harness.base import PAGE_SILENT_S
from .robot_config import RobotClientConfig
from .robots.earth_rover import make_link, use_shared_link
from .robots.earth_rover.session import MissionRequired

STOP_SENTINEL = object()
MANUAL_HZ = 10
MANUAL_TTL_S = 0.5  # the page streams a held key at 10 Hz; silence means the page is gone
HALT_WAIT_S = 15.0
STATIC = Path(__file__).parent / 'rover_ui_static'
VENDOR = Path(__file__).parent / 'robots' / 'earth_rover' / 'vendor'  # the SDK's Agora web client, shared with the link
STATIC_ROOTS = {'vendor': VENDOR}
STATIC_TYPES = {'.js': 'application/javascript', '.css': 'text/css', '.png': 'image/png'}

# The evaluation flow's questions, by kind, so the page can show the Open track as steps instead of raw prompts.
# Order matters: the first match wins.
PROMPT_KINDS = (
    ('instruction', re.compile(r'^Instruction:')),
    ('scene', re.compile(r'^Scene / setup:')),
    ('mission', re.compile(r'^Select mission number')),
    ('task', re.compile(r'^Select task number')),
    ('restore', re.compile(r'^(?P<side>A|B|trial): restore the scene')),
    ('confirm', re.compile(r'^Confirm this physical trial')),
    ('score', re.compile(r'^(?P<side>A|B|trial) navigation score')),
    ('difficulty', re.compile(r'^Task difficulty')),
    ('preference', re.compile(r'^Preference \(A/B/tie\)')),
    ('feedback', re.compile(r'^Feedback')),
    ('continue', re.compile(r'^Continue with the next evaluation')),
)
# What the flow prints when a trial ends, as the page names it.
TRIAL_ENDINGS = (
    ('Policy declared the task done', 'policy stopped'),
    ('navigation timeout', 'time limit'),
    ('Trial interrupted by the operator', 'aborted'),
)
PROVIDERS = {'api.openai.com': 'OpenAI', 'api.anthropic.com': 'Anthropic', 'api.x.ai': 'xAI',
             'generativelanguage.googleapis.com': 'Google'}
PATH_SAMPLE_S = 0.5
MODEL_CHECK_TTL_S = 600.0  # how often the page re-checks each model's API key and ID
RUN_STEPS = (5, 200)  # the operator's choice of step limit per AI drive
RUN_MINUTES = (1, 60)  # and of time limit
MAX_INSTRUCTION_CHARS = 1000
PROMPT_FIELD_CHARS = 2000  # frodobots_web's robocolosseum_prompt limit
PATH_MIN_STEP_M = 0.3


def classify_prompt(prompt):
    """(kind, side) of a question from the evaluation flow; (None, None) for anything else."""
    text = prompt.strip()
    for kind, pattern in PROMPT_KINDS:
        match = pattern.match(text)
        if match:
            return kind, match.groupdict().get('side')
    return None, None


def metres(a, b):
    """Great-circle distance between two (latitude, longitude) pairs."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * math.atan2(math.sqrt(h), math.sqrt(1 - h))


def _ws_url(text, default_scheme, what):
    """A ws:// or wss:// URL from what the operator pasted: a browser address (http/https), a ws URL or a bare host.

    A browser address keeps only its host (the operator may paste a dashboard link); a ws/wss URL keeps its path.
    """
    text = (text or '').strip()
    if '://' not in text:
        text = f'{default_scheme}://{text}'
    parts = urlsplit(text)
    scheme = parts.scheme.lower()
    websocket = {'https': 'wss', 'wss': 'wss', 'http': 'ws', 'ws': 'ws'}.get(scheme)
    if websocket is None or not parts.hostname:
        raise ValueError(f'Not a {what} URL: {text}')
    path = parts.path.rstrip('/') if scheme in ('ws', 'wss') else ''
    return urlunsplit((websocket, parts.netloc, path, '', ''))


def router_url(text):
    """The Router's WebSocket URL from a pasted https://, wss:// or bare-host address."""
    if not (text or '').strip():
        raise ValueError('Paste the Router URL')
    return _ws_url(text, 'wss', 'Router')


def policy_server_url(text):
    """The local Policy Server's WebSocket URL, or '' to use remote inference."""
    return _ws_url(text, 'ws', 'Policy Server') if (text or '').strip() else ''


def load_env_file(path):
    """KEY=VALUE lines from a .env file into os.environ (variables already set win); returns the names loaded.

    The client's .env holds the provider keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY), FRODOBOTS_SDK_TOKEN,
    COLOSSEUM_CLIENT_TOKEN and the service addresses (ROBOCOLOSSEUM_ROUTER_URL, FRODOBOTS_API_URL), so robot.yaml only
    names them (env:OPENAI_API_KEY) or leaves them out. Values are never printed.
    """
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        name, value = line.removeprefix('export ').split('=', 1)
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def bot_slug(text):
    """A bot slug as FrodoBots names it: lower case, words joined by '-' ('My Rover_One' → 'my-rover-one')."""
    return re.sub(r'[^a-z0-9]+', '-', str(text or '').strip().lower()).strip('-')


def client_token_set(token):
    return bool(token) and not token.startswith('REPLACE')


def placeholder_free(value):
    """A config value that was filled in (not empty, not an example's YOUR_… / REPLACE_… placeholder)."""
    return bool(value) and not str(value).startswith(('YOUR_', 'REPLACE'))


def new_comparison():
    side = lambda: {'model': None, 'provider': None, 'started': None, 'ended': None, 'start': None, 'end': None,
                    'path': [], 'outcome': None, 'score': None}
    return {'instruction': '', 'scene': '', 'side': None, 'sides': {'A': side(), 'B': side()}, 'difficulty': None,
            'preference': None, 'feedback': None, 'submitted': False, 'upload': '', 'uploaded': 0, 'folder': None,
            'created': time.time()}


class ManualDrive(threading.Thread):
    """The page's d-pad, with the SDK dashboard's rules: re-send the held command at 10 Hz,
    exactly one zero on release, and a zero when the page goes silent.

    The only caller of ``link.send``/``link.stop`` while no trial adapter holds the link.
    """

    def __init__(self, link, ttl_s):
        super().__init__(name='colosseum-manual-drive', daemon=True)
        self.link = link
        self.ttl_s = ttl_s
        self.lock = threading.Lock()
        self.command = (0.0, 0.0)
        self.stamp = time.monotonic()
        self.pending = False
        self.wake = threading.Event()
        self.stop_event = threading.Event()
        self.error = ''
        self.expiries = 0
        self._halt = None

    def set(self, linear, angular):
        with self.lock:
            self.command = (float(linear), float(angular))
            self.stamp = time.monotonic()
            self.pending = True
        self.wake.set()

    def halt(self, timeout=HALT_WAIT_S):
        """A confirmed stop (the rover's receipt), like the SDK's STOP button."""
        with self.lock:
            self.command = (0.0, 0.0)
            self.pending = False
            if self._halt is None:  # a halt already queued (the page's STOP and an AI driver's) serves both
                self._halt = (threading.Event(), [])
            done, outcome = self._halt
        self.wake.set()
        return bool(done.wait(timeout) and outcome and outcome[0])

    def run(self):
        while not self.stop_event.is_set():
            with self.lock:
                moving = self.command != (0.0, 0.0)
                if moving and time.monotonic() - self.stamp > self.ttl_s:
                    self.command, self.pending, moving = (0.0, 0.0), True, False
                    self.expiries += 1
                send, self.pending = self.pending or moving, False
                command = self.command
                halt, self._halt = self._halt, None
            try:
                if halt is not None:
                    done, outcome = halt
                    try:
                        outcome.append(bool(self.link.stop(confirm=True)))
                    finally:
                        done.set()
                elif send:
                    self.link.send(*command)
                self.error = ''
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'[:160]
            self.wake.wait(1 / MANUAL_HZ)
            self.wake.clear()

    def close(self):
        """End the thread; a rover that may still be moving gets one more zero after the join."""
        with self.lock:
            moving = self.command != (0.0, 0.0)
            self.command, self.pending, self._halt = (0.0, 0.0), False, None
        self.stop_event.set()
        self.wake.set()
        self.join(timeout=5)
        if moving:
            try:
                self.link.send(0.0, 0.0)
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'[:160]


class OperatorRover:
    """The rover as an AI driver (rover_harness.HarnessRun) sees it: the page's preview link for pictures and
    telemetry, and the page's single drive thread for commands, so nothing else sends to the rover meanwhile."""

    def __init__(self, operator):
        self.operator = operator

    def frame(self, camera):
        return self.operator._manual_link().latest_frames().get(camera)

    def telemetry(self):
        latest = self.operator._manual_link().latest_telemetry()
        return dict(latest[0]) if latest else None

    def command(self, forward, turn):
        operator = self.operator
        operator._manual(operator._manual_link()).set(forward, turn)
        operator.last_drive = (float(forward), float(turn))
        operator.last_command = (float(forward), float(turn), time.time())  # what a recording's action holds

    def halt(self):
        operator = self.operator
        operator.last_drive = (0.0, 0.0)
        operator.last_command = (0.0, 0.0, time.time())
        manual = operator.manual
        if manual is None or not manual.is_alive():
            manual = operator._manual(operator._manual_link())
        return manual.halt()


class Operator:
    """Bridges the evaluation flow's prompts and output to the page."""

    def __init__(self, config):
        self.config = config
        self.lock = threading.Lock()
        self.pending = None
        self.answers = queue.Queue()
        self.log = deque(maxlen=500)
        self.thread = None
        self.error = ''
        self.phase = 'idle'
        self.counter = 0
        self.link = None
        self.link_phase = 'disconnected'
        self.link_error = ''
        self.bot = config.adapter_config.get('bot_slug', '')
        self.manual = None
        self.claimed = False  # a trial adapter holds the shared link
        self.lamp = 0
        self.last_drive = (0.0, 0.0)
        self._router = (0.0, None)
        self.events = deque(maxlen=200)  # timestamped page-level events: connect, ride, trial, failures
        self._diag = (0.0, None)
        self.session_track = ''   # the running session's track ('open' shows the comparison steps)
        self.session_started = 0.0
        self.comparison = None    # the Open track comparison in progress: answers, sides, paths
        self.sampler = None
        self.harness_run = None   # an LLM driving the rover from the page (rover_harness), not an evaluation
        self.ride_thread = None   # the AI drive: start_ride, the model's run, end_ride
        self.ride = None
        self.ride_cancel = threading.Event()
        self.ride_cancel_reason = ''
        self.verify_keys = False  # check each model's key and ID in the background (off in tests: no network)
        self.model_checks = {}    # model id -> {'ok', 'error', 'at'}
        self.checker = None
        self.page_seen = time.monotonic()  # the page polls /api/state; a run stops when it goes silent
        # Each AI drive records both cameras, the rover's reports and the held command at 10 Hz from what the link
        # already receives (no wait for the FrodoBots recording).
        self.record_drives = bool(config.recording) and recorder_available()
        self.last_command = None  # (forward, turn, wall time) the AI driver holds
        # The Open track comparison this page runs: Policy A and Policy B chosen here, driven here, scored here.
        self.ab = None
        self.ab_lock = threading.RLock()
        self.ab_router = None
        self.ab_uploads = {}

    def event(self, text):
        stamp = time.strftime('%H:%M:%S')
        self.events.append(f'{stamp} {text}')
        print(f'[{stamp}] {text}', flush=True)

    def diagnostics(self):
        """The link's stream health, refreshed at most every 2 s (the browser transport asks its headless page)."""
        link = self.link if self.link is not None else self._live_link()
        if link is None or not hasattr(link, 'diagnostics'):
            return None
        checked, cached = self._diag
        if cached is not None and time.monotonic() - checked < 2.0:
            return cached
        try:
            cached = link.diagnostics()
        except Exception as exc:
            cached = {'error': f'{type(exc).__name__}: {exc}'[:200]}
        self._diag = (time.monotonic(), cached)
        return cached

    def _diag_summary(self):
        self._diag = (0.0, None)
        info = self.diagnostics() or {}
        front = (info.get('frames') or {}).get(FRONT_CAMERA) or {}
        rtm = info.get('rtm') or {}
        parts = [f"channel {info.get('channel')}", f"streaming {info.get('started')}",
                 f"front frames {front.get('count')} (newest {front.get('age_s')}s)",
                 f"telemetry {(info.get('telemetry') or {}).get('age_s')}s", f"publishers {rtm.get('publishers')}",
                 f"commands {rtm.get('delivered')}/{rtm.get('dispatched')} delivered, {rtm.get('failed')} failed"]
        if info.get('errors'):
            parts.append(f"page errors {info['errors'][-3:]}")
        return ', '.join(parts)

    def diagnostics_dump(self):
        """Everything worth pasting into a bug report (the page's Copy diagnostics button)."""
        self._diag = (0.0, None)
        link = self._live_link()
        spectator = getattr(link, 'spectator', None)
        video = spectator() if spectator is not None else None
        return {'when': time.strftime('%Y-%m-%d %H:%M:%S'), 'bot': self.bot, 'phase': self.phase, 'error': self.error,
                'link_phase': self.link_phase, 'link_error': self.link_error, 'trial_holds_link': self.claimed,
                'video_channel': video.get('channel') if video else None, 'diagnostics': self.diagnostics(),
                'events': list(self.events), 'log': list(self.log)[-40:]}

    # --- prompts and output -------------------------------------------------
    def ask(self, prompt, options=None):
        kind, side = classify_prompt(prompt)
        with self.lock:
            self.counter += 1
            if kind == 'instruction' and self.session_track == 'open':
                self.comparison = new_comparison()  # every Open track evaluation in the loop starts here
            self.pending = {'id': self.counter, 'prompt': prompt.strip(), 'kind': kind, 'side': side,
                            'options': None if not options else [
                                {'value': option[0], 'label': option[1]} if isinstance(option, tuple)
                                else {'value': option, 'label': option} for option in options]}
        try:
            answer = self.answers.get()
        finally:
            with self.lock:
                self.pending = None
        if answer is STOP_SENTINEL:
            raise evaluation.SessionStopped('session stopped by the operator')
        self._record(kind, side, answer)
        return answer

    def _record(self, kind, side, answer):
        """Keep the comparison's answers for the page (the flow keeps its own copy for the Router)."""
        with self.lock:
            comparison = self.comparison
            if comparison is None:
                return
            if kind in ('instruction', 'scene', 'feedback'):
                comparison[kind] = answer.strip()
            elif kind == 'restore' and side in comparison['sides']:
                comparison['side'] = side
            elif kind == 'score' and side in comparison['sides']:
                with contextlib.suppress(ValueError):
                    comparison['sides'][side]['score'] = int(answer)
            elif kind == 'difficulty':
                with contextlib.suppress(ValueError):
                    comparison['difficulty'] = int(answer)
            elif kind == 'preference':
                comparison['preference'] = answer.strip()

    def answer(self, value):
        with self.lock:
            if self.pending is None:
                return False
        self.answers.put(str(value))
        return True

    def write(self, text):
        for line in text.splitlines():
            if line.strip():
                self.log.append(line.rstrip())
                self._watch(line)
        sys.__stdout__.write(text)

    def _watch(self, line):
        """Follow the comparison through the flow's output: the model each side runs, how its trial ended, the upload."""
        with self.lock:
            comparison = self.comparison
            if comparison is None:
                return
            current = comparison['sides'].get(comparison['side'])
            if current is not None and line.startswith('Prepared model:'):
                host = urlsplit(line.split(':', 1)[1].strip().split('@')[0]).hostname or ''
                current['provider'] = PROVIDERS.get(host, host or None)
            for marker, outcome in TRIAL_ENDINGS:
                if current is not None and marker in line:
                    current['outcome'] = outcome
            if line.startswith('Evaluation result submitted'):
                comparison['submitted'] = True
            elif line.startswith('Uploading dataset'):
                comparison['upload'] = line.split(':', 1)[0].replace('Uploading dataset', '').strip()
            elif line.startswith('LeRobot dataset uploaded and verified'):
                comparison['uploaded'] += 1

    def flush(self):
        sys.__stdout__.flush()

    # --- rover connection (the SDK's connect-first step) --------------------
    def connect(self, bot):
        bot = bot_slug(bot)
        if not bot:
            raise ValueError('Enter a bot slug first')
        if self.link is not None or self.link_phase == 'connecting':
            raise RuntimeError('Already connected; disconnect first')
        if self.running():
            raise RuntimeError('Stop the session before connecting another rover')
        from .robots.earth_rover_mini_plus import resolve_secret
        settings = {**self.config.adapter_config, 'bot_slug': bot}
        if settings.get('link', 'frodobots') == 'frodobots':  # the simulator never talks to FrodoBots
            settings['sdk_token'] = resolve_secret(settings.get('sdk_token'))
        settings.pop('mission_slug', None)
        self.bot = bot
        self.link_phase = 'connecting'
        self.link_error = ''

        def worker():
            try:
                cameras = list(self.config.cameras)
                if self.record_drives:  # the rear camera is recorded too, though no model or trial reads it
                    cameras += [name for name in (FRONT_CAMERA, REAR_CAMERA) if name not in cameras]
                link = make_link(settings, cameras=cameras,
                                 size=(self.config.image_width, self.config.image_height))
                link.start()  # token-only preview: live camera and telemetry, no ride yet
                use_shared_link(link, claim=self._claimed, release=self._released)
                self.link = link
                self.link_phase = 'connected'
                self.event(f'Connected to {bot} (preview, no ride)')
            except Exception as exc:
                self.link_error = f'{type(exc).__name__}: {exc}'[:300]
                self.link_phase = 'error'
                self.event(f'Connect to {bot} failed: {self.link_error}')
        threading.Thread(target=worker, name='colosseum-rover-connect', daemon=True).start()

    def disconnect(self):
        if self.running():
            raise RuntimeError('Stop the session first')
        if self.harness_running():
            raise RuntimeError('Stop the AI drive first; it ends its ride')
        self.release_manual()
        link, self.link = self.link, None
        use_shared_link(None)
        self.link_phase = 'disconnected'
        if link is not None:
            link.close()
            self.event('Disconnected from the rover')

    def endpoints(self):
        """What the page shows about the Router and the model: URLs, whether a client token is set, the LLM keys offered."""
        return {'router_url': self.config.url, 'api_url': evaluation.api_url(self.config),
                'policy_server_url': self.config.policy_server_url, 'client_token': client_token_set(self.config.token),
                'llm_providers': list(self.config.llm_providers)}

    def set_endpoints(self, router, policy=None):
        """Point the page at the Router (and Policy Server) the operator pasted, without editing the config file."""
        if self.running():
            raise RuntimeError('Stop the session before changing the Router or the Policy Server')
        changes = {'url': router_url(router), 'api_url': ''}
        if policy is not None:
            changes['policy_server_url'] = policy_server_url(policy)
        self.config = replace(self.config, **changes)  # re-validates: LLM keys need wss:// or a loopback ws://
        self._router = (0.0, None)
        self.event(f'Router set to {evaluation.api_url(self.config)}; Policy Server '
                   f'{self.config.policy_server_url or "none (remote inference)"}')
        return self.endpoints()

    def router_ok(self):
        checked, status = self._router
        if time.monotonic() - checked > 10:
            try:
                status = httpx.get(evaluation.api_url(self.config).rstrip('/') + '/api/health', timeout=3).is_success
            except Exception:
                status = False
            self._router = (time.monotonic(), status)
        return status

    # --- manual drive (the SDK dashboard's d-pad) ---------------------------
    def _claimed(self):
        """A trial adapter takes the shared link: manual driving ends with a zero first."""
        fix = self._fix()
        with self.lock:
            self.claimed = True
            current = self._current_side()
            if current is not None:
                current.update(started=time.time(), ended=None, start=fix, end=None, path=[fix] if fix else [],
                               outcome=None)
        self.release_manual()
        self.event('Trial took the rover link (manual drive off until it ends)')

    def _released(self):
        fix = self._fix()
        with self.lock:
            was_claimed, self.claimed = self.claimed, False
            current = self._current_side() if was_claimed else None
            if current is not None and current['started'] and not current['ended']:
                current['ended'] = time.time()
                current['end'] = fix
        if was_claimed:
            self.event('Trial released the rover link')

    def _current_side(self):
        """The comparison side whose trial is starting or running (call with the lock held)."""
        if self.comparison is None:
            return None
        return self.comparison['sides'].get(self.comparison['side'])

    def _fix(self):
        """The rover's latest (latitude, longitude), or None without a GPS fix."""
        link = self._live_link()
        try:
            latest = link.latest_telemetry() if link is not None else None
        except Exception:
            return None
        if not latest:
            return None
        lat, lon = latest[0].get('latitude'), latest[0].get('longitude')
        if lat is None or lon is None or (abs(lat) < 1e-9 and abs(lon) < 1e-9):
            return None
        return [round(float(lat), 7), round(float(lon), 7)]

    def _sample_paths(self, session):
        """Record where each side's trial drove, for the map and the comparison (while its trial holds the link)."""
        while session.is_alive():
            fix = self._fix() if self.claimed else None
            if fix is not None:
                with self.lock:
                    current = self._current_side()
                    if current is not None and current['started'] and not current['ended']:
                        path = current['path']
                        if not path or metres(path[-1], fix) >= PATH_MIN_STEP_M:
                            path.append(fix)
            time.sleep(PATH_SAMPLE_S)

    def _manual_link(self):
        link = self.link
        if link is None or not getattr(link, 'started', False):
            raise RuntimeError('Not connected to a rover')
        if self.claimed:
            raise RuntimeError('A trial is driving the rover; Abort trial stops it')
        return link

    def manual_allowed(self):
        try:
            self._manual_link()
        except RuntimeError:
            return False
        return True

    def _manual(self, link):
        with self.lock:
            if self.manual is None or not self.manual.is_alive():
                self.manual = ManualDrive(link, MANUAL_TTL_S)
                self.manual.start()
            return self.manual

    def drive(self, linear, angular):
        if self.harness_running():
            raise RuntimeError('An AI driver is moving the rover: press STOP first')
        values = []
        for value in (linear, angular):
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            if not math.isfinite(number) or not -1 <= number <= 1:
                raise ValueError('linear and angular must be numbers within [-1, 1]')
            values.append(number)
        manual = self._manual(self._manual_link())
        manual.set(*values)
        self.last_drive = tuple(values)

    def halt(self):
        """The page's STOP: a confirmed stop, or the trial abort while a trial drives the rover. Ends an AI drive."""
        if self.stop_harness('STOP pressed on the page'):
            run = self.harness_run
            if run is None or not run.running():  # opening or ending the ride: the rover is not moving
                return {'ok': True, 'aborting': True, 'ai': True}
        if self.claimed:
            self.abort_trial()
            return {'ok': True, 'aborting': True}
        manual = self._manual(self._manual_link())
        self.last_drive = (0.0, 0.0)
        return {'ok': manual.halt(), 'aborting': False}

    def set_lamp(self, on):
        link = self._manual_link()
        setter = getattr(link, 'set_lamp', None)
        if setter is None:
            raise RuntimeError('This rover link has no lamp control')
        setter(bool(on))
        self.lamp = 1 if on else 0
        self.drive(*self.last_drive)  # one command carries the new lamp bit, like the SDK
        return self.lamp

    def release_manual(self):
        with self.lock:
            manual, self.manual = self.manual, None
        self.last_drive = (0.0, 0.0)
        if manual is not None:
            manual.close()

    # --- AI drivers (rover_harness): an LLM moves the rover from the page --------
    def seen(self):
        self.page_seen = time.monotonic()

    def page_watching(self):
        return time.monotonic() - self.page_seen < PAGE_SILENT_S

    def harness_running(self):
        """An AI drive holds the rover: opening its ride, driving, or ending the ride."""
        thread = self.ride_thread
        return thread is not None and thread.is_alive()

    def _ride_set(self, phase, detail='', **extra):
        with self.lock:
            self.ride = {**self.ride, 'phase': phase, 'detail': detail, **extra}

    def _ride_mission(self):
        """The mission for a backend that refuses prompt rides: adapter_config.mission_slug, else the bot's first
        SDK-enabled mission. The instruction, not the mission's checkpoints, tells the model where to go."""
        configured = self.config.adapter_config.get('mission_slug')
        if configured:
            return configured
        session = getattr(self.link, 'session', None)
        if session is None:
            return 'simulated'  # the simulator has no FrodoBots missions
        missions = session.missions()
        if not missions:
            raise RuntimeError(f'{self.bot} has no SDK-enabled mission to ride on; create one in the FrodoBots admin')
        return missions[0]['slug']

    def start_harness(self, model_id, instructions, max_steps=None, max_minutes=None, *, side=None, control=None):
        """The Open page's Start: open a ride on the FrodoBots API (start_ride), let the chosen model
        (rover_harness.MODELS) drive it through the instructions in order, and end the ride (end_ride) when the
        model is done with the last one, gives up, a limit is reached, or STOP. Success means every instruction."""
        spec = find(model_id, MODELS)
        instructions = instruction_list(instructions)
        if not instructions:
            raise ValueError('Write the instruction first')
        if len(instructions) > MAX_STAGES:
            raise ValueError(f'At most {MAX_STAGES} instructions per run')
        if any(len(text) > MAX_INSTRUCTION_CHARS for text in instructions):
            raise ValueError(f'Each instruction can have at most {MAX_INSTRUCTION_CHARS} characters')
        steps = self._limit(max_steps, MAX_STEPS, RUN_STEPS, 'steps')
        minutes = self._limit(max_minutes, MAX_RUN_S / 60, RUN_MINUTES, 'minutes')
        if not spec.key_set():
            raise RuntimeError(f'{spec.env_key} is empty: add it to the client .env and restart the page')
        if self.harness_running():
            raise RuntimeError('An AI drive is already running')
        if self.running():
            raise RuntimeError('A Router session is running; stop it first')
        link = self._manual_link()  # connected, and no trial holds the link
        self.seen()
        self.ride_cancel.clear()
        self.ride_cancel_reason = ''
        self.harness_run = None
        self.last_command = None
        prompt = instructions[0] if len(instructions) == 1 else '\n'.join(
            f'{i}. {text}' for i, text in enumerate(instructions, 1))
        with self.lock:
            self.ride = {'phase': 'starting', 'detail': 'Finding the mission to ride on', 'model': spec.id,
                         'label': spec.label, 'instruction': prompt, 'instructions': instructions, 'mission': None,
                         'error': '', 'started': time.time(), 'max_steps': steps, 'max_minutes': minutes}
        self.event(f'AI drive: {spec.label} — {len(instructions)} instruction(s): "{instructions[0][:80]}"')
        self.ride_thread = threading.Thread(target=self._ride_worker, args=(link, spec, instructions, steps, minutes),
                                            kwargs={'side': side, 'control': control}, name='colosseum-ai-ride', daemon=True)
        self.ride_thread.start()
        return dict(self.ride)

    @staticmethod
    def _limit(value, default, bounds, name):
        if value in (None, ''):
            return default
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        low, high = bounds
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'Max {name} must be between {low} and {high}')
        return int(number) if name == 'steps' else number

    def _ride_worker(self, link, spec, instructions, max_steps=MAX_STEPS, max_minutes=MAX_RUN_S / 60, *, side=None,
                     control=None):
        """start_ride with the RoboColosseum fields (a prompt ride, no mission), the model's run, then end_ride.

        A backend that still needs a mission answers "Mission not found": the ride is then opened on a mission,
        still carrying the fields. The FrodoBots recording covers exactly start_ride to end_ride."""
        error = ''
        recorder = None
        recording = {}
        run_id = time.strftime('rc-%Y%m%d-%H%M%S-') + secrets.token_hex(2)
        prompt = instructions[0] if len(instructions) == 1 else '\n'.join(
            f'{i}. {text}' for i, text in enumerate(instructions, 1))
        fields = {'model': spec.model, 'prompt': prompt[:PROMPT_FIELD_CHARS], 'run_id': run_id}
        try:
            # A key or model that does not work must not open (and record) a ride that ends at once.
            self._ride_set('starting', f'Checking {spec.label} and {spec.env_key}', run_id=run_id)
            harness = make_harness(spec)
            try:
                harness.check()
            except Exception as exc:
                self.model_checks[spec.id] = {'ok': False, 'error': str(exc)[:300], 'at': time.monotonic()}
                raise RuntimeError(f'{exc} No ride was opened.') from exc
            self.model_checks[spec.id] = {'ok': True, 'error': '', 'at': time.monotonic()}
            if self.ride_cancel.is_set():
                raise RuntimeError(self.ride_cancel_reason or 'Stopped before the ride opened')
            if control is not None:  # an Open comparison: the Router must start this run before the rover moves
                self._ride_set('starting', f'Starting Policy {side} on the Router', run_id=run_id)
                assigned = control.start()
                if assigned.get('name') != spec.model:
                    raise RuntimeError(f"The Router assigned {assigned.get('name')!r} to Policy {side}, not {spec.model!r}")
            self._ride_set('starting', 'Opening the ride (start_ride)', run_id=run_id)
            self.release_manual()  # nothing else sends while the link moves to the ride's channel
            mission = None
            try:
                link.start('', robocolosseum=fields)
            except MissionRequired:
                mission = self._ride_mission()
                self._ride_set('starting', f'This FrodoBots API still needs a mission: opening the ride on {mission}',
                               run_id=run_id, mission=mission)
                link.start(mission, robocolosseum=fields)
            ride_id = getattr(link, 'ride_id', None)
            self._ride_set('starting', 'Ride open', mission=mission, ride_id=ride_id)
            self.event(f'Ride {ride_id or "?"} started' + (f' on {mission}' if mission else ' (prompt ride)') +
                       f' · run {run_id}')
            recorder = self._start_recorder(link, run_id)
            run = HarnessRun(harness, OperatorRover(self), instructions, alive=self.page_watching,
                             max_steps=max_steps, max_run_s=max_minutes * 60)
            self.harness_run = run
            if self.ride_cancel.is_set():
                run.stop(self.ride_cancel_reason or 'Stopped before the model started')
            self._ride_set('driving', f'{spec.label} is driving')
            run.start()
            run.join()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'[:300]
            self.event(f'AI drive failed: {error}')
        finally:
            recording = self._stop_recorder(recorder)  # before end_ride: the preview reconnects after it
            if getattr(link, 'riding', False) or getattr(link, 'mission_slug', None):
                self._ride_set('ending', 'Stopping the rover and ending the ride (end_ride)', error=error)
                self.release_manual()
                ride_id = getattr(link, 'ride_id', None)

                def ended():  # the ride and its recording are closed; the camera preview comes back after this
                    self._ride_set('reconnecting', 'Ride ended on FrodoBots; reconnecting the camera preview',
                                   error=error)
                    self.event(f'Ride {ride_id or "?"} ended (end_ride, recording off)')
                try:
                    link.end_trial(on_ended=ended)  # confirmed stop, end_ride, back to the preview
                    self.event('Camera preview back')
                except Exception as exc:
                    error = error or f'Ending the ride failed: {type(exc).__name__}: {exc}'[:300]
                    self.event(error)
            run = self.harness_run
            detail = run.note if run is not None and run.outcome else ''
            self._ride_set('error' if error else 'ended', detail, error=error, ended=time.time())
            self._save_drive(spec, run, recording)
            if side is not None:
                self._ab_run_ended(side, control, spec, run, recording, error)

    def _start_recorder(self, link, run_id):
        """Record both cameras, the rover's reports and the held command at 10 Hz until the ride ends."""
        if not self.record_drives:
            return None
        folder = Path(self.config.evaluation_dir) / 'ai-drives' / run_id
        report = getattr(link, 'latest_report', None) or (lambda: None)
        try:
            recorder = RunRecorder(link.latest_frames, report, lambda: self.last_command, folder).start()
        except Exception as exc:
            self.event(f'Recording not started: {type(exc).__name__}: {exc}'[:200])
            return None
        self.event('Recording both cameras and the rover state at 10 Hz')
        return recorder

    def _stop_recorder(self, recorder):
        if recorder is None:
            return None
        try:
            recording = recorder.stop()
        except Exception as exc:
            self.event(f'Recording failed: {type(exc).__name__}: {exc}'[:200])
            return None
        valid = sum(1 for row in recording['rows'] if row['cameras'].get('front_image', {}).get('valid'))
        self.event(f"Recorded {len(recording['rows'])} frames at 10 Hz ({valid} with a live front camera)")
        for text in recording['errors']:
            self.event(f'Recording: {text}'[:200])
        return recording

    def _save_drive(self, spec, run, recording=None):
        """A local record per AI drive, keyed by run_id: the ride, the model, the prompt, every step and the
        recordings (videos next to it, the 10 Hz rows in rows.json.gz)."""
        with self.lock:
            ride = dict(self.ride)
        record = {'run_id': ride.get('run_id'), 'ride_id': ride.get('ride_id'), 'bot': self.bot, 'label': spec.label,
                  'mission': ride.get('mission'), 'model_id': spec.id, 'model': spec.model, 'provider': spec.provider,
                  'prompt': ride.get('instruction'), 'instructions': ride.get('instructions'),
                  'started': ride.get('started'), 'ended': ride.get('ended'),
                  'phase': ride.get('phase'), 'error': ride.get('error')}
        if run is not None:
            snapshot = run.snapshot()
            record.update({key: snapshot[key] for key in ('outcome', 'success', 'stages', 'note', 'step', 'max_steps',
                                                          'max_run_s', 'elapsed_s', 'usage')})
            record['log'] = list(run.log)
        if recording:
            record['videos'] = recording['videos']
            record['recording'] = {'frames': len(recording['rows']), **{key: recording.get(key) for key in (
                'started_at', 'ended_at', 'errors')}}
        try:
            folder = Path(self.config.evaluation_dir) / 'ai-drives'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{record["run_id"]}.json'
            path.write_text(json.dumps(record, indent=2, default=str))
            if recording:
                import gzip
                rows = folder / record['run_id'] / 'rows.json.gz'
                rows.parent.mkdir(parents=True, exist_ok=True)
                rows.write_bytes(gzip.compress(json.dumps(recording, default=str).encode()))
            self._ride_set(ride['phase'], ride.get('detail', ''), record=str(path))
        except OSError as exc:
            self.event(f'AI drive record not saved: {type(exc).__name__}: {exc}'[:200])

    # --- an Open track comparison chosen and driven by this page -------------------------------------------
    def router_ready(self):
        return bool(self.config.url) and client_token_set(self.config.token)

    def ab_state(self):
        with self.ab_lock:
            return json.loads(json.dumps(self.ab)) if self.ab else None

    def _ab_side(self, side, **changes):
        with self.ab_lock:
            if self.ab:
                self.ab['sides'][side].update(changes)

    def _ab_upload(self, side, step, status):
        with self.ab_lock:
            if self.ab:
                self.ab['sides'][side]['uploads'][step] = status

    def ab_start(self, model_a, model_b, instruction, scene='', max_steps=None, max_minutes=None):
        """Create the comparison on the Router (the chosen pair, A first) and start Policy A."""
        with self.ab_lock:
            if self.ab and self.ab['phase'] not in ('submitted', 'discarded'):
                raise RuntimeError('A comparison is in progress: submit or discard it first')
        if not self.router_ready():
            raise RuntimeError('No client token or Router URL: set COLOSSEUM_CLIENT_TOKEN and ROBOCOLOSSEUM_ROUTER_URL')
        spec_a, spec_b = find(str(model_a), MODELS), find(str(model_b), MODELS)
        if spec_a.id == spec_b.id:
            raise ValueError('Choose two different models for Policy A and Policy B')
        instructions = instruction_list([instruction])
        if len(instructions) != 1:
            raise ValueError('Write one instruction')
        if len(instructions[0]) > MAX_INSTRUCTION_CHARS:
            raise ValueError(f'The instruction can have at most {MAX_INSTRUCTION_CHARS} characters')
        for spec in (spec_a, spec_b):
            if not spec.key_set():
                raise RuntimeError(f'{spec.env_key} is empty: add it to the client .env and restart the page')
        steps = self._limit(max_steps, MAX_STEPS, RUN_STEPS, 'steps')
        minutes = self._limit(max_minutes, MAX_RUN_S / 60, RUN_MINUTES, 'minutes')
        self._manual_link()  # connected, and nothing else holds the rover
        if self.harness_running() or self.running():
            raise RuntimeError('Something is already driving the rover')
        router = rover_ab.RouterComparison(self.config)
        available = router.deployments()
        deployments = {'A': rover_ab.deployment_for(spec_a, available), 'B': rover_ab.deployment_for(spec_b, available)}
        assignment = router.create(deployments['A'], deployments['B'], instruction=instructions[0],
                                   scene=str(scene or '').strip()[:4000], bot=self.bot, max_steps=int(minutes * 60 * 10))
        runs = {run['side']: run['id'] for run in assignment['runs']}

        def side(spec, key):
            return {'model': spec.id, 'label': spec.label, 'model_name': spec.model, 'provider': spec.provider,
                    'deployment': deployments[key], 'run_id': runs[key], 'phase': 'waiting', 'frodobots_run_id': '',
                    'ride_id': '', 'outcome': '', 'note': '', 'error': '', 'started': None, 'ended': None,
                    'uploads': {'videos': '', 'dataset': '', 'source': ''}}
        with self.ab_lock:
            self.ab = {'id': assignment['id'], 'phase': 'run_a', 'instruction': instructions[0],
                       'scene': str(scene or '').strip()[:4000], 'limits': {'steps': steps, 'minutes': minutes},
                       'error': '', 'submitted': None, 'sides': {'A': side(spec_a, 'A'), 'B': side(spec_b, 'B')}}
            self.ab_router = router
        self.event(f"Open comparison {assignment['id']}: A = {spec_a.label}, B = {spec_b.label}")
        self._ab_launch('A')
        return self.ab_state()

    def ab_run_b(self):
        """After the reset (the rover driven back by hand, no ride open), start Policy B on the same instruction."""
        with self.ab_lock:
            if not self.ab or self.ab['phase'] != 'reset':
                raise RuntimeError('Run Policy A first, then drive the rover back to the start')
            self.ab['phase'] = 'run_b'
        self._ab_launch('B')
        return self.ab_state()

    def _ab_launch(self, side):
        with self.ab_lock:
            ab = self.ab
            spec = find(ab['sides'][side]['model'], MODELS)
            control = self.ab_router.control(ab['sides'][side]['run_id'])
            ab['sides'][side].update(phase='starting', error='', started=time.time())
        try:
            self.start_harness(spec.id, [ab['instruction']], ab['limits']['steps'], ab['limits']['minutes'],
                               side=side, control=control)
        except Exception as exc:
            self._ab_side(side, phase='waiting', error=f'{type(exc).__name__}: {exc}'[:300])
            with self.ab_lock:
                self.ab['phase'] = 'run_a' if side == 'A' else 'reset'
            raise

    def _ab_run_ended(self, side, control, spec, run, recording, error):
        """A run's ride ended: close it on the Router, then upload its videos, dataset and FrodoBots ride."""
        with self.lock:
            ride = dict(self.ride or {})
        rode = bool(ride.get('ride_id'))
        finished = False
        if control is not None and control.model is not None and rode:
            try:
                control.finish()
                finished = True
            except Exception as exc:
                error = error or f'The Router did not close the run: {type(exc).__name__}: {exc}'[:300]
        elif control is not None:
            control.close()
        snapshot = run.snapshot() if run is not None else {}
        self._ab_side(side, phase='ended' if finished else 'error', outcome=snapshot.get('outcome') or '',
                      note=(snapshot.get('note') or '')[:500], frodobots_run_id=ride.get('run_id') or '',
                      ride_id=str(ride.get('ride_id') or ''), ended=time.time(), error='' if finished else error)
        with self.ab_lock:
            if not finished:
                self.ab['phase'] = 'error'
                self.ab['error'] = f'Policy {side} did not run ({error or "no ride"}). Discard this comparison and start again.'
                return
            self.ab['phase'] = 'reset' if side == 'A' else 'compare'
        self.event(f'Policy {side} ({spec.label}) done' + (': drive the rover back to the start, then start Policy B'
                                                           if side == 'A' else ': compare both runs'))
        thread = threading.Thread(target=self._ab_send_run, args=(side, recording, ride), name=f'colosseum-ab-upload-{side}',
                                  daemon=True)
        self.ab_uploads[side] = thread
        thread.start()

    def _ab_send_run(self, side, recording, ride):
        """The run's videos (needed before the result), its LeRobot dataset and the FrodoBots ride it drove on."""
        with self.ab_lock:
            ab = json.loads(json.dumps(self.ab))
            router = self.ab_router
        info = ab['sides'][side]
        step = 'videos'
        try:
            if not recording or set(recording['videos']) != set(rover_ab.CAMERAS):
                raise RuntimeError('This run has no camera recording')
            self._ab_upload(side, 'videos', 'uploading')
            router.upload_videos(info['run_id'], {name: Path(path) for name, path in recording['videos'].items()})
            self._ab_upload(side, 'videos', 'done')
            step = 'dataset'
            self._ab_upload(side, 'dataset', 'building')
            root = rover_dataset.build(recording, Path(recording['videos']['front_image']).parent / 'lerobot',
                                       task=ab['instruction'], context={
                'run_id': info['run_id'], 'assignment_id': ab['id'], 'side': side, 'scene': ab['scene'],
                'model': {'id': info['model'], 'name': info['model_name'], 'provider': info['provider'],
                          'deployment': info['deployment'], 'harness_revision': rover_ab.HARNESS_REVISION},
                'frodobots': {'run_id': ride.get('run_id'), 'ride_id': ride.get('ride_id'), 'bot': self.bot},
                'model_report': {'outcome': info['outcome'], 'note': info['note']}})
            self._ab_upload(side, 'dataset', 'uploading')
            router.upload_dataset(info['run_id'], root)
            self._ab_upload(side, 'dataset', 'done')
            step = 'source'
            self._ab_upload(side, 'source', 'sending')
            router.source(info['run_id'], frodobots_run_id=ride.get('run_id'), ride_id=ride.get('ride_id'), bot=self.bot,
                          started_at=recording['started_at'], ended_at=recording['ended_at'])
            self._ab_upload(side, 'source', 'done')
            self.event(f'Policy {side}: videos, dataset and ride sent to the Router')
        except Exception as exc:
            self._ab_upload(side, step, 'error: ' + f'{type(exc).__name__}: {exc}'[:240])
            self.event(f'Policy {side}: sending the {step} failed: {type(exc).__name__}: {exc}'[:300])

    def ab_retry_uploads(self):
        with self.ab_lock:
            ab = self.ab
            if not ab:
                raise RuntimeError('No comparison')
        for side in ('A', 'B'):
            info = ab['sides'][side]
            if info['phase'] != 'ended' or all(v == 'done' for v in info['uploads'].values()):
                continue
            thread = self.ab_uploads.get(side)
            if thread is not None and thread.is_alive():
                continue
            import gzip
            rows = Path(self.config.evaluation_dir) / 'ai-drives' / info['frodobots_run_id'] / 'rows.json.gz'
            recording = json.loads(gzip.decompress(rows.read_bytes()))
            ride = {'run_id': info['frodobots_run_id'], 'ride_id': info['ride_id']}
            self.ab_uploads[side] = threading.Thread(target=self._ab_send_run, args=(side, recording, ride), daemon=True)
            self.ab_uploads[side].start()
        return self.ab_state()

    def ab_submit(self, scores, preference, comment=''):
        """Both outcomes and the preference: the Router records the comparison and the leaderboard counts it."""
        with self.ab_lock:
            ab = self.ab
            if not ab or ab['phase'] != 'compare':
                raise RuntimeError('Both policies must run before comparing')
        if preference not in ('A', 'B', 'tie'):
            raise ValueError('Say which run was better: A, B or tie')
        outcomes = {}
        for side in ('A', 'B'):
            score = (scores or {}).get(side) or {}
            success = score.get('success')
            if not isinstance(success, bool):
                raise ValueError(f'Say whether Policy {side} succeeded')
            try:
                partial = float(score.get('partial', 100 if success else 0))
            except (TypeError, ValueError):
                partial = math.nan
            if not math.isfinite(partial) or not 0 <= partial <= 100:
                raise ValueError(f'Policy {side} progress must be between 0 and 100')
            outcomes[side] = {'success': success, 'partial_success': 1.0 if success else round(partial / 100, 4)}
            videos = ab['sides'][side]['uploads']['videos']
            if videos != 'done':
                raise RuntimeError(f'Policy {side} videos are not on the Router yet ({videos or "waiting"}); '
                                   'submit when they are')
        comment = str(comment or '').strip()[:4000]
        self.ab_router.result(ab['id'], outcomes, preference, comment)
        with self.ab_lock:
            self.ab['phase'] = 'submitted'
            self.ab['submitted'] = {'outcomes': outcomes, 'preference': preference, 'comment': comment, 'at': time.time()}
        self.event(f"Comparison {ab['id']} submitted: preference {preference}")
        return self.ab_state()

    def ab_discard(self, reason='Discarded by the operator'):
        """Drop the comparison (the Router aborts it). Stop a running policy first."""
        with self.ab_lock:
            ab = self.ab
            if not ab or ab['phase'] in ('submitted', 'discarded'):
                self.ab = None
                return None
        if self.harness_running():
            raise RuntimeError('Stop the running policy first')
        try:
            self.ab_router.abort(ab['id'], reason)
        except Exception as exc:
            self.event(f'Router abort failed (it expires on its own): {type(exc).__name__}: {exc}'[:200])
        with self.ab_lock:
            self.ab = None
        self.event(f"Comparison {ab['id']} discarded")
        return None

    def stop_harness(self, reason='Stopped by the operator'):
        if not self.harness_running():
            return False
        with self.lock:
            ending = (self.ride or {}).get('phase') in ('ending', 'reconnecting')
        if ending:
            return True  # the rover is already stopped; end_ride is running or done
        self.ride_cancel_reason = reason
        self.ride_cancel.set()
        run = self.harness_run
        if run is not None:
            run.stop(reason)
        self.event(f'AI drive stopped: {reason}')
        return True

    def _check_models(self, specs):
        for spec in specs:
            try:
                make_harness(spec).check()
                result = {'ok': True, 'error': ''}
            except Exception as exc:
                result = {'ok': False, 'error': str(exc)[:300]}
            self.model_checks[spec.id] = {**result, 'at': time.monotonic()}

    def model_check(self, spec):
        """Whether the model's key works and the model exists: checked in the background, again every 10 minutes."""
        if not spec.key_set():
            return None
        if self.verify_keys:
            stale = [other for other in MODELS if other.key_set() and (
                other.id not in self.model_checks or time.monotonic() - self.model_checks[other.id]['at'] > MODEL_CHECK_TTL_S)]
            if stale and (self.checker is None or not self.checker.is_alive()):
                self.checker = threading.Thread(target=self._check_models, args=(stale,), name='colosseum-key-check',
                                                daemon=True)
                self.checker.start()
        found = self.model_checks.get(spec.id)
        return {'ok': found['ok'], 'error': found['error']} if found else None

    def harness_state(self):
        run = self.harness_run
        with self.lock:
            ride = dict(self.ride) if self.ride else None
        return {'drivers': [{**spec.info(), 'check': self.model_check(spec)} for spec in MODELS],
                'active': self.harness_running(), 'ride': ride, 'run': run.snapshot() if run is not None else None,
                'recording': self.record_drives}

    def harness_picture(self):
        run = self.harness_run
        return run.picture_jpeg() if run is not None else None

    # --- session lifecycle --------------------------------------------------
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, *, bot='', mission='', checkpoint='', track='', execute=True, instruction='', scene=''):
        """Start the evaluation flow. On the Open track an instruction (and scene) typed on the page are passed in
        the config, so the flow sends them to the Router without asking; left empty, the flow asks for them."""
        if self.running():
            raise RuntimeError('A session is already running')
        if self.harness_running():
            raise RuntimeError('An AI driver is moving the rover: stop it before starting a session')
        if track and track not in TRACK_PAGES:
            raise ValueError(f'Unknown track {track!r}; use open or fine-tuning')
        if not client_token_set(self.config.token):
            raise RuntimeError('No client token: set token in the robot YAML or COLOSSEUM_CLIENT_TOKEN in the .env')
        if self.link is not None and bot and bot_slug(bot) != self.bot:
            raise RuntimeError(f'Connected to {self.bot}; disconnect before using another rover')
        self._router = (0.0, None)
        if not self.router_ok():
            raise RuntimeError(f'Router {evaluation.api_url(self.config)} is not reachable: start it '
                               '(start-router.sh) or fix router_url / api_url in the config')
        settings = dict(self.config.adapter_config)
        bot = bot_slug(bot) or self.bot
        if bot:
            settings['bot_slug'] = bot
        if mission:
            settings['mission_slug'] = mission
        else:
            settings.pop('mission_slug', None)
        if checkpoint:
            settings['checkpoint'] = int(checkpoint)
        else:
            settings.pop('checkpoint', None)
        instruction, scene = (instruction or '').strip(), (scene or '').strip()
        if (track or self.config.track) != 'open':
            instruction, scene = '', ''  # the Fine-tune track's task comes from the Router
        config = replace(self.config, adapter_config=settings, instruction=instruction,
                         **({'scene': scene} if scene else {}))
        self.error = ''
        self.log.clear()
        self.phase = 'running'
        with self.lock:
            self.session_track = track or self.config.track
            self.session_started = time.time()
            self.comparison = new_comparison() if self.session_track == 'open' else None
            if self.comparison is not None:
                self.comparison.update(instruction=instruction, scene=config.scene)
        evaluation.INTERRUPT.clear()
        evaluation.STOP.clear()
        evaluation.ask = self.ask
        self.event(f"Session started: bot {bot or '?'}, mission {mission or 'auto'}, checkpoint {checkpoint or 'last'}, "
                   f"track {track or self.config.track}, {'execute actions' if execute else 'observe only'}")

        def worker():
            try:
                with contextlib.redirect_stdout(self):
                    evaluation.run_evaluation(config, track=track or None, execute_action=execute)
                self.phase = 'finished'
                self.event('Session finished')
            except evaluation.SessionStopped:
                self.phase = 'stopped'
                self.event('Session stopped')
            except BaseException as exc:  # The page must show why the session ended.
                self.error = f'{type(exc).__name__}: {exc}'[:400]
                self.phase = 'failed'
                self.event(f'Session failed: {self.error}')
                self.event(f'Streams at failure: {self._diag_summary()}')
            finally:
                self._released()  # every trial adapter is closed by now

        self.thread = threading.Thread(target=worker, name='colosseum-evaluation', daemon=True)
        self.thread.start()
        if self.session_track == 'open':
            self.sampler = threading.Thread(target=self._sample_paths, args=(self.thread,),
                                            name='colosseum-path-sampler', daemon=True)
            self.sampler.start()

    def abort_trial(self):
        self.event('Abort trial requested')
        evaluation.INTERRUPT.set()

    def stop_session(self):
        evaluation.STOP.set()
        with self.lock:
            pending = self.pending is not None
        if pending:
            self.answers.put(STOP_SENTINEL)

    # --- what the page shows ------------------------------------------------
    def _active_robot(self):
        from .robots.earth_rover_mini_plus import EarthRoverMiniPlusRobot
        robot = EarthRoverMiniPlusRobot.active
        return robot if robot is not None and robot.started and not robot.closed else None

    def _live_link(self):
        """The connection to show: the page's preview link, or the trial adapter's own link."""
        if self.link is not None and getattr(self.link, 'started', False):
            return self.link
        robot = self._active_robot()
        return robot.link if robot is not None else None

    def frame_jpeg(self):
        link = self._live_link()
        if link is None:
            return None
        frames = link.latest_frames()
        if FRONT_CAMERA not in frames:
            return None
        from PIL import Image
        output = io.BytesIO()
        Image.fromarray(frames[FRONT_CAMERA][0]).save(output, format='JPEG', quality=80)
        return output.getvalue()

    def results(self):
        root = Path(self.config.evaluation_dir)
        rows = []
        manifests = sorted(root.glob('*/manifest.json'), key=lambda path: path.stat().st_mtime, reverse=True)
        for manifest in manifests[:20]:
            try:
                data = json.loads(manifest.read_text())
            except (ValueError, OSError):
                continue
            assignment = data.get('assignment') or {}
            rows.append({'id': assignment.get('id'), 'track': assignment.get('track'),
                         'task': (assignment.get('task') or {}).get('instruction'),
                         'goal': (assignment.get('task') or {}).get('goal'),
                         'outcomes': data.get('outcomes') or {}, 'submitted': bool(data.get('submitted')),
                         'uploaded': sorted(data.get('datasets_uploaded') or {}),
                         'when': time.strftime('%Y-%m-%d %H:%M', time.localtime(manifest.stat().st_mtime))})
        return rows

    def _assignment_folder(self, comparison):
        """This comparison's local folder: the newest assignment manifest written since it started."""
        if comparison.get('folder'):
            return Path(comparison['folder'])
        root = Path(self.config.evaluation_dir)
        newest = None
        for manifest in root.glob('*/manifest.json'):
            with contextlib.suppress(OSError):
                mtime = manifest.stat().st_mtime
                if mtime >= comparison['created'] - 1 and (newest is None or mtime > newest[0]):
                    newest = (mtime, manifest.parent)
        if newest is None:
            return None
        comparison['folder'] = str(newest[1])
        return newest[1]

    def comparison_state(self):
        """The Open track comparison for the page: answers, each side's model, path and result, the destination."""
        with self.lock:
            if self.comparison is None:
                return None
            comparison = json.loads(json.dumps(self.comparison))
        folder = self._assignment_folder(comparison)
        with self.lock:
            if self.comparison is not None and folder is not None:
                self.comparison['folder'] = str(folder)
        assignment, goal = {}, None
        if folder is not None:
            with contextlib.suppress(OSError, ValueError):
                assignment = json.loads((folder / 'manifest.json').read_text()).get('assignment') or {}
            goal = (assignment.get('task') or {}).get('goal')
            for run in assignment.get('runs') or []:
                side = comparison['sides'].get(run.get('side'))
                if side is None:
                    continue
                with contextlib.suppress(OSError, ValueError):
                    model = json.loads((folder / run['id'] / 'policy.json').read_text()).get('model') or {}
                    side['model'] = model.get('name') or f"{model.get('url', '')}@{model.get('revision', '')}"
        target = (goal['latitude'], goal['longitude']) if goal and goal.get('type', 'gps') == 'gps' and \
            goal.get('latitude') is not None else None
        now = time.time()
        for side in comparison['sides'].values():
            path = side.pop('path')
            side['driven_m'] = round(sum(metres(a, b) for a, b in zip(path, path[1:])), 1)
            step = max(1, len(path) // 400)
            side['path'] = path[::step] + ([path[-1]] if path and (len(path) - 1) % step else [])
            side['seconds'] = round((side['ended'] or now) - side['started'], 1) if side['started'] else None
            last = side['end'] or (path[-1] if path else None)
            side['goal_m'] = round(metres(last, target), 1) if last and target else None
            side['start_goal_m'] = round(metres(side['start'], target), 1) if side['start'] and target else None
        comparison['assignment'] = assignment.get('id')
        comparison['destination'] = goal
        comparison.pop('folder', None)
        return comparison

    def state(self):
        link = self._live_link()
        telemetry = None
        mission = None
        if link is not None:
            latest = link.latest_telemetry()
            if latest:
                telemetry = {name: round(value, 6) for name, value in latest[0].items()}
                telemetry['age_s'] = round(time.monotonic() - latest[1], 1)
            mission = getattr(link, 'mission_slug', None)
        robot = self._active_robot()
        spectator = getattr(link, 'spectator', None)
        with self.lock:
            pending = dict(self.pending) if self.pending else None
            manual = self.manual
        return {'phase': self.phase, 'running': self.running(), 'error': self.error, 'pending': pending,
                # The page plays the cameras itself with the ride's spectator identity, like the SDK dashboard.
                'video': spectator() if spectator is not None else None,
                'log': list(self.log)[-80:], 'connected': link is not None, 'link_phase': self.link_phase,
                'link_error': self.link_error, 'router_ok': self.router_ok(), 'telemetry': telemetry, 'mission': mission,
                'results': self.results(), 'api_url': evaluation.api_url(self.config), 'bot': self.bot,
                'track': self.config.track, 'robot_type': self.config.robot_type,
                'manual': self.manual_allowed(), 'trial': self.claimed, 'lamp': self.lamp,
                'drive': list(self.last_drive), 'drive_error': manual.error if manual is not None else '',
                'goal': robot.goal if robot is not None else None,
                'link_live': link is not None, 'diagnostics': self.diagnostics(), 'events': list(self.events)[-30:],
                'session_track': self.session_track, 'comparison': self.comparison_state(),
                'endpoints': self.endpoints(), 'harness': self.harness_state(),
                'ab': self.ab_state(), 'router_ready': self.router_ready()}

    def missions(self, bot):
        bot = bot_slug(bot)
        settings = {**self.config.adapter_config, 'bot_slug': bot}
        session = getattr(self.link, 'session', None) if self.link is not None and bot == self.bot else None
        owned = session is None
        if owned:
            session = evaluation.rover_session(replace(self.config, adapter_config=settings))
        if session is None:
            return {'missions': [], 'note': 'Simulated or test mode: no FrodoBots missions.'}
        try:
            missions = session.missions()
            for mission in missions:
                try:
                    mission['checkpoints'] = session.checkpoints(mission['slug'])
                except Exception as exc:
                    mission['checkpoints'] = []
                    mission['error'] = type(exc).__name__
            return {'missions': missions}
        finally:
            if owned:
                session.close()


# One page per track, in the RoboColosseum site's idiom: a large title with the track as its subtitle, a one-line
# lede, and the Open / Fine-tune switch underlined in orange (robo-colosseum src/styles/boards.css).
TRACK_PAGES = {
    'open': {
        'title': 'Open track', 'tag': 'Evaluator-written · A/B',
        'lede': 'Write one or more instructions, such as “Drive to the nearest tree” then “Return to your starting '
                'position”, pick the model, connect the rover and press Start. The model drives a ride one short move at '
                'a time while you watch; the run is a success when it completes every instruction.',
        'start': 'Start Open session',
        'policy_placeholder': 'ws://127.0.0.1:8010',
        'policy_hint': 'Only for Router evaluations: the local Policy Server that runs the A/B models. The OpenAI '
                       'and Anthropic keys stay in this computer’s .env; the Router only learns which providers it '
                       'can serve.',
    },
    'fine-tuning': {
        'title': 'Fine-tune track', 'tag': 'Fixed tasks · one policy per trial',
        'lede': 'Each model was fine-tuned for a fixed route of a FrodoBots mission. Pick the mission and the '
                'destination checkpoint; the Router assigns one policy per trial and you score it on the 0–4 '
                'navigation rubric.',
        'start': 'Start Fine-tune session',
        'policy_placeholder': 'empty: remote inference',
        'policy_hint': 'Leave the Policy Server empty for remote inference: the Router runs the fine-tuned policy. '
                       'Paste a local Policy Server URL only to run the models on this computer.',
    },
}

THEME = r"""
:root{--bg:#f1f1f1;--card:#fafafa;--ink:#313131;--ink-hi:#1c1c1c;--muted:#6e6e6e;--line:rgba(157,157,157,.55);--line-2:#9d9d9d;
--accent:#ff6200;--accent-tint:rgba(255,98,0,.12);--ok:#285f30;--bad:#9e1f19;--warn:#7a4f00;--pad:#e9e9e9;--teal:#00b8c4;--green:#18b100;
--sans:"Zalando Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"Kode Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}[hidden]{display:none !important}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--sans)}
a{color:inherit}
.top{padding:14px 24px;border-bottom:1px solid var(--line-2);display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.brand{display:flex;align-items:baseline;gap:12px;text-decoration:none}.brand b{font:700 16px/1 var(--mono);text-transform:uppercase;letter-spacing:-.02em;color:var(--ink-hi)}
.brand span{font:500 14px/1 var(--sans);color:var(--muted)}.top .phase{font:500 13px/1 var(--mono);color:var(--muted)}
.head-wrap{max-width:1400px;margin:0 auto;padding:28px 24px 0;display:grid;gap:18px}
.page-head{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;flex-wrap:wrap}
.page-head h1{margin:0;font:700 clamp(34px,3.6vw,60px)/1 var(--sans);letter-spacing:-.05em;color:var(--ink-hi)}
.page-head .h1-sub{color:var(--muted);font-weight:500}
.page-head .lede{margin:14px 0 0;max-width:62ch;font:500 clamp(16px,1.2vw,19px)/1.35 var(--sans)}
.live-tag{display:inline-flex;align-items:center;gap:10px;font:700 14px/18px var(--mono);text-transform:uppercase;color:var(--ink-hi);white-space:nowrap}
.live-tag i{width:12px;height:12px;background:var(--line-2)}.live-tag.on i{background:var(--green)}
.track-row{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.track-switch{display:inline-flex;border-bottom:1px solid var(--line-2)}
.track-btn{display:inline-flex;align-items:center;gap:10px;padding:8px 20px 10px 0;margin-bottom:-1px;border-bottom:2px solid transparent;color:var(--ink-hi);text-decoration:none}
.track-btn+.track-btn{padding-left:20px}.track-btn b{display:block;font:700 14px/18px var(--mono);text-transform:uppercase;letter-spacing:-.02em}
.track-btn small{display:block;font:500 13px/1.3 var(--sans);color:var(--muted)}.track-btn:hover,.track-btn.on{color:var(--accent)}.track-btn.on{border-bottom-color:var(--accent)}
input[type=range],input[type=checkbox]{accent-color:var(--accent)}
.instruction{display:grid;gap:8px;padding:12px;border:2px solid var(--accent);background:var(--accent-tint)}
.instruction h3{margin:0;color:var(--ink-hi)}.instruction textarea{font-size:16px}
.notice{padding:8px 12px;border:1px solid var(--warn);background:rgba(122,79,0,.08);color:var(--warn);font-size:14px}
"""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}} · RoboColosseum Rover Operator</title>
<link rel="stylesheet" href="/static/leaflet/leaflet.css">
<style>
{{THEME}}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;padding:16px 24px;max-width:1400px;margin:0 auto}
@media(max-width:900px){main{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:16px;display:grid;gap:10px;min-width:0;align-content:start}
.card h2{font:700 13px/18px var(--mono);letter-spacing:0;text-transform:uppercase;color:var(--ink-hi);margin:0}
.card h3{font:700 12px/16px var(--mono);text-transform:uppercase;color:var(--muted);margin:6px 0 0}
.card .head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
label{display:grid;gap:4px;font-size:13px;color:var(--muted)}input,select{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink)}
label.inline{display:flex;align-items:center;gap:6px}label.inline input{padding:0}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:end}.row>label{flex:1 1 180px}
button{font:inherit;padding:9px 14px;border-radius:6px;border:1px solid var(--line);background:#fff;color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}button.danger{background:var(--bad);border-color:var(--bad);color:#fff}
button:disabled{opacity:.5;cursor:default}button.on{border-color:var(--warn);color:var(--warn);background:#fff6e5}
.prompt{border:2px solid var(--accent);background:var(--accent-tint);grid-column:1/-1}.prompt .q{font-weight:600}.choices{display:flex;gap:8px;flex-wrap:wrap}
.stage{position:relative}.player{position:relative;background:#1a211d;border-radius:8px;overflow:hidden;aspect-ratio:16/9}.player>div{width:100%;height:100%}
.placeholder{position:absolute;inset:0;z-index:5;display:flex;align-items:center;justify-content:center;background:#1a211d;color:#cbd6df;text-align:center;padding:0 24px}
.placeholder.action{cursor:pointer;text-decoration:underline;text-underline-offset:3px}
.pip{position:absolute;right:12px;bottom:12px;width:30%;border:2px solid #fff;z-index:6;box-shadow:0 2px 8px rgba(0,0,0,.5)}
img.cam{display:block;width:100%;aspect-ratio:16/9;background:#1a211d;border-radius:8px;object-fit:contain}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:500}
pre.log{margin:0;max-height:280px;overflow:auto;font:12px/1.5 ui-monospace,Menlo,monospace;background:#f7f8f6;border:1px solid var(--line);border-radius:6px;padding:10px;white-space:pre-wrap}
.err{color:var(--bad)}.ok{color:var(--ok)}.muted{color:var(--muted)}.chip{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#e6ebe8}
.kbd{font-family:ui-monospace,Menlo,monospace;font-size:12px;text-transform:none;letter-spacing:0}
#map{height:380px;border-radius:8px;background:#e9ede8;z-index:0}
.rover-icon{filter:drop-shadow(0 1px 3px rgba(0,0,0,.5))}.rover-icon svg{transition:transform .2s ease-out}
.cp-marker{display:flex;height:24px;border-radius:7px;overflow:hidden;border:1px solid rgba(255,255,255,.6);box-shadow:0 1px 4px rgba(0,0,0,.4);font:700 11px ui-monospace,Menlo,monospace;width:max-content}
.cp-seg{display:flex;align-items:center;justify-content:center;min-width:25px;padding:0 5px;background:#46535f;color:#dbe4ec}.cp-seg+.cp-seg{border-left:1px solid rgba(0,0,0,.35)}
.cp-seg.next{background:#ffb224;color:#10151b}.cp-marker.has-next{animation:cp-pulse 2s ease-out infinite}
@keyframes cp-pulse{0%{box-shadow:0 0 0 0 rgba(255,178,36,.7)}70%{box-shadow:0 0 0 12px rgba(255,178,36,0)}100%{box-shadow:0 0 0 0 rgba(255,178,36,0)}}
.goal-marker{width:22px;height:22px;border-radius:50%;border:3px solid var(--bad);background:rgba(168,37,29,.15);box-shadow:0 0 0 2px #fff}
.drive{display:flex;gap:20px;flex-wrap:wrap;align-items:start}
.dpad{display:grid;grid-template-columns:repeat(3,54px);grid-template-rows:repeat(3,54px);gap:6px;grid-template-areas:". up ." "left stop right" ". down ."}
.pad{border:1px solid var(--line);border-radius:10px;background:var(--pad);font-size:18px;touch-action:none;user-select:none;-webkit-user-select:none;padding:0}
.pad[data-dir=forward]{grid-area:up}.pad[data-dir=left]{grid-area:left}.pad[data-dir=right]{grid-area:right}.pad[data-dir=back]{grid-area:down}
.pad.active{background:var(--accent-tint);border-color:var(--accent);color:var(--accent)}
.pad-stop{grid-area:stop;font-size:11px;font-weight:700;letter-spacing:.08em;color:var(--bad);border-color:#e3b3af}.pad-stop:not(:disabled):hover{background:#fbe9e7}
.driveSide{display:grid;gap:8px;flex:1 1 200px;min-width:0}.driveSide input[type=range]{padding:0;width:100%}
#driveStatus{font-size:13px;min-height:20px}
pre.log.small{max-height:150px}.diag td:first-child{color:var(--muted);white-space:nowrap;width:1%}.bad{color:var(--bad);font-weight:600}
/* Open track comparison: side colours as in the arms' Eval Station */
:root{--A:#4565d8;--B:#c2457f}
.ab{grid-column:1/-1;border:2px solid var(--accent)}.abBody{display:grid;gap:12px}
.steps{display:flex;gap:6px;flex-wrap:wrap;font-size:12px}.steps span{padding:3px 10px;border-radius:999px;background:#e6ebe8;color:var(--muted)}
.steps span.now{background:var(--accent);color:#fff}.steps span.done{background:#dfeee5;color:var(--ok)}
.sideA{--side:var(--A)}.sideB{--side:var(--B)}
.side-chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;background:var(--side);color:#fff;font-weight:600;font-size:13px}
.model{font-weight:600}.lead{font-size:16px}
textarea{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:6px;min-height:64px;resize:vertical;background:#fff;color:var(--ink)}
.sugg{display:flex;gap:6px;flex-wrap:wrap}.sugg button{font-size:13px;padding:5px 10px;border-radius:999px;text-align:left}
.rubric{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}.rubric button{display:grid;gap:2px;text-align:left;padding:10px;align-content:start}
.rubric b{font-size:22px}.rubric small{color:var(--muted)}
.scale10{display:flex;gap:6px;flex-wrap:wrap}.scale10 button{width:46px;font-weight:600}
.vs{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}.vs .side{border:2px solid var(--side);border-radius:10px;padding:12px;display:grid;gap:6px;align-content:start}
.vs .side table td:first-child{color:var(--muted);width:45%}
.big{font-size:17px;padding:12px 22px}.pref{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.pref button.sel{outline:3px solid var(--ink);outline-offset:1px}.pref .pa{border-color:var(--A);color:var(--A)}.pref .pb{border-color:var(--B);color:var(--B)}
.checklist{display:grid;gap:4px;font-size:14px}.near{color:var(--ok);font-weight:600}.far{color:var(--warn);font-weight:600}
.timer{font:600 28px/1 ui-monospace,Menlo,monospace}.kill{font-size:18px;padding:14px 26px}
.figures{display:flex;gap:18px;flex-wrap:wrap;align-items:baseline}.figures div{display:grid}.figures small{color:var(--muted)}
.start-marker{width:16px;height:16px;border-radius:50%;background:var(--A);border:3px solid #fff;box-shadow:0 0 0 2px var(--A)}
@media(max-width:900px){.rubric{grid-template-columns:1fr 1fr}.vs{grid-template-columns:minmax(0,1fr)}.pref{grid-template-columns:minmax(0,1fr)}}
/* Open page steps: 1 instruction · 2 model · 3 rover · 4 Start */
.flow{list-style:none;margin:0;padding:0;display:grid;gap:12px}
.step{border:1px solid var(--line);background:#fff;padding:14px;display:grid;gap:10px}
.step.current{border:2px solid var(--accent);padding:13px}.step.done{border-color:var(--ok)}
.step-head{display:flex;align-items:center;gap:10px}.step-head h3{margin:0;font:700 14px/18px var(--mono);text-transform:uppercase;color:var(--ink-hi)}
.step-head .num{flex:none;width:26px;height:26px;display:inline-grid;place-items:center;background:var(--line-2);color:#fff;font:700 13px/1 var(--mono)}
.step.current .num{background:var(--accent)}.step.done .num{background:var(--ok)}
.step-head .tick{margin-left:auto;font:600 13px/1 var(--sans);color:var(--ok)}
.models{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:8px}
.model-opt{display:grid;gap:4px;text-align:left;padding:10px 12px;border:1px solid var(--line-2);border-radius:0;background:#fff}
.model-opt.sel{outline:2px solid var(--accent);outline-offset:-2px;background:var(--accent-tint)}
.model-opt b{font:700 14px/18px var(--mono);text-transform:uppercase;color:var(--ink-hi)}.model-opt small{color:var(--muted)}
.model-opt small.ok{color:var(--ok)}.model-opt small.err{color:var(--bad)}.model-opt .keyline{overflow-wrap:anywhere}
#rideStatus{font-size:15px}
.instr-list{display:grid;gap:8px}.instr{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:8px;align-items:start}
.instr-n{font:700 13px/34px var(--mono);color:var(--muted);min-width:18px;text-align:right}.instr textarea{min-height:48px}
.instr .remove{padding:6px 10px;font-size:13px}.limits label{flex:0 1 140px}.limits input{width:100%}
.stages{margin:0;padding:0;list-style:none;display:grid;gap:6px}.stages li{display:grid;grid-template-columns:26px minmax(0,1fr);gap:8px;align-items:start;font-size:14px}
.stages .mark{font:700 13px/20px var(--mono);text-align:center;border-radius:4px;background:#e6ebe8;color:var(--muted)}
.stages li.done .mark{background:#dfeee5;color:var(--ok)}.stages li.active .mark{background:var(--accent);color:#fff}.stages li.failed .mark{background:#f6dedb;color:var(--bad)}
.stages small{display:block;color:var(--muted)}.router-eval summary{cursor:pointer;display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
.router-eval summary h2{display:inline}.router-eval[open] summary{margin-bottom:10px}.router-eval .inner{display:grid;gap:10px}
/* AI drivers: one model at a time moves the rover (rover_harness) */
.ai{grid-column:1/-1;border:2px solid var(--accent)}.ai p{margin:0}
.drivers{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.driver{border:1px solid var(--line-2);background:#fff;padding:14px;display:grid;gap:10px;align-content:start}
.driver.on{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:var(--accent-tint)}
.driver b{font:700 15px/1.2 var(--mono);text-transform:uppercase;color:var(--ink-hi)}.driver small{color:var(--muted)}
.aiNow{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:16px;align-items:start}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.pair h4,.compare h4{margin:0 0 6px}
.compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.compare .side{border:1px solid var(--line);border-radius:8px;padding:12px;display:grid;gap:8px}
.pick{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.pick button[aria-checked=true]{background:var(--accent);border-color:var(--accent);color:#fff}
.pick input{width:84px}.prefer{align-items:center}.scoreLabel{font-weight:600}
@media(max-width:800px){.pair,.compare{grid-template-columns:minmax(0,1fr)}}
.aiNow figure{margin:0;display:grid;gap:4px}.aiNow figure small{color:var(--muted)}
.aiNow img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain;background:#1a211d;border-radius:8px}
.aiFacts{display:grid;gap:10px;align-content:start}.aiHead{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.aiHead b{font:700 14px/18px var(--mono);text-transform:uppercase;color:var(--ink-hi)}
.chip.live{background:var(--accent);color:#fff}.chip.good{background:#dfeee5;color:var(--ok)}.chip.badc{background:#f6dedb;color:var(--bad)}
.aiLog{margin:0;padding:0;list-style:none;display:grid;gap:6px;max-height:360px;overflow:auto}
.aiLog li{display:grid;grid-template-columns:170px minmax(0,1fr);gap:2px 12px;padding:8px 10px;border:1px solid var(--line);background:#fff;font-size:14px}
.aiLog .tag{font:700 12px/18px var(--mono);text-transform:uppercase;color:var(--ink-hi)}.aiLog .meta{font:12px/18px var(--mono);color:var(--muted)}
.aiLog .args{font:12px/18px var(--mono);color:var(--ink)}.aiLog li.reject .tag,.aiLog li.error .tag{color:var(--bad)}.aiLog li.end .tag{color:var(--ok)}
@media(max-width:900px){.aiNow{grid-template-columns:minmax(0,1fr)}.aiLog li{grid-template-columns:minmax(0,1fr)}}
</style></head><body data-track="{{TRACK}}">
<header class="top"><a class="brand" href="/"><b>RoboColosseum</b><span>Earth Rover operator</span></a>
<div class="row"><span class="phase" id="phase">idle</span><button id="abort" class="danger" disabled>Abort trial</button><button id="stop" disabled>Stop session</button></div></header>
<div class="head-wrap">
<section class="page-head"><div><h1>Earth Rover Mini+<span class="h1-sub"> · {{TITLE}}</span></h1><p class="lede">{{LEDE}}</p></div>
<span class="live-tag" id="liveTag"><i></i><span id="liveBot">No rover</span></span></section>
<div class="track-row"><nav class="track-switch" aria-label="Track">
<a class="track-btn{{OPEN_ON}}" href="/open"{{OPEN_CURRENT}}><span><b>Open track</b><small>{{OPEN_TAG}}</small></span></a>
<a class="track-btn{{FINE_ON}}" href="/fine-tuning"{{FINE_CURRENT}}><span><b>Fine-tune track</b><small>{{FINE_TAG}}</small></span></a></nav>
<div class="notice" id="trackNotice" hidden></div></div></div>
<main>
<section class="card ab" id="abCard" hidden><div class="head"><h2>Open track comparison</h2><div class="steps" id="abSteps"></div></div>
<div class="abBody" id="abBody"></div></section>

{{SETUP}}

<section class="card"><div class="head"><h2>Live rover</h2><div class="row"><span class="muted" id="videoState"></span><button id="videoRetry" hidden>Reconnect video</button><button id="audio" disabled>Unmute audio</button></div></div>
<div class="stage"><div class="player" id="front-player"><div class="placeholder" id="front-placeholder">Not connected.</div></div><div class="player pip" id="rear-player" hidden></div>
<img class="cam" id="cam" alt="front camera (snapshot fallback)" hidden></div>
<div id="telemetry" class="muted">Not connected.</div></section>
{{AI_RUN}}

<section class="card"><div class="head"><h2>Map</h2><div class="row"><label class="inline"><input type="checkbox" id="follow" checked> Follow rover</label><button id="clearTrail">Clear trail</button></div></div>
<div id="map"></div><div id="mapInfo" class="muted">Waiting for a GPS fix…</div></section>

<section class="card"><div class="head"><h2>Drive</h2><span class="muted kbd">WASD / arrows · Space = STOP</span></div>
<div class="drive"><div class="dpad">
<button type="button" class="pad" data-dir="forward" aria-label="Forward" disabled>▲</button>
<button type="button" class="pad" data-dir="left" aria-label="Left" disabled>◀</button>
<button type="button" class="pad pad-stop" id="halt" aria-label="Stop" disabled>STOP</button>
<button type="button" class="pad" data-dir="right" aria-label="Right" disabled>▶</button>
<button type="button" class="pad" data-dir="back" aria-label="Back" disabled>▼</button></div>
<div class="driveSide"><label>Speed <b id="speedValue">30%</b><input type="range" id="speed" min="10" max="100" value="30" step="5"></label>
<button id="lamp" disabled>Lamp on</button><div id="driveStatus" class="muted"></div></div></div></section>

<section class="card"><div class="head"><h2>Diagnostics</h2><button id="copyDiag">Copy diagnostics</button></div>
<div id="diag" class="muted">Connect to a rover to see stream health.</div>
<pre class="log small" id="events"></pre></section>

<section class="card prompt" id="promptCard" hidden><h2>Waiting for you</h2><div class="q" id="promptText"></div>
<div class="choices" id="choices"></div><div class="row" id="freeText" hidden><label>Answer<input id="answer"></label><button id="send" class="primary">Send</button></div></section>

<section class="card"><h2>Results</h2><div id="results" class="muted">No results yet.</div><div class="muted">Router: <a id="admin" href="#" target="_blank">admin overview</a> · <a id="review" href="#" target="_blank">fine-tuning review API</a></div></section>

<section class="card" style="grid-column:1/-1"><h2>Session log</h2><pre class="log" id="log"></pre><div class="err" id="error"></div></section>
{{ROUTER_EVAL}}
</main>
<script src="/static/leaflet/leaflet.js"></script>
<script src="/static/vendor/AgoraRTC_N-4.24.2.js"></script>
<script src="/static/operator.js"></script>
</body></html>
"""


LANDING = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoboColosseum Rover Operator</title><style>{{THEME}}
.choices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;max-width:1400px;margin:0 auto;padding:24px}
@media(max-width:760px){.choices{grid-template-columns:minmax(0,1fr)}}
.choice{display:grid;gap:10px;padding:22px;border:1px solid var(--line-2);background:var(--card);text-decoration:none;align-content:start}
.choice:hover{border-color:var(--accent)}.choice b{font:700 18px/22px var(--mono);text-transform:uppercase;color:var(--ink-hi)}
.choice small{font:500 13px/1.3 var(--sans);color:var(--muted)}.choice p{margin:0}.choice span{color:var(--accent);font-weight:600}
</style></head><body>
<header class="top"><a class="brand" href="/"><b>RoboColosseum</b><span>Earth Rover operator</span></a></header>
<div class="head-wrap"><section class="page-head"><div><h1>Earth Rover Mini+<span class="h1-sub"> · operator</span></h1>
<p class="lede">Pick the track to run. Each one has its own page; both connect to the same rover from this computer.</p></div></section></div>
<div class="choices">
<a class="choice" href="/open"><b>Open track</b><small>{{OPEN_TAG}}</small><p>{{OPEN_LEDE}}</p><span>Open /open →</span></a>
<a class="choice" href="/fine-tuning"><b>Fine-tune track</b><small>{{FINE_TAG}}</small><p>{{FINE_LEDE}}</p><span>Open /fine-tuning →</span></a>
</div></body></html>
"""




# The Open page: four steps (instruction, model, rover, Start) beside the live camera. Start opens a FrodoBots ride
# and hands it to the chosen model (rover_harness); the Router's A/B evaluation sits folded at the bottom.
OPEN_SETUP = r"""<section class="card" id="connect"><div class="head"><h2>Open track comparison</h2><span class="chip">Policy A vs Policy B · counts on the leaderboard</span></div>
<ol class="flow">
<li class="step" id="step1"><div class="step-head"><span class="num">1</span><h3>Connect the rover</h3><span class="tick"></span></div>
<div class="row"><label>Bot slug<input id="bot" placeholder="your-bot-slug"></label><button id="connectBtn" class="primary">Connect</button><button id="disconnectBtn" hidden>Disconnect</button></div>
<div id="status" class="muted"></div></li>
<li class="step" id="step2"><div class="step-head"><span class="num">2</span><h3>Choose the two policies</h3><span class="tick"></span></div>
<div class="muted">Two different models. Each drives the same instruction on its own ride: A first, then B.</div>
<div class="pair"><div><h4>Policy A</h4><div class="models" id="modelsA" role="radiogroup" aria-label="Policy A"></div></div>
<div><h4>Policy B</h4><div class="models" id="modelsB" role="radiogroup" aria-label="Policy B"></div></div></div></li>
<li class="step" id="step3"><div class="step-head"><span class="num">3</span><h3>Write the instruction</h3><span class="tick"></span></div>
<div class="muted">One instruction, in English. Both policies get exactly the same one.</div>
<div class="instr-list" id="instructionList"><div class="instr"><span class="instr-n">1</span><textarea id="instruction" rows="2" placeholder="Drive to the nearest tree and stop next to it."></textarea></div></div>
<div class="sugg" id="instructionSugg"></div>
<label>Scene <span class="muted">(optional)</span><input id="abScene" placeholder="Garden, grass and dirt path, trees" spellcheck="false"></label></li>
<li class="step" id="step4"><div class="step-head"><span class="num">4</span><h3>Run Policy A, reset, run Policy B</h3><span class="tick"></span></div>
<div class="row limits"><label>Max steps<input id="maxSteps" type="number" min="5" max="200" step="1" value="60"></label>
<label>Max minutes<input id="maxMinutes" type="number" min="1" max="60" step="1" value="10"></label></div>
<div class="row"><button id="abStartA" class="primary big">Start Policy A</button><button id="abStartB" class="primary big" hidden>Start Policy B</button>
<button id="abStop" class="danger big" hidden>Stop and end ride</button><button id="abDiscard" hidden>Discard comparison</button><button id="abRetry" hidden>Retry uploads</button></div>
<div id="abStatus" class="muted"></div><div id="abUploads" class="muted"></div></li>
<li class="step" id="step5"><div class="step-head"><span class="num">5</span><h3>Compare</h3><span class="tick"></span></div>
<div id="step5body" hidden><div class="compare">
<div class="side"><h4 id="abLabelA">Policy A</h4><div class="pick" role="radiogroup" aria-label="Policy A result"><button type="button" data-score-side="A" data-success="true">Success</button><button type="button" data-score-side="A" data-success="false">Failure</button></div>
<div class="pick partial" id="abPartialRowA"><span class="muted">Progress</span><button type="button" data-partial-side="A" data-partial="0">0</button><button type="button" data-partial-side="A" data-partial="25">25</button><button type="button" data-partial-side="A" data-partial="50">50</button><button type="button" data-partial-side="A" data-partial="75">75</button><input id="abPartialA" type="number" min="0" max="100" step="5" aria-label="Policy A progress, 0 to 100"></div></div>
<div class="side"><h4 id="abLabelB">Policy B</h4><div class="pick" role="radiogroup" aria-label="Policy B result"><button type="button" data-score-side="B" data-success="true">Success</button><button type="button" data-score-side="B" data-success="false">Failure</button></div>
<div class="pick partial" id="abPartialRowB"><span class="muted">Progress</span><button type="button" data-partial-side="B" data-partial="0">0</button><button type="button" data-partial-side="B" data-partial="25">25</button><button type="button" data-partial-side="B" data-partial="50">50</button><button type="button" data-partial-side="B" data-partial="75">75</button><input id="abPartialB" type="number" min="0" max="100" step="5" aria-label="Policy B progress, 0 to 100"></div></div></div>
<div class="row prefer"><span class="scoreLabel">Which was better?</span><div class="pick" role="radiogroup" aria-label="Preference"><button type="button" data-pref="A">Policy A</button><button type="button" data-pref="tie">Tie</button><button type="button" data-pref="B">Policy B</button></div></div>
<label>Comment<textarea id="abComment" maxlength="4000" placeholder="What made one better? Where did each go wrong?"></textarea></label>
<div class="row"><button id="abSubmit" class="primary big">Submit to the Router</button><span id="abSubmitStatus" role="status" aria-live="polite"></span></div></div></li>
</ol>
<div hidden><button id="list">List missions</button><select id="mission"><option value=""></option></select><select id="checkpoint"><option value="">last</option></select>
<input type="hidden" id="track" value="open"><input type="hidden" id="execute" value="1"></div></section>"""

AI_RUN = r"""<section class="card ai" id="aiCard" hidden><div class="head"><h2>Model run</h2><span class="muted" id="aiRide"></span></div>
<div class="aiNow"><figure><img id="aiPicture" alt="The last picture the model got"><small>The last picture the model got</small></figure>
<div class="aiFacts"><div class="aiHead"><b id="aiLabel"></b><span class="chip" id="aiState"></span></div>
<div class="lead" id="aiDetail"></div><div class="figures" id="aiFigures"></div>
<ol class="stages" id="aiStages"></ol><div><button id="aiStop" class="danger">Stop and end ride</button></div></div></div>
<h3>Steps</h3><ol class="aiLog" id="aiLog"></ol></section>"""

ROUTER_EVAL = r"""<section class="card" style="grid-column:1/-1"><details class="router-eval"><summary><h2>Router evaluation (A/B)</h2>
<span class="muted">Official Open track comparisons: the Router picks two models, a local Policy Server runs them, you score both. Needs the client token.</span></summary>
<div class="inner"><div class="row"><label>Router URL<input id="routerUrl" placeholder="https://router.example.com" spellcheck="false" autocomplete="off"></label></div>
<div class="row"><label>Policy Server<input id="policyUrl" placeholder="{{POLICY_PLACEHOLDER}}" spellcheck="false" autocomplete="off"></label><button id="applyEndpoints">Apply</button></div>
<div id="endpointInfo" class="muted"></div><div class="muted"><small>{{POLICY_HINT}}</small></div>
<label>Scene<input id="scene" placeholder="Plaza, paved, pedestrians, planters with kerbs" spellcheck="false"></label>
<div class="muted">Uses the instruction from step 1 and the rover from step 3.</div>
<div class="row"><button id="start" class="primary">{{START}}</button></div><div id="missionInfo" class="muted"></div></div></details></section>"""

FINE_SETUP = r"""<section class="card" id="connect"><h2>1 · Router, model and rover</h2>
<h3>Router and model</h3>
<div class="row"><label>Router URL<input id="routerUrl" placeholder="https://router.example.com" spellcheck="false" autocomplete="off"></label></div>
<div class="row"><label>Policy Server (the model)<input id="policyUrl" placeholder="{{POLICY_PLACEHOLDER}}" spellcheck="false" autocomplete="off"></label><button id="applyEndpoints">Apply</button></div>
<div id="endpointInfo" class="muted"></div><div class="muted"><small>{{POLICY_HINT}}</small></div>
<h3>Rover</h3>
<div class="row"><label>Bot slug<input id="bot" placeholder="your-bot-slug"></label><button id="connectBtn" class="primary">Connect</button><button id="disconnectBtn" hidden>Disconnect</button><button id="list">List missions</button></div>
<div id="status" class="muted"></div>
<div class="row"><label>Mission<select id="mission"><option value="">— choose after listing —</option></select></label>
<label>Destination checkpoint<select id="checkpoint"><option value="">last</option></select></label></div>
<div class="row"><input type="hidden" id="track" value="{{TRACK}}">
<input type="hidden" id="execute" value="1">
<button id="start" class="primary">{{START}}</button></div>
<div id="missionInfo" class="muted"></div></section>
"""


def render_page(track):
    """The operator page for one track: its title, lede and start button, the track switch, and the page's track."""
    info = TRACK_PAGES[track]
    open_page = track == 'open'
    values = {'SETUP': OPEN_SETUP if open_page else FINE_SETUP, 'AI_RUN': AI_RUN if open_page else '',
              'ROUTER_EVAL': ROUTER_EVAL if open_page else '', 'THEME': THEME, 'TRACK': track, 'TITLE': info['title'], 'LEDE': info['lede'], 'START': info['start'],
              'POLICY_PLACEHOLDER': info['policy_placeholder'], 'POLICY_HINT': info['policy_hint'],
              'OPEN_TAG': TRACK_PAGES['open']['tag'], 'FINE_TAG': TRACK_PAGES['fine-tuning']['tag'],
              'OPEN_ON': ' on' if track == 'open' else '', 'FINE_ON': ' on' if track == 'fine-tuning' else '',
              'OPEN_CURRENT': ' aria-current="page"' if track == 'open' else '',
              'FINE_CURRENT': ' aria-current="page"' if track == 'fine-tuning' else ''}
    html = PAGE
    for name, value in values.items():
        html = html.replace('{{' + name + '}}', value)
    return html


def render_landing():
    html = LANDING
    for name, value in {'THEME': THEME, 'OPEN_TAG': TRACK_PAGES['open']['tag'], 'FINE_TAG': TRACK_PAGES['fine-tuning']['tag'],
                        'OPEN_LEDE': TRACK_PAGES['open']['lede'], 'FINE_LEDE': TRACK_PAGES['fine-tuning']['lede']}.items():
        html = html.replace('{{' + name + '}}', value)
    return html


ROUTES = {'/open': 'open', '/fine-tuning': 'fine-tuning'}
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')
ALIASES = {'/fine-tune': '/fine-tuning', '/finetuning': '/fine-tuning', '/open-track': '/open'}


class Handler(BaseHTTPRequestHandler):
    operator: Operator = None  # set by serve()

    def log_message(self, format, *args):  # keep the terminal for the evaluation log
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body, content_type):
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name):
        first, _, rest = name.partition('/')
        root = STATIC_ROOTS.get(first)
        if root is not None:
            name = rest
        else:
            root = STATIC
        path = (root / name).resolve()
        if not name or '\x00' in name or root.resolve() not in path.parents or not path.is_file():
            return self._json({'error': 'not found'}, 404)
        self._bytes(path.read_bytes(), STATIC_TYPES.get(path.suffix, 'application/octet-stream'))

    def _refuse(self):
        """Answer only this computer's own page. The server listens on localhost, but a web page the operator has
        open could still send it requests (or reach it through DNS rebinding) and move the rover or open rides.
        Returns True when the request was refused."""
        host = urlsplit('//' + (self.headers.get('Host') or '')).hostname
        if host not in LOCAL_HOSTS:
            self._json({'error': 'This page only answers on 127.0.0.1 or localhost'}, 403)
            return True
        if self.command != 'POST':
            return False
        origin = self.headers.get('Origin')
        if origin is not None:
            parts = urlsplit(origin)
            if (parts.scheme != 'http' or parts.hostname not in LOCAL_HOSTS
                    or parts.port != self.server.server_address[1]):
                self._json({'error': 'Requests must come from this operator page'}, 403)
                return True
        if (self.headers.get('Content-Type') or '').split(';')[0].strip().lower() != 'application/json':
            self._json({'error': 'Send JSON (Content-Type: application/json)'}, 415)
            return True
        return False

    def do_GET(self):
        if self._refuse():
            return
        parts = urlsplit(self.path)
        path = parts.path.rstrip('/') or '/'
        if path == '/':
            self._bytes(render_landing().encode(), 'text/html; charset=utf-8')
        elif path in ROUTES:
            self._bytes(render_page(ROUTES[path]).encode(), 'text/html; charset=utf-8')
        elif path in ALIASES:
            self.send_response(302)
            self.send_header('Location', ALIASES[path])
            self.send_header('Content-Length', '0')
            self.end_headers()
        elif parts.path.startswith('/static/'):
            self._static(parts.path[len('/static/'):])
        elif parts.path == '/api/state':
            self.operator.seen()
            self._json(self.operator.state())
        elif parts.path == '/api/missions':
            bot = parse_qs(parts.query).get('bot', [''])[0].strip()
            if not bot:
                return self._json({'missions': [], 'error': 'Enter a bot slug first.'})
            try:
                self._json(self.operator.missions(bot))
            except Exception as exc:
                self._json({'missions': [], 'error': f'{type(exc).__name__}: {exc}'[:300]})
        elif parts.path == '/api/diagnostics':
            self._json(self.operator.diagnostics_dump())
        elif parts.path == '/harness/picture.jpg':
            picture = self.operator.harness_picture()
            if picture is None:
                return self._json({'error': 'no picture'}, 404)
            self._bytes(picture, 'image/jpeg')
        elif parts.path == '/frame.jpg':
            frame = self.operator.frame_jpeg()
            if frame is None:
                return self._json({'error': 'no frame'}, 404)
            self._bytes(frame, 'image/jpeg')
        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        if self._refuse():
            return
        length = int(self.headers.get('Content-Length') or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            return self._json({'error': 'invalid JSON'}, 400)
        try:
            if self.path == '/api/start':
                self.operator.start(bot=str(payload.get('bot', '')), mission=str(payload.get('mission', '')),
                                    checkpoint=str(payload.get('checkpoint', '')), track=str(payload.get('track', '')),
                                    execute=bool(payload.get('execute', True)),
                                    instruction=str(payload.get('instruction', '')), scene=str(payload.get('scene', '')))
                self._json({'ok': True})
            elif self.path == '/api/harness/start':
                instructions = payload.get('instructions')
                if not isinstance(instructions, list):
                    instructions = [str(payload.get('instruction', ''))]
                self._json({'ok': True, 'run': self.operator.start_harness(
                    str(payload.get('model', '')), [str(item) for item in instructions],
                    payload.get('max_steps'), payload.get('max_minutes'))})
            elif self.path == '/api/harness/stop':
                self._json({'ok': self.operator.stop_harness('Stopped by the operator')})
            elif self.path == '/api/ab/start':
                self._json({'ok': True, 'ab': self.operator.ab_start(
                    payload.get('model_a', ''), payload.get('model_b', ''), str(payload.get('instruction', '')),
                    str(payload.get('scene', '')), payload.get('max_steps'), payload.get('max_minutes'))})
            elif self.path == '/api/ab/run_b':
                self._json({'ok': True, 'ab': self.operator.ab_run_b()})
            elif self.path == '/api/ab/submit':
                self._json({'ok': True, 'ab': self.operator.ab_submit(
                    payload.get('scores'), payload.get('preference'), str(payload.get('comment', '')))})
            elif self.path == '/api/ab/retry':
                self._json({'ok': True, 'ab': self.operator.ab_retry_uploads()})
            elif self.path == '/api/ab/discard':
                self._json({'ok': True, 'ab': self.operator.ab_discard()})
            elif self.path == '/api/endpoints':
                policy = payload.get('policy')
                self._json(self.operator.set_endpoints(str(payload.get('router', '')),
                                                       None if policy is None else str(policy)))
            elif self.path == '/api/answer':
                self._json({'ok': self.operator.answer(payload.get('value', ''))})
            elif self.path == '/api/connect':
                bot = str(payload.get('bot', '')).strip()
                if not bot:
                    raise ValueError('Enter a bot slug first')
                self.operator.connect(bot)
                self._json({'ok': True})
            elif self.path == '/api/disconnect':
                self.operator.disconnect()
                self._json({'ok': True})
            elif self.path == '/api/drive':
                self.operator.drive(payload.get('linear', 0), payload.get('angular', 0))
                self._json({'ok': True})
            elif self.path == '/api/halt':
                self._json(self.operator.halt())
            elif self.path == '/api/lamp':
                self._json({'ok': True, 'lamp': self.operator.set_lamp(payload.get('on', False))})
            elif self.path == '/api/abort':
                self.operator.abort_trial()
                self._json({'ok': True})
            elif self.path == '/api/stop':
                self.operator.stop_session()
                self._json({'ok': True})
            else:
                self._json({'error': 'not found'}, 404)
        except Exception as exc:
            self._json({'ok': False, 'error': f'{type(exc).__name__}: {exc}'[:300]}, 409)


def serve(config, *, host='127.0.0.1', port=8770, verify_keys=False):
    operator = Operator(config)
    operator.verify_keys = verify_keys
    handler = type('OperatorHandler', (Handler,), {'operator': operator})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, operator


def main():
    parser = argparse.ArgumentParser(description='Local operator page for Earth Rover evaluations')
    parser.add_argument('config', nargs='?', default='configs/robot.yaml')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--env-file', default='.env',
                        help='KEY=VALUE file loaded before the config (default ./.env): provider keys, FRODOBOTS_SDK_TOKEN, '
                             'COLOSSEUM_CLIENT_TOKEN, ROBOCOLOSSEUM_ROUTER_URL, FRODOBOTS_API_URL')
    parser.add_argument('--track', choices=sorted(TRACK_PAGES), help='open this track\'s page instead of the landing page')
    args = parser.parse_args()
    loaded = load_env_file(args.env_file)
    if loaded:
        print(f'Loaded from {args.env_file}: {", ".join(sorted(loaded))}', flush=True)
    config = RobotClientConfig.from_yaml(args.config)
    if not client_token_set(config.token) and os.environ.get('COLOSSEUM_CLIENT_TOKEN'):
        config = replace(config, token=os.environ['COLOSSEUM_CLIENT_TOKEN'].strip())
    # The Router checks the institution header against the client token's binding.
    if not placeholder_free(config.institution) and os.environ.get('COLOSSEUM_INSTITUTION', '').strip():
        config = replace(config, institution=os.environ['COLOSSEUM_INSTITUTION'].strip())
    if config.robot_type != ROVER_TYPE:
        print(f'Note: {config.robot_type} prompts are shown on the page too, but the live view is for the Earth Rover.', flush=True)
    server, _ = serve(config, port=args.port, verify_keys=True)  # the real page checks each model's key and ID
    base = f'http://127.0.0.1:{server.server_address[1]}'
    url = base + ('/' + args.track if args.track else '/')
    print(f'Operator pages: {base}/open (Open track) · {base}/fine-tuning (Fine-tune track)  (Ctrl-C to quit)', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
