"""The rover driving loop shared by every model harness: tools, limits, when to send a picture, how to move.

A harness drives one step at a time, stop-and-look, like the Policy Server's ``rover_agent``:

1. Capture: once the rover has stopped and settled, wait for a camera frame received after that moment, so
   the model never sees motion blur or a picture from before its last move. The front camera goes in every
   step; the rear one only after the model asks for it with ``look``.
2. Ask: one request to the model with the instruction, the rover's state, what the recent steps did and the
   picture(s). Each request stands alone (no server-side conversation), so a step can be retried or
   skipped without editing earlier turns.
3. Act: exactly one tool call. ``drive`` streams the command at 10 Hz for up to ``max_seconds`` through the
   page's single drive thread, then a confirmed stop and a short settle. ``look`` keeps the rover still,
   optionally waits, and picks the cameras for the next picture. ``done`` and ``give_up`` end the run.

The rover is stopped (confirmed) whenever the run ends, for any reason. Nothing here is an evaluation: a run
is not sent to the Router and is not recorded.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FRONT, REAR = 'front_image', 'rear_image'
CAMERA_NAMES = {FRONT: 'front', REAR: 'rear'}

# Room to drive like a careful driver: slow and short near anything, faster and longer on open ground or slopes.
LIMITS = {'max_forward': 0.6, 'max_reverse': 0.3, 'max_turn': 0.6, 'min_seconds': 0.2, 'max_seconds': 3.0}
SEND_HZ = 10  # the rover expects the held command again at 10 Hz, like the SDK dashboard
SETTLE_S = 0.5  # after the confirmed stop, before the next picture
# The video reaches us 1-3 s late, so a frame received just after the stop can still show the rover moving. After a
# move the next picture waits until two distinct frames at least STILL_GAP_S apart look the same (or STILL_MAX_S).
STILL_GAP_S = 0.2
STILL_DIFF = 3.0  # mean absolute difference (0-255) of two small grey views: the camera view is still
STILL_MAX_S = 4.0
VIEW_SIZE = (64, 36)
VIEW_BARELY, VIEW_LITTLE = 4.0, 12.0  # how much a move changed the view: barely / a little / a lot
FRAME_WAIT_S = 3.0  # how long to wait for a frame received after the stop
STALE_FRAME_S = 2.0
MAX_LOOK_WAIT_S = 5.0
MAX_STEPS = 60
MAX_RUN_S = 600.0
HISTORY_STEPS = 12  # recent steps described in full (note and effect) in each request; older ones in one line each
MAX_ATTEMPTS = 3  # replies without a valid tool call before the run stops
IMAGE_LONG_EDGE = 1024
JPEG_QUALITY = 80
PAGE_SILENT_S = 6.0  # the run stops when the operator page stops polling
MAX_STAGES = 10  # instructions per run, done in order
STALL_STEPS, STALL_M = 3, 0.5  # this many forward moves that barely change the view (or cover < STALL_M by GPS)
RETURN_WORDS = re.compile(r'\b(start|starting|back|return|origin|came from)\b', re.I)

ROVER_NOTES = (
    'The Earth Rover Mini+ is a small four-wheeled outdoor robot, about 30 cm long. Its front camera sits about '
    '14 cm above the ground, so kerbs, steps and low plants look large and nearby objects fill the view. It drives '
    'on pavements and paths in public places where people walk. It cannot climb kerbs or steps: driving onto a '
    'raised edge can flip it.')

SYSTEM_PROMPT = """You are driving a small robot rover for a person who is watching it, one short move at a time.

{notes}

How each step works:
- You get the operator's instruction, the rover's GPS and compass, where the rover started, what your recent steps did, and a fresh picture from the front camera, taken after the rover stopped. You also get the rear camera when you asked for it with `look`, and a picture of the starting position when the instruction needs it.
- The instruction can have several stages, done in order. Work only on the current stage.
- Reply with exactly one tool call. The rover is still while you decide, and you see the result in the next step.
- `drive` moves the rover for {min_seconds:g} to {max_seconds:g} s and then stops it. `forward` is the speed, from -{max_reverse:g} (reverse) to {max_forward:g}. `turn` is the turning rate, from -{max_turn:g} to {max_turn:g}: positive turns left, negative turns right. Use forward 0 with a turn to rotate in place, or forward with a turn to steer while driving, like a car. The ground changes how far a move goes, so check what each move actually did before the next one: each step says how much the camera view changed.
- Turning in place (forward 0 with a turn) makes the rover drift backward, especially uphill, on grass or with a gentle turn: the wheels that go backward start first and stronger, and below a turn of about 0.4 the wheels on the other side may not move at all. Prefer turning while driving forward (forward 0.2 to 0.3 with the turn), like a car. When you must turn in place, use a turn of at least 0.4 and expect to lose a little ground.
- Drive like a careful driver: when the way ahead is clear and open, use longer, faster moves (forward 0.4 to {max_forward:g}, 2 to {max_seconds:g} s). Uphill, on grass or loose ground, use more speed: at low speed the wheels slip. Near obstacles, edges or people, slow down and use short moves.
- Pictures are taken once the rover has stopped and the camera view is still.
- `look` keeps the rover still and gets a new picture in the next step: the front camera, the rear camera, or both. Use it to check behind you before reversing, to look again after waiting for someone to pass (wait_seconds), or when the last picture was unclear.
- Call `done` when the current stage is complete, judged from the picture. With more stages, the run then continues with the next one; after the last stage, `done` ends the run. Call `give_up` only if the rover is stuck or the instruction cannot be followed safely; it ends the run with the instruction not completed.
- If a few moves in a row barely move the rover, it is stuck or slipping: try another way (rotate, reverse, go around) instead of repeating the same move.
- Each step lists every move you have made since the start (the recent ones with your notes and what they did) and totals since the start. Use them to know where you are and to retrace your path, for example to return to where you started.

GPS and compass are approximate:
- GPS readings can be off by several metres and can jump between readings even when the rover is still; the compass can be off by tens of degrees.
- Treat the GPS position, the metres a move covered by GPS, the distance and bearing to the start, and compass changes as rough, complementary hints. Never decide from GPS alone that you have arrived, that a move worked, or that it failed.
- The pictures are your main source: judge where you are, what a move did and when a stage is complete from what you see, and use your list of earlier moves to know where you came from.
- Every tool takes a short `note`: what you see and why you chose this step. The operator reads it live.

Safety comes first:
- Stay on paved paths. Never drive towards kerbs, steps, ledges, water, plants or road traffic.
- Keep well clear of people, animals and bicycles. If one is close or coming towards you, stay still (`look` with wait_seconds) or move away.
- If you cannot see clearly ahead, rotate in place or `look` before driving forwards. Check the rear camera before reversing.
- Prefer several short moves over one long move when anything is near."""


def tool_specs(limits=LIMITS):
    """The four tools, provider-neutral: name, description and a strict JSON Schema.

    Ranges live in the descriptions and are checked by ``validate``: strict schemas on both providers reject
    numeric ``minimum``/``maximum`` keywords.
    """
    note = {'type': 'string', 'description': 'One or two sentences: what you see and why you chose this step.'}

    def schema(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}

    return [
        {'name': 'drive',
         'description': (f"Move the rover, then stop. forward: speed from -{limits['max_reverse']:g} (reverse) to "
                         f"{limits['max_forward']:g}. turn: turning rate from -{limits['max_turn']:g} to "
                         f"{limits['max_turn']:g}, positive = left. seconds: {limits['min_seconds']:g} to "
                         f"{limits['max_seconds']:g}. forward 0 with a turn rotates in place."),
         'parameters': schema({
             'forward': {'type': 'number', 'description': f"-{limits['max_reverse']:g} to {limits['max_forward']:g}"},
             'turn': {'type': 'number', 'description': f"-{limits['max_turn']:g} to {limits['max_turn']:g}, positive = left"},
             'seconds': {'type': 'number', 'description': f"{limits['min_seconds']:g} to {limits['max_seconds']:g}"},
             'note': note})},
        {'name': 'look',
         'description': ('Stay still and get a new picture in the next step. camera: front, rear or both. '
                         f'wait_seconds: 0 to {MAX_LOOK_WAIT_S:g}, how long to wait before the picture '
                         '(for example while a person passes).'),
         'parameters': schema({
             'camera': {'type': 'string', 'enum': ['front', 'rear', 'both']},
             'wait_seconds': {'type': 'number', 'description': f'0 to {MAX_LOOK_WAIT_S:g}'},
             'note': note})},
        {'name': 'done',
         'description': ('The current stage of the instruction is complete. With more stages the run continues with the '
                         'next one; after the last stage it ends the run.'),
         'parameters': schema({'note': note})},
        {'name': 'give_up',
         'description': 'The rover is stuck or the instruction cannot be followed safely. Ends the run, not completed.',
         'parameters': schema({'note': note})},
    ]


def _number(arguments, name, low, high):
    value = arguments.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a number')
    if not low - 1e-9 <= value <= high + 1e-9:
        raise ValueError(f'{name} must be between {low:g} and {high:g}')
    return float(min(max(value, low), high))


def validate(tool, arguments, limits=LIMITS):
    """A tool call as the harness runs it, or ValueError with what to fix (sent back to the model)."""
    if not isinstance(arguments, dict):
        raise ValueError('arguments must be a JSON object')
    note = arguments.get('note')
    if not isinstance(note, str) or not note.strip():
        raise ValueError('note is required: say what you see and why')
    note = note.strip()[:500]
    if tool in {'done', 'give_up'}:
        return {'note': note}
    if tool == 'drive':
        return {'forward': _number(arguments, 'forward', -limits['max_reverse'], limits['max_forward']),
                'turn': _number(arguments, 'turn', -limits['max_turn'], limits['max_turn']),
                'seconds': _number(arguments, 'seconds', limits['min_seconds'], limits['max_seconds']), 'note': note}
    if tool == 'look':
        camera = arguments.get('camera')
        if camera not in {'front', 'rear', 'both'}:
            raise ValueError('camera must be front, rear or both')
        return {'camera': camera, 'wait_seconds': _number(arguments, 'wait_seconds', 0.0, MAX_LOOK_WAIT_S), 'note': note}
    raise ValueError(f'unknown tool {tool!r}: use drive, look, done or give_up')


def jpeg(pixels, long_edge=IMAGE_LONG_EDGE, quality=JPEG_QUALITY):
    """RGB uint8 HxWx3 → JPEG bytes, scaled down so the long edge is at most ``long_edge``."""
    from PIL import Image
    image = Image.fromarray(pixels)
    scale = long_edge / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
    output = io.BytesIO()
    image.save(output, format='JPEG', quality=quality)
    return output.getvalue()


def metres(a, b):
    """Ground distance between two (latitude, longitude) pairs."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    x = (lon2 - lon1) * math.cos((lat1 + lat2) / 2)
    return math.hypot(x, lat2 - lat1) * 6_371_000.0


def gps_fix(telemetry):
    if not telemetry:
        return None
    latitude, longitude = telemetry.get('latitude'), telemetry.get('longitude')
    if not isinstance(latitude, (int, float)) or not isinstance(longitude, (int, float)):
        return None
    if (latitude, longitude) == (0, 0) or not (math.isfinite(latitude) and math.isfinite(longitude)):
        return None
    return float(latitude), float(longitude)


def describe_rover(telemetry):
    if not telemetry:
        return 'No telemetry from the rover yet.'
    parts = []
    fix = gps_fix(telemetry)
    parts.append(f'GPS {fix[0]:.6f}, {fix[1]:.6f} (approximate)' if fix else 'GPS has no fix')
    heading = telemetry.get('heading_deg')
    if isinstance(heading, (int, float)) and math.isfinite(heading):
        parts.append(f'compass heading {heading:.0f}° clockwise from north (approximate)')
    battery = telemetry.get('battery')
    if isinstance(battery, (int, float)) and math.isfinite(battery):
        parts.append(f'battery {battery:.0f}%')
    return '; '.join(parts) + '.'


def bearing_deg(a, b):
    """Compass bearing from (lat, lon) a to b, clockwise from north."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    x = math.sin(lon2 - lon1) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    return math.degrees(math.atan2(x, y)) % 360


def view_of(pixels):
    """A small grey copy of a picture, to tell whether the view moved."""
    from PIL import Image
    return np.asarray(Image.fromarray(pixels).convert('L').resize(VIEW_SIZE, Image.BILINEAR), dtype=np.float32)


def view_change(a, b):
    return float(np.mean(np.abs(a - b)))


def instruction_list(instructions):
    """One instruction or several, stripped, in order; empty ones dropped."""
    if isinstance(instructions, str):
        instructions = [instructions]
    return [str(item).strip() for item in instructions or [] if str(item).strip()]


def _turned(before, after):
    try:
        delta = (float(after['heading_deg']) - float(before['heading_deg']) + 180) % 360 - 180
    except (KeyError, TypeError, ValueError):
        return None
    return delta if math.isfinite(delta) else None


@dataclass
class Picture:
    camera: str  # front_image or rear_image
    jpeg: bytes
    age_s: float  # how old the frame was when it was sent
    title: str = ''  # set for pictures that are not this step's view, such as the starting position

    @property
    def label(self):
        return self.title or f'{CAMERA_NAMES[self.camera]} camera'


@dataclass
class Decision:
    """One model reply: the tool it called (None if it called none), its arguments and some bookkeeping."""
    tool: str | None
    arguments: dict
    text: str = ''  # any text the model wrote besides the call
    usage: dict = field(default_factory=dict)
    served_by: str = ''  # the model that answered, when a fallback ran
    extra_calls: int = 0


class HarnessError(RuntimeError):
    """The model or its API failed in a way another attempt will not fix."""


@dataclass(frozen=True)
class ModelSpec:
    """One model the page offers: which provider adapter talks to it, its model ID, its key and its tuning.

    Adding a model of a provider that already has an adapter is one more ModelSpec in ``models.MODELS``.
    """
    id: str  # the stable name the page and the API use
    label: str
    provider: str  # the adapter: a key of models.ADAPTERS
    model: str  # the provider's model ID
    env_key: str  # the API key variable in the client .env
    effort: str = 'low'  # reasoning effort per step: low keeps a step to a few seconds
    notes: str = ''  # model-specific guidance appended to the system prompt

    def key_set(self):
        return bool(os.environ.get(self.env_key, '').strip())

    def info(self):
        return {'id': self.id, 'label': self.label, 'provider': self.provider, 'model': self.model,
                'env_key': self.env_key, 'key_set': self.key_set()}


class Harness:
    """A provider adapter: how to reach the provider's API, how to turn a step into a request and the reply into a
    tool call. One instance drives one model, named by ``spec``. Subclasses implement ``make_client`` and ``decide``.
    """
    provider = ''
    provider_label = ''
    prompt_notes = ''  # provider-wide guidance appended to the system prompt

    def __init__(self, spec, client=None):
        if spec.provider != self.provider:
            raise ValueError(f'{spec.id} is a {spec.provider} model, not {self.provider}')
        self.spec = spec
        self._client = client

    label = property(lambda self: self.spec.label)
    model = property(lambda self: self.spec.model)
    env_key = property(lambda self: self.spec.env_key)

    @property
    def client(self):
        if self._client is None:
            key = os.environ.get(self.env_key, '').strip()
            if not key:
                raise HarnessError(f'{self.env_key} is not set in the client .env')
            self._client = self.make_client(key)
        return self._client

    def make_client(self, api_key):
        raise NotImplementedError

    def system_prompt(self, limits=LIMITS):
        prompt = SYSTEM_PROMPT.format(notes=ROVER_NOTES, **limits)
        return '\n\n'.join(part for part in (prompt, self.prompt_notes, self.spec.notes) if part)

    def check(self):
        """Before a ride opens: the API key works and the model exists (a free lookup, no tokens).
        Raise HarnessError with what to fix; adapters without a check pass."""

    def decide(self, system, text, pictures, tools):
        """Send one step; return a Decision. Raise HarnessError for failures a retry will not fix."""
        raise NotImplementedError


class HarnessRun(threading.Thread):
    """One drive: a harness, the rover and the operator's instruction, until done, give_up, a limit or STOP.

    ``rover`` provides ``frame(camera)`` → (pixels, monotonic stamp) or None, ``telemetry()`` → dict or None,
    ``command(forward, turn)`` (a held command, re-sent until changed) and ``halt()`` → True once the rover
    confirmed the stop. ``alive()`` says whether the operator page is still watching.
    """

    def __init__(self, harness, rover, instructions, *, alive=lambda: True, limits=LIMITS, clock=time.monotonic,
                 max_steps=MAX_STEPS, max_run_s=MAX_RUN_S, settle_s=SETTLE_S, frame_wait_s=FRAME_WAIT_S):
        super().__init__(name=f'rover-harness-{harness.spec.id}', daemon=True)
        self.harness = harness
        self.rover = rover
        self.instructions = instruction_list(instructions)
        if not 1 <= len(self.instructions) <= MAX_STAGES:
            raise ValueError(f'Give 1 to {MAX_STAGES} instructions')
        # Several instructions are stages done in order; the run succeeds only when the model completes every one.
        self.stages = [{'instruction': text, 'status': 'active' if i == 0 else 'pending', 'step': None, 't': None,
                        'note': ''} for i, text in enumerate(self.instructions)]
        self.stage = 0
        self.instruction = (self.instructions[0] if len(self.instructions) == 1 else
                            '\n'.join(f'{i}. {text}' for i, text in enumerate(self.instructions, 1)))
        self.start_telemetry = None  # where the rover was before its first move
        self.start_picture = None
        self.view_now = None  # small grey copy of the last front picture
        self.view_before_move = None
        self.still_after_s = None  # how long the view took to go still after the last move
        self.alive = alive
        self.limits = dict(limits)
        self.clock = clock
        self.max_steps = max_steps
        self.max_run_s = max_run_s
        self.settle_s = settle_s
        self.frame_wait_s = frame_wait_s
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.log = deque(maxlen=200)
        self.history = []  # steps described back to the model
        self.status = 'starting'
        self.detail = ''
        self.outcome = None  # done, give_up, stopped, limit, error
        self.note = ''
        self.step = 0
        self.started = self.clock()
        self.ended = None
        self.usage = {}
        self.picture = None  # the last front picture the model got, for the page
        self.picture_seq = 0
        self.stopped_at = self.clock()
        self.stop_reason = ''
        self.success = False

    # --- control ---------------------------------------------------------------
    def stop(self, reason='Stopped by the operator'):
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def running(self):
        return self.is_alive() and self.ended is None

    def _check(self):
        if self.stop_event.is_set():
            raise _Stop(self.stop_reason or 'Stopped')
        if not self.alive():
            self.stop_reason = 'The operator page stopped watching; the rover was stopped'
            raise _Stop(self.stop_reason)

    def _wait(self, seconds):
        end = self.clock() + seconds
        while (left := end - self.clock()) > 0:
            self._check()
            self.stop_event.wait(min(left, 0.1))
        self._check()

    def _event(self, kind, text, **extra):
        with self.lock:
            self.log.append({'t': round(self.clock() - self.started, 1), 'step': self.step, 'kind': kind,
                             'text': text, **extra})

    def _set(self, status, detail=''):
        with self.lock:
            self.status, self.detail = status, detail

    # --- the loop --------------------------------------------------------------
    def run(self):
        try:
            self._event('info', f'{self.harness.label} ({self.harness.model}) drives: "{self.instructions[0]}"'
                        if len(self.stages) == 1 else
                        f'{self.harness.label} ({self.harness.model}) drives {len(self.stages)} stages. '
                        f'Stage 1: "{self.instructions[0]}"')
            self._loop()
        except _Stop as stop:
            self.outcome, self.note = 'stopped', str(stop)
            self._event('info', str(stop))
        except HarnessError as exc:
            self.outcome, self.note = 'error', str(exc)
            self._event('error', str(exc))
        except Exception as exc:  # the rover must still stop below
            self.outcome, self.note = 'error', f'{type(exc).__name__}: {exc}'[:300]
            self._event('error', self.note)
        finally:
            confirmed = False
            try:
                confirmed = bool(self.rover.halt())
            except Exception as exc:
                self._event('error', f'Final stop failed: {type(exc).__name__}: {exc}'[:300])
            if not confirmed:
                self._event('error', 'The rover did not confirm the final stop: use STOP on the page.')
            with self.lock:
                for stage in self.stages:
                    if stage['status'] == 'active':
                        stage['status'] = 'failed'
            self.ended = self.clock()
            self._set('ended', self.note)

    def _loop(self):
        cameras = (FRONT,)
        tools = tool_specs(self.limits)
        system = self.harness.system_prompt(self.limits)
        while True:
            self._check()
            if self.step >= self.max_steps:
                return self._finish('limit', f'Reached {self.max_steps} steps without done.')
            if self.clock() - self.started >= self.max_run_s:
                return self._finish('limit', f'Reached the {self.max_run_s:.0f} s limit without done.')
            self.step += 1
            moved = bool(self.history) and self.history[-1]['tool'] == 'drive'
            self._set('looking', 'Waiting for the camera view to go still' if moved else 'Waiting for a fresh picture')
            pictures = self._capture(cameras, settle=moved)
            if moved and self.view_before_move is not None and self.view_now is not None:
                self.history[-1]['view_change'] = round(view_change(self.view_before_move, self.view_now), 1)
            before = self.rover.telemetry()
            if self.start_telemetry is None:  # the starting position: before the first move
                self.start_telemetry = before or {}
                front = next((p for p in pictures if p.camera == FRONT), None)
                self.start_picture = front.jpeg if front is not None else None
            if self._needs_start_picture():
                pictures = pictures + [Picture(FRONT, self.start_picture, self.clock() - self.started,
                                               'starting position (front camera before the first move)')]
            decision = self._ask(system, before, pictures, tools)
            self._check()  # STOP while the model was thinking: do not act on its reply
            tool, arguments = decision
            if tool == 'done':
                self.history.append({'step': self.step, 'tool': tool, 'stage': self.stage + 1, **arguments})
                if self._complete_stage(arguments['note']):
                    return self._finish('done', arguments['note'])
                cameras = (FRONT,)
                continue
            if tool == 'give_up':
                self.history.append({'step': self.step, 'tool': tool, 'stage': self.stage + 1, **arguments})
                return self._finish(tool, arguments['note'])
            if tool == 'look':
                cameras = {'front': (FRONT,), 'rear': (REAR,), 'both': (FRONT, REAR)}[arguments['camera']]
                self._set('waiting', f"Still; next picture: {arguments['camera']}")
                if arguments['wait_seconds']:
                    self._wait(arguments['wait_seconds'])
                self.history.append({'step': self.step, 'tool': tool, **arguments})
                continue
            cameras = (FRONT,)
            self.view_before_move = self.view_now
            self._set('driving', f"forward {arguments['forward']:+.2f}, turn {arguments['turn']:+.2f}, "
                                 f"{arguments['seconds']:.1f} s")
            self._drive(arguments['forward'], arguments['turn'], arguments['seconds'])
            after = self.rover.telemetry()
            self.history.append({'step': self.step, 'tool': tool, **arguments, **self._effect(before, after)})

    def _complete_stage(self, note):
        """Close the current stage; True when it was the last one."""
        with self.lock:
            stage = self.stages[self.stage]
            stage.update(status='done', step=self.step, t=round(self.clock() - self.started, 1), note=note)
            self.stage += 1
            last = self.stage >= len(self.stages)
            if not last:
                self.stages[self.stage]['status'] = 'active'
        if len(self.stages) > 1:
            self._event('stage', f'Stage {self.stage} of {len(self.stages)} done: {note}')
            if not last:
                self._event('info', f'Stage {self.stage + 1}: "{self.stages[self.stage]["instruction"]}"')
        return last

    def _needs_start_picture(self):
        """The starting position matters after the first stage, or when the instruction mentions it."""
        if self.start_picture is None or self.step == 1:
            return False
        return self.stage > 0 or bool(RETURN_WORDS.search(self.stages[min(self.stage, len(self.stages) - 1)]['instruction']))

    def _finish(self, outcome, note):
        with self.lock:
            self.success = outcome == 'done' and all(stage['status'] == 'done' for stage in self.stages)
            for stage in self.stages:
                if stage['status'] == 'active':
                    stage['status'] = 'failed'
        self.outcome, self.note = outcome, note
        done = sum(stage['status'] == 'done' for stage in self.stages)
        if self.success:
            text = f'Success: {note}' if len(self.stages) == 1 else f'Success: all {len(self.stages)} stages done. {note}'
        else:
            names = {'done': 'Done', 'give_up': 'Gave up', 'limit': 'Stopped at a limit'}
            text = f'{names[outcome]}: {note}' + (f' ({done} of {len(self.stages)} stages done)' if len(self.stages) > 1 else '')
        self._event('end', text)

    def _still_front(self):
        """After a move: the first front frame whose view matches a distinct frame STILL_GAP_S earlier, so the
        picture shows where the rover ended up (the video lags), or the latest frame after STILL_MAX_S."""
        deadline = self.stopped_at + max(STILL_MAX_S, self.frame_wait_s)
        frame, previous = None, None  # previous: (view, received time) of the last distinct frame compared
        while True:
            self._check()
            latest = self.rover.frame(FRONT)
            if latest is not None and latest[1] > self.stopped_at:
                frame = latest
                if previous is None:
                    previous = (view_of(latest[0]), latest[1])
                elif latest[1] - previous[1] >= STILL_GAP_S:
                    current = view_of(latest[0])
                    if view_change(previous[0], current) < STILL_DIFF:
                        break
                    previous = (current, latest[1])
            if self.clock() >= deadline:
                break
            self.stop_event.wait(0.05)
        self.still_after_s = round(self.clock() - self.stopped_at, 1)
        return frame

    def _capture(self, cameras, settle=False):
        """Pictures for this step: frames received after the rover stopped. After a move the front picture also
        waits for the camera view to go still."""
        pictures = []
        for camera in cameras:
            deadline = self.clock() + self.frame_wait_s
            frame = None
            while camera == FRONT and settle:
                frame = self._still_front()
                break
            while not (camera == FRONT and settle):
                self._check()
                frame = self.rover.frame(camera)
                if frame is not None and frame[1] > self.stopped_at:
                    break
                if self.clock() >= deadline:
                    break
                self.stop_event.wait(0.1)
            if frame is None:
                if camera == FRONT:
                    raise HarnessError('No front camera picture from the rover: is the video playing?')
                self._event('info', 'The rear camera has no picture; sending the front one only.')
                continue
            age = max(0.0, self.clock() - frame[1])
            if camera == FRONT:
                self.view_now = view_of(frame[0])
            pictures.append(Picture(camera, jpeg(frame[0]), age))
        front = next((p for p in pictures if p.camera == FRONT), None)
        if front is not None:
            with self.lock:
                self.picture, self.picture_seq = front.jpeg, self.picture_seq + 1
        return pictures

    def _ask(self, system, telemetry, pictures, tools):
        feedback = ''
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._check()
            text = self.step_text(telemetry, pictures, feedback)
            self._set('thinking', f'{self.harness.label} is deciding (step {self.step})')
            asked = self.clock()
            decision = self.harness.decide(system, text, pictures, tools)
            latency = round(self.clock() - asked, 1)
            for key, value in (decision.usage or {}).items():
                if isinstance(value, int):
                    self.usage[key] = self.usage.get(key, 0) + value
            extra = {'latency_s': latency}
            if decision.served_by and decision.served_by != self.harness.model:
                extra['served_by'] = decision.served_by
            if decision.tool is None:
                feedback = 'Your last reply had no tool call. Reply with exactly one tool call: drive, look, done or give_up.'
                self._event('reject', 'No tool call' + (f': {decision.text[:200]}' if decision.text else ''), **extra)
                continue
            try:
                arguments = validate(decision.tool, decision.arguments, self.limits)
            except ValueError as exc:
                feedback = f'Your last call ({decision.tool}) was rejected: {exc}. Send a corrected call.'
                self._event('reject', f'{decision.tool} rejected: {exc}', arguments=decision.arguments, **extra)
                continue
            if decision.extra_calls:
                extra['ignored_calls'] = decision.extra_calls
            self._event('decision', arguments['note'], tool=decision.tool,
                        arguments={k: v for k, v in arguments.items() if k != 'note'}, **extra)
            return decision.tool, arguments
        raise HarnessError(f'{self.harness.label} sent no valid tool call in {MAX_ATTEMPTS} attempts')

    def _drive(self, forward, turn, seconds):
        end = self.clock() + seconds
        try:
            while self.clock() < end:
                self._check()
                self.rover.command(forward, turn)
                self.stop_event.wait(1 / SEND_HZ)
        finally:
            confirmed = self.rover.halt()
            self.stopped_at = self.clock()
        if not confirmed:
            raise HarnessError('The rover did not confirm the stop after a move')
        self._set('settling', 'Stopped; letting the rover settle')
        self._wait(self.settle_s)
        self.stopped_at = self.clock()

    @staticmethod
    def _effect(before, after):
        effect = {}
        a, b = gps_fix(before), gps_fix(after)
        if a and b:
            effect['moved_m'] = round(metres(a, b), 1)
        turned = _turned(before or {}, after or {})
        if turned is not None:
            effect['turned_deg'] = round(turned)
        return effect

    # --- the request text ------------------------------------------------------
    def _instruction_lines(self):
        if len(self.stages) == 1:
            return [f'Instruction from the operator: {self.instructions[0]}']
        lines = [f'Instruction from the operator, in {len(self.stages)} stages to do in order:']
        for i, stage in enumerate(self.stages, 1):
            if stage['status'] == 'done':
                lines.append(f'{i}. {stage["instruction"]} DONE at step {stage["step"]}: "{stage["note"]}"')
            elif stage['status'] == 'active':
                lines.append(f'{i}. {stage["instruction"]} <- CURRENT STAGE')
            else:
                lines.append(f'{i}. {stage["instruction"]} (later)')
        more = self.stage < len(self.stages) - 1
        lines.append('Call `done` when the current stage is complete; '
                     + ('the run then continues with the next stage.' if more else 'this is the last stage, so `done` ends the run.'))
        return lines

    def _start_line(self, telemetry):
        start, now = gps_fix(self.start_telemetry), gps_fix(telemetry)
        if self.start_telemetry is None or self.step == 1:
            return None
        if not start or not now:
            return 'Starting position: GPS has no fix, so use your earlier moves and the picture of the starting position.'
        distance = metres(now, start)
        text = (f'Starting position (GPS, approximate: can be off by several metres): {start[0]:.6f}, {start[1]:.6f}; '
                f'by GPS you are about {distance:.1f} m from it')
        heading = (telemetry or {}).get('heading_deg')
        if distance >= 1.0 and isinstance(heading, (int, float)) and math.isfinite(heading):
            relative = (bearing_deg(now, start) - heading + 540) % 360 - 180
            side = 'straight ahead' if abs(relative) < 10 else f'{abs(relative):.0f}° to your {"right" if relative > 0 else "left"}'
            text += f', at compass bearing {bearing_deg(now, start):.0f}°, {side}'
        return text + '. Use this only as a hint next to the pictures and your earlier moves.'

    def _stall_line(self):
        recent = self.history[-STALL_STEPS:]
        if len(recent) < STALL_STEPS or any(item['tool'] != 'drive' or abs(item.get('forward', 0)) < 0.05
                                            for item in recent):
            return None
        if all('view_change' in item for item in recent):
            if max(item['view_change'] for item in recent) >= VIEW_BARELY:
                return None
            return (f'Warning: the camera view barely changed in your last {STALL_STEPS} moves although you drove: the '
                    'rover is probably stuck or slipping. Try another way: more speed, a different angle, reverse, or '
                    'go around, instead of repeating the move.')
        if any('moved_m' not in item for item in recent):
            return None
        moved = sum(item['moved_m'] for item in recent)
        if moved >= STALL_M:
            return None
        return (f'Warning: your last {STALL_STEPS} moves covered only {moved:.1f} m by GPS (approximate) although you drove: '
                'the rover may be stuck or slipping. Check the pictures; if they barely changed, try another way (rotate, '
                'reverse, go around) instead of repeating the move.')

    def step_text(self, telemetry, pictures, feedback=''):
        elapsed = self.clock() - self.started
        lines = [*self._instruction_lines(), '',
                 f'Step {self.step} of at most {self.max_steps}; {elapsed:.0f} s used of {self.max_run_s:.0f} s.',
                 f'Rover now: {describe_rover(telemetry)}']
        start = self._start_line(telemetry)
        if start:
            lines.append(start)
        older, recent = self.history[:-HISTORY_STEPS], self.history[-HISTORY_STEPS:]
        if older:
            lines += ['', f'Your earlier moves since the start ({len(older)}, oldest first, one line each):']
            lines += [self._compact_line(item) for item in older]
        if recent:
            lines += ['', 'Your most recent steps (oldest first), with your notes and what each move did:']
            lines += [self._history_line(item) for item in recent]
            lines.append(self._totals_line(telemetry))
        else:
            lines += ['', 'This is the first step: the rover has not moved yet.']
        stall = self._stall_line()
        if stall:
            lines += ['', stall]
        lines.append('')
        for picture in pictures:
            if picture.title:
                lines.append(f'Attached: the {picture.label}, for reference.')
                continue
            stale = f' It is {picture.age_s:.1f} s old: the video may be lagging.' if picture.age_s > STALE_FRAME_S else ''
            lines.append(f'Attached: {picture.label} picture, taken after the rover stopped.{stale}')
        if feedback:
            lines += ['', feedback]
        lines += ['', 'Reply with exactly one tool call.']
        return '\n'.join(lines)

    @staticmethod
    def _compact_line(item):
        if item['tool'] == 'drive':
            return f"{item['step']}. drive forward {item['forward']:+.2f}, turn {item['turn']:+.2f}, {item['seconds']:.1f} s"
        if item['tool'] == 'look':
            return f"{item['step']}. look {item['camera']}"
        if item['tool'] == 'done' and 'stage' in item:
            return f"{item['step']}. done with stage {item['stage']}"
        return f"{item['step']}. {item['tool']}"

    def _totals_line(self, telemetry):
        """Everything driven since the start, so the model can tell how far and which way it has come."""
        drives = [item for item in self.history if item['tool'] == 'drive']
        forward = sum(item['seconds'] for item in drives if item['forward'] > 0.05)
        reverse = sum(item['seconds'] for item in drives if item['forward'] < -0.05)
        rotate = [item for item in drives if abs(item['forward']) <= 0.05 and abs(item['turn']) > 0.05]
        left = sum(item['seconds'] for item in drives if item['turn'] > 0.05)
        right = sum(item['seconds'] for item in drives if item['turn'] < -0.05)
        text = (f'Totals since the start: {len(drives)} drives; {forward:.1f} s forward, {reverse:.1f} s in reverse, '
                f'{len(rotate)} rotations in place; turning left for {left:.1f} s and right for {right:.1f} s')
        try:
            change = (float(telemetry['heading_deg']) - float(self.start_telemetry['heading_deg']) + 180) % 360 - 180
            text += f'; the compass now differs from the start by {change:+.0f}° (approximate)'
        except (KeyError, TypeError, ValueError):
            pass
        return text + '.'

    @staticmethod
    def _history_line(item):
        note = f' You noted: "{item["note"]}"' if item.get('note') else ''
        if item['tool'] == 'drive':
            effect = []
            if 'view_change' in item:
                change = item['view_change']
                effect.append('the camera view barely changed (the rover probably did not move)' if change < VIEW_BARELY
                              else 'the camera view changed a little' if change < VIEW_LITTLE
                              else 'the camera view changed a lot')
            if 'moved_m' in item:
                effect.append(f"GPS moved about {item['moved_m']:g} m")
            if 'turned_deg' in item:
                effect.append(f"compass changed {item['turned_deg']:+d}°")
            result = ('; '.join(effect) + ' (GPS and compass approximate)' if effect
                      else 'no change measured; compare the pictures') + '.'
            pivot = (' Turning in place: the rover may have drifted backward.'
                     if abs(item['forward']) < 0.05 and abs(item['turn']) > 0.05 else '')
            return (f"{item['step']}. drive forward {item['forward']:+.2f}, turn {item['turn']:+.2f} for "
                    f"{item['seconds']:.1f} s.{note} Result: {result}{pivot}")
        if item['tool'] == 'look':
            wait = f", waited {item['wait_seconds']:g} s" if item.get('wait_seconds') else ''
            return f"{item['step']}. look {item['camera']}{wait}.{note}"
        if item['tool'] == 'done' and 'stage' in item:
            return f"{item['step']}. done with stage {item['stage']}.{note}"
        return f"{item['step']}. {item['tool']}.{note}"

    # --- what the page shows ---------------------------------------------------
    def snapshot(self):
        with self.lock:
            return {'id': self.harness.spec.id, 'provider': self.harness.provider, 'label': self.harness.label,
                    'model': self.harness.model,
                    'instruction': self.instruction, 'instructions': list(self.instructions),
                    'stages': [dict(stage) for stage in self.stages], 'stage': min(self.stage, len(self.stages) - 1),
                    'success': self.success, 'max_run_s': self.max_run_s,
                    'status': self.status, 'detail': self.detail,
                    'outcome': self.outcome, 'note': self.note, 'step': self.step, 'max_steps': self.max_steps,
                    'elapsed_s': round((self.ended or self.clock()) - self.started, 1), 'running': self.running(),
                    'usage': dict(self.usage), 'picture_seq': self.picture_seq, 'log': list(self.log)[-60:]}

    def picture_jpeg(self):
        with self.lock:
            return self.picture


class _Stop(Exception):
    pass


def parse_arguments(raw):
    """Tool arguments from a JSON string (OpenAI) or a dict (Anthropic); anything else is passed on for validate."""
    if isinstance(raw, str):
        try:
            return json.loads(raw or '{}')
        except json.JSONDecodeError:
            return None
    return raw
