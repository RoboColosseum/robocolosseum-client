"""Transport contract for the Earth Rover Mini+ and an in-memory simulator for tests and dry runs."""
from __future__ import annotations

import math
import threading
import time
from typing import Protocol

import numpy as np

from ...navigation import FRONT_CAMERA, NAV_STATE_NAMES, ROVER_CAMERAS


class RoverLink(Protocol):
    """What the adapter needs from a rover connection.

    ``latest_frames`` and ``latest_telemetry`` are lock-protected snapshots and
    may be called from any thread. ``send`` and ``stop`` are called only from the
    adapter's command sender thread, or after that thread has been joined.
    ``start`` and ``close`` run on the robot worker thread.
    """

    def start(self, mission_slug: str | None = None, robocolosseum: dict | None = None) -> None:
        """Connect to the rover; with a mission (or RoboColosseum fields) the session is a recorded ride."""

    def latest_frames(self) -> dict[str, tuple[np.ndarray, float]]:
        """Camera name → (RGB uint8 HxWx3, monotonic time the frame was received)."""

    def latest_telemetry(self) -> tuple[dict[str, float], float] | None:
        """(values keyed by NAV_STATE_NAMES, monotonic receive time), or None before the first report."""

    def send(self, linear: float, angular: float) -> None: ...

    def stop(self, confirm: bool = True) -> bool:
        """Send a stop; with ``confirm`` return True only once the rover acknowledged it."""

    def close(self) -> None: ...


class SimulatedRoverLink:
    """Dead-reckoning rover: synthetic frames, telemetry integrated from the commands it receives."""
    shared = False

    def __init__(self, cameras=(FRONT_CAMERA,), size=(512, 288), *, start=(37.0, -122.0),
                 stale=False, stop_ok=True, telemetry=True, requires_mission=False):
        self.cameras = [camera for camera in cameras if camera in ROVER_CAMERAS]
        self.width, self.height = size
        self.stale = stale
        self.stop_ok = stop_ok
        self.telemetry_enabled = telemetry
        self.state = {name: 0.0 for name in NAV_STATE_NAMES}
        self.state.update(latitude=float(start[0]), longitude=float(start[1]), battery=100.0)
        self.sent = []  # (linear, angular, sending thread, monotonic time)
        self.stops = 0
        self.lamp = 0
        self.started = False
        self.closed = False
        self.mission_slug = None
        self.robocolosseum = None
        self.riding = False
        self.ride_id = None
        self.rides = 0
        self.requires_mission = requires_mission  # behave like a backend that refuses prompt rides
        self._lock = threading.Lock()
        self._updated = time.monotonic()
        self._frame = 0

    def start(self, mission_slug=None, robocolosseum=None):
        if self.started and not mission_slug and not robocolosseum:
            return  # the preview connection serves a trial without a mission
        if robocolosseum and not mission_slug and self.requires_mission:
            from .session import MissionRequired
            raise MissionRequired('/sdk/start_ride', 404, 'Mission not found')
        self.started = True
        self.mission_slug = mission_slug
        self.robocolosseum = dict(robocolosseum) if robocolosseum else None
        self.riding = bool(mission_slug or robocolosseum)
        if self.riding:
            self.rides += 1
            self.ride_id = str(1000 + self.rides)
        self._updated = time.monotonic()

    def set_lamp(self, on):
        self.lamp = 1 if on else 0

    def end_trial(self, on_ended=None):
        """Shared connection: stop, leave the mission, keep the preview open."""
        confirmed = self.stop(confirm=True)
        riding = self.riding
        self.mission_slug = None
        self.riding = False
        self.ride_id = None
        if riding and on_ended is not None:
            on_ended()
        if not confirmed:
            raise RuntimeError('Rover stop was not confirmed')

    def _integrate(self, linear, angular):
        now = time.monotonic()
        elapsed = max(0.0, now - self._updated)
        self._updated = now
        # Compass heading (clockwise from north); +angular turns left, like the rover.
        heading = (self.state['heading_deg'] - angular * elapsed * 90.0) % 360.0
        radians = math.radians(heading)
        self.state['latitude'] += linear * elapsed * 1e-5 * math.cos(radians)
        self.state['longitude'] += linear * elapsed * 1e-5 * math.sin(radians)
        self.state.update(heading_deg=heading, speed=linear * 1.1)
        for index in range(1, 5):
            self.state[f'rpm_{index}'] = linear * 100.0

    def _stamp(self):
        return time.monotonic() - (10.0 if self.stale else 0.0)

    def latest_frames(self):
        if not self.started:
            return {}
        with self._lock:
            self._frame += 1
            frames = {}
            for camera in self.cameras:
                image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                image[:] = (96, 140, 72) if camera == FRONT_CAMERA else (72, 96, 140)
                image[:, self._frame % self.width, :] = 255
                frames[camera] = (image, self._stamp())
            return frames

    def latest_telemetry(self):
        if not self.telemetry_enabled or not self.started:
            return None
        with self._lock:
            return dict(self.state), self._stamp()

    def latest_report(self):
        """A report shaped like the rover's own (the SDK's /data fields), from the simulated state."""
        if not self.telemetry_enabled or not self.started:
            return None
        with self._lock:
            state, now = dict(self.state), time.time()
            report = {'latitude': state['latitude'], 'longitude': state['longitude'], 'orientation': state['heading_deg'],
                      'speed': state['speed'], 'battery': state['battery'], 'gps_signal': 30.0, 'signal_level': 5,
                      'vibration': 0.0, 'lamp': self.lamp, 'timestamp': now,
                      'accels': [[0.0, 0.0, 1.0, now]], 'gyros': [[0.0, 0.0, 0.0, now]], 'mags': [[30.0, 0.0, -20.0, now]],
                      'rpms': [[state[f'rpm_{i}'] for i in range(1, 5)] + [now]]}
        return report, self._stamp()

    def send(self, linear, angular):
        with self._lock:
            self.sent.append((float(linear), float(angular), threading.get_ident(), time.monotonic()))
            self._integrate(float(linear), float(angular))

    def stop(self, confirm=True):
        with self._lock:
            self.stops += 1
            self.sent.append((0.0, 0.0, threading.get_ident(), time.monotonic()))
            self._integrate(0.0, 0.0)
        return self.stop_ok if confirm else True

    def diagnostics(self):
        started = self.started
        with self._lock:
            frame, sent = self._frame, len(self.sent)
        age = 10.0 if self.stale else 0.0
        return {'transport': 'simulated', 'started': started, 'mission': getattr(self, 'mission_slug', None),
                'channel': 'simulated' if started else None,
                'frames': {camera: {'count': frame, 'age_s': age} for camera in self.cameras},
                'telemetry': {'count': frame, 'age_s': age} if started and self.telemetry_enabled else None,
                'rtm': {'ready': started, 'dispatched': sent, 'delivered': sent, 'failed': 0,
                        'publishers': [1000, 1001] if started else []},
                'errors': []}

    def close(self):
        self.closed = True
