"""The real Earth Rover link: a FrodoBots ride plus the rover's Agora channels.

``transport: browser`` (default) embeds the Earth Rovers SDK's browser page for
video, commands and telemetry; ``transport: native`` uses the Agora Python SDK
for video plus REST commands (its RTM client cannot receive the rover's 1.x reports).
"""
from __future__ import annotations

import time

from ...navigation import FRONT_CAMERA
from .session import FrodobotsSession

STOP_BUDGET_S = 10.0
# ``end_ride`` queues a shadow write that clears the rover's channel. It lands a moment later and would knock the
# rover off a preview requested too early, so wait for it, then request the preview (another shadow write) and
# retry once if the rover does not show up on it.
PREVIEW_RESTORE_DELAY_S = 4.0
PREVIEW_RESTORE_ATTEMPTS = 2


class FrodobotsRoverLink:
    shared = False

    def __init__(self, settings, cameras, size):
        for key in ('sdk_token', 'bot_slug'):
            if not settings.get(key):
                raise ValueError(f'adapter_config.{key} is required for the FrodoBots link')
        if settings.get('telemetry', 'rtm') != 'rtm':
            raise ValueError("adapter_config.telemetry: only 'rtm' is valid for trials; 'shadow' is spike-only")
        self.transport = settings.get('transport', 'browser')
        if self.transport not in ('browser', 'native'):
            raise ValueError("adapter_config.transport must be 'browser' or 'native'")
        self.session = FrodobotsSession(settings['sdk_token'], settings['bot_slug'], settings.get('mission_slug') or '',
                                        api_url=settings.get('frodobots_api_url'))
        self.cameras = list(cameras)
        self.size = size
        self.first_frame_timeout = float(settings.get('first_frame_timeout_s', 15))
        # A mission-mode rover is only mission_ready within 15 m of its origin, so after a trial that ends far away
        # no new ride can start. Keeping the ride lets the operator drive it back (start_ride by the same user
        # rejoins it) and end it at the start.
        self.keep_ride = bool(settings.get('keep_ride_after_trial', False))
        self.chrome_executable = settings.get('chrome_executable_path')
        self.codec = settings.get('codec', 'vp8')
        self.credentials = None
        self.video = None
        self.telemetry = None
        self.sender = None
        self.browser = None
        self.lamp = 0
        self.started = False

    @property
    def mission_slug(self):
        return self.session.mission_slug or None

    @property
    def riding(self):
        """A ride is open: on a mission, or a prompt ride (RoboColosseum fields, no mission)."""
        return bool(getattr(self.session, 'riding', self.session.mission_slug))

    @property
    def ride_id(self):
        """The FrodoBots ride id, from the ride's channel name (``ride_<id>``); None on the preview."""
        channel = getattr(self.credentials, 'channel', '') or ''
        return channel[len('ride_'):] if self.riding and channel.startswith('ride_') and channel[5:].isdigit() else None

    def spectator(self):
        """Viewer credentials for the current channel (the operator page plays the cameras itself)."""
        return self.credentials.spectator() if self.started and self.credentials is not None else None

    def set_lamp(self, on):
        """Headlamp bit carried by every command from now on; it survives ride switches."""
        self.lamp = 1 if on else 0
        for component in (self.browser, self.sender):
            if component is not None:
                component.lamp = self.lamp

    def _open(self, mission_slug, robocolosseum=None):
        """(Re)join the backend session: a ride on ``mission_slug`` or a prompt ride (``robocolosseum``), or the
        token-only session when both are empty.

        A ride uses its own Agora channel, so switching tears the media down and joins again. The backend call
        comes first: a refused ride leaves the current connection as it was.
        """
        if robocolosseum:
            credentials = self.session.start_ride(mission_slug or '', robocolosseum)
        else:
            credentials = self.session.start_ride(mission_slug or '')
        self._teardown_media()
        self.credentials = credentials
        if self.transport == 'browser':
            from .browser import BrowserTransport
            if self.browser is None:
                self.browser = BrowserTransport(cameras=self.cameras, chrome_executable=self.chrome_executable, codec=self.codec)
            self.browser.lamp = self.lamp
            self.browser.open(self.credentials, first_frame_timeout=self.first_frame_timeout)
            deadline = time.monotonic() + self.first_frame_timeout
            while self.browser.telemetry.latest() is None and time.monotonic() < deadline:
                time.sleep(0.2)
            if self.browser.telemetry.latest() is None:
                raise RuntimeError('No rover telemetry received over RTM; is the rover online and reporting?')
            self.started = True
            return
        from .commands import RtmRestSender
        from .telemetry import RtmTelemetry
        from .video import AgoraVideo
        self.sender = RtmRestSender(self.credentials)
        self.sender.lamp = self.lamp
        self.video = AgoraVideo(self.credentials, self.cameras)
        self.video.start()
        self.telemetry = RtmTelemetry(self.credentials)
        self.telemetry.start()
        if not self.video.wait_for(FRONT_CAMERA, self.first_frame_timeout):
            raise RuntimeError(f'No front camera frame within {self.first_frame_timeout:.0f}s; '
                               'check that the rover is online and the mission is active')
        deadline = time.monotonic() + self.first_frame_timeout
        while self.telemetry.latest() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        if self.telemetry.latest() is None:
            raise RuntimeError('No rover telemetry received; the RTM receive path is not working for this ride')
        self.started = True

    def _teardown_media(self):
        if self.browser is not None:
            self.browser.close_page()
        for component in (self.telemetry, self.video):
            if component is not None:
                try:
                    component.close()
                except Exception as exc:
                    print(f'Earth Rover link cleanup failed ({type(exc).__name__})', flush=True)
        self.telemetry = self.video = None
        if self.sender is not None:
            self.sender.close()
            self.sender = None

    def start(self, mission_slug=None, robocolosseum=None):
        target = mission_slug or ''
        if robocolosseum:
            self._open(target, robocolosseum)  # a ride with RoboColosseum fields; a prompt ride without a mission
            return
        if self.started and (not target or target == (self.session.mission_slug or '')):
            return  # the preview connection, or already riding this mission
        self._open(target)

    def end_trial(self, on_ended=None):
        """Shared connection: confirmed stop, release the ride, return to the token-only preview.

        ``on_ended`` runs once end_ride has returned (the ride and its recording are closed), before the slower
        return to the preview.

        With ``keep_ride_after_trial`` the link stays on the ride: the page drives the rover back with its video,
        and the next trial on the same mission reuses the ride (``start`` returns early). Disconnect ends nothing.
        """
        confirmed = self.stop(confirm=True)
        if not confirmed:
            raise RuntimeError('Rover stop was not confirmed; the ride is still open. '
                               'Check the rover, then end the ride from the FrodoBots app.')
        if self.riding and self.keep_ride:
            print('Ride kept open (keep_ride_after_trial): drive the rover back from the page; '
                  'the next trial reuses the ride.', flush=True)
            return
        if self.riding:
            self.session.end_ride()
            if on_ended is not None:
                on_ended()
            self.started = False
            for attempt in range(1, PREVIEW_RESTORE_ATTEMPTS + 1):
                time.sleep(PREVIEW_RESTORE_DELAY_S)
                try:
                    self._open('')
                    return
                except Exception as exc:
                    print(f'Preview connection not restored (attempt {attempt}: {type(exc).__name__}: {str(exc)[:160]})', flush=True)
            print('Preview connection lost after the ride; Disconnect, then Connect again from the page.', flush=True)

    def latest_frames(self):
        if self.browser is not None and self.started:
            return self.browser.frames.latest()
        return self.video.latest() if self.video is not None else {}

    def latest_telemetry(self):
        if self.browser is not None and self.started:
            return self.browser.telemetry.latest()
        return self.telemetry.latest() if self.telemetry is not None else None

    def latest_report(self):
        """(the rover's whole last report, monotonic receive time): every field it sends, for recordings."""
        if self.browser is not None and self.started:
            return self.browser.telemetry.latest_report()
        return None

    def send(self, linear, angular):
        if self.browser is not None:
            self.browser.send(linear, angular)
        else:
            self.sender.send(linear, angular)

    def stop(self, confirm=True):
        if self.browser is not None:
            if not self.started:
                return True
            if not confirm:
                self.browser.send(0.0, 0.0)
                return True
            deadline = time.monotonic() + STOP_BUDGET_S
            while True:  # like the SDK watchdog: keep sending until the rover acknowledges
                if self.browser.send_confirmed(0.0, 0.0):
                    return True
                if time.monotonic() >= deadline:
                    return False
                time.sleep(1.0)
        return self.sender.stop(confirm) if self.sender is not None else True

    def health(self):
        return self.browser.health() if self.browser is not None else {}

    def diagnostics(self):
        """Stream health for the operator page: frame counts and ages, telemetry age, RTM stats, recent page errors."""
        now = time.monotonic()
        info = {'transport': self.transport, 'started': self.started, 'mission': self.mission_slug,
                'channel': self.credentials.channel if self.credentials is not None else None,
                'frames': {}, 'telemetry': None, 'rtm': {}, 'errors': []}
        try:
            frames = self.latest_frames()
            latest = self.latest_telemetry()
        except Exception as exc:
            info['error'] = f'{type(exc).__name__}: {exc}'[:200]
            return info
        frame_store = self.browser.frames if self.browser is not None else getattr(self.video, 'store', None)
        counts = frame_store.counts if frame_store is not None else {}
        for camera in self.cameras:
            received = frames.get(camera)
            info['frames'][camera] = {'count': counts.get(camera, 0),
                                      'age_s': None if received is None else round(now - received[1], 1)}
        telemetry_store = self.browser.telemetry if self.browser is not None else getattr(self.telemetry, 'store', None)
        if latest is not None:
            info['telemetry'] = {'count': getattr(telemetry_store, 'received', None), 'age_s': round(now - latest[1], 1)}
        if self.browser is not None:
            info['rtm'] = self.browser.health()
            info['errors'] = list(self.browser.errors)[-10:]
        return info

    def close(self):
        """Confirmed stop, drop the media sessions, then release the ride; keep the ride if the stop is unconfirmed."""
        confirmed = self.stop(confirm=True) if self.started else True
        self._teardown_media()
        try:
            if confirmed and self.credentials is not None and self.keep_ride:
                print('Ride kept open (keep_ride_after_trial): drive the rover back, then end the ride.', flush=True)
            elif confirmed and self.credentials is not None:
                self.session.end_ride()
        finally:
            if self.browser is not None:
                try:
                    self.browser.shutdown()
                except Exception as exc:
                    print(f'Earth Rover browser shutdown failed ({type(exc).__name__})', flush=True)
                self.browser = None
            self.session.close()
            self.started = False
        if not confirmed:
            raise RuntimeError('Rover stop was not confirmed; the ride is still open. '
                               'Check the rover, then end the ride from the FrodoBots app.')
