"""Record one rover run: both cameras and the rover's state, aligned on a fixed 10 Hz clock.

Every tick the recorder takes each camera's newest frame, the rover's newest report and the command the model is
holding. Frames are scaled to 640x480 (LeRobot's Earth Rover frame size) and piped into one H.264 MP4 per camera, so
frame ``i`` of each video and row ``i`` of the record describe the same moment. A camera that has not delivered yet,
or whose stream stalled for more than two seconds, is written as a black frame and marked invalid for that row.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .navigation import FRONT_CAMERA, REAR_CAMERA

FPS = 10
FRAME_SIZE = (640, 480)
CAMERAS = {'front_image': FRONT_CAMERA, 'rear_image': REAR_CAMERA}  # video name → link camera name
STALE_FRAME_S = 2.0
REPORT_FIELDS = ('latitude', 'longitude', 'altitude', 'orientation', 'speed', 'battery', 'gps_signal', 'signal_level',
                 'vibration', 'lamp', 'timestamp')
REPORT_SERIES = ('accels', 'gyros', 'mags', 'rpms')  # lists of samples; the newest one is kept


def available():
    return shutil.which('ffmpeg') is not None


class CameraWriter:
    """Raw RGB frames of a fixed size in, an H.264 MP4 out."""

    def __init__(self, path, size, fps):
        self.path = Path(path)
        self.width, self.height = size
        self.frames = 0
        self.process = subprocess.Popen(
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
             '-s', f'{self.width}x{self.height}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
             '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self, timeout=120):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.returncode != 0:
            error = self.process.stderr.read().decode(errors='replace').strip() if self.process.stderr else ''
            raise RuntimeError(f'ffmpeg failed for {self.path.name}: {error[:200]}')


class PixelStats:
    """Per-channel min, max, mean and std of a video's pixels in [0, 1] (LeRobot's image stats), sampled sparsely."""

    def __init__(self, step=8):
        self.step = step
        self.total = np.zeros(3)
        self.squares = np.zeros(3)
        self.minimum = np.ones(3)
        self.maximum = np.zeros(3)
        self.count = 0

    def update(self, rgb):
        values = rgb[::self.step, ::self.step].reshape(-1, 3).astype(np.float64) / 255
        self.total += values.sum(axis=0)
        self.squares += np.square(values).sum(axis=0)
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))
        self.count += len(values)

    def result(self, frames):
        mean = self.total / max(self.count, 1)
        std = np.sqrt(np.maximum(self.squares / max(self.count, 1) - mean * mean, 0))
        stats = {name: value.reshape(3, 1, 1).tolist() for name, value in
                 (('min', self.minimum), ('max', self.maximum), ('mean', mean), ('std', std))}
        stats['count'] = [frames]
        return stats


def compact_report(report):
    """The fields of a rover report a recording keeps: scalars, and the newest sample of each series."""
    if not isinstance(report, dict):
        return None
    kept = {key: report.get(key) for key in REPORT_FIELDS if key in report}
    for key in REPORT_SERIES:
        series = report.get(key)
        if isinstance(series, list) and series and isinstance(series[-1], (list, tuple)):
            kept[key] = list(series[-1])
    return kept


class RunRecorder:
    """Sample ``frames()`` (camera → (RGB, monotonic receive time)), ``report()`` ((report dict, monotonic time) or
    None) and ``command()`` ((forward, turn, wall time) or None) every 1/fps s until ``stop()``."""

    def __init__(self, frames, report, command, folder, fps=FPS, size=FRAME_SIZE, cameras=None):
        self.frames, self.report, self.command = frames, report, command
        self.folder = Path(folder)
        self.fps, self.size = fps, size
        self.cameras = dict(cameras or CAMERAS)
        self.rows = []
        self.writers, self.stats = {}, {}
        self.errors = []
        self.started_at = self.ended_at = None
        self._black = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        for name in self.cameras:
            self.writers[name] = CameraWriter(self.folder / f'{name}.mp4', self.size, self.fps)
            self.stats[name] = PixelStats()
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._loop, name='colosseum-run-recorder', daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        period = 1.0 / self.fps
        tick = time.monotonic()
        while not self._stop.is_set():
            self.sample()
            tick += period
            delay = tick - time.monotonic()
            if delay < -period:  # fell behind: skip ahead instead of bursting frames
                tick, delay = time.monotonic(), 0
            self._stop.wait(max(0.0, delay))

    @staticmethod
    def _wall(monotonic_time, now_wall, now_mono):
        return now_wall - (now_mono - monotonic_time)

    def _scaled(self, rgb):
        if rgb.shape[1] == self.size[0] and rgb.shape[0] == self.size[1]:
            return rgb
        from PIL import Image
        return np.asarray(Image.fromarray(rgb).resize(self.size))

    def sample(self):
        """One row: each camera's frame (written to its video), the rover's report and the held command."""
        now_wall, now_mono = time.time(), time.monotonic()
        row = {'t': now_wall, 'cameras': {}, 'report': None, 'report_t': None, 'command': None}
        try:
            frames = self.frames() or {}
        except Exception as exc:
            frames = {}
            self._error(f'frames: {type(exc).__name__}: {exc}')
        for name, camera in self.cameras.items():
            item = frames.get(camera)
            valid = item is not None and now_mono - item[1] <= STALE_FRAME_S
            rgb = self._scaled(item[0]) if item is not None else self._black
            try:
                self.writers[name].write(rgb)
                self.stats[name].update(rgb)
            except Exception as exc:
                self._error(f'{name}: {type(exc).__name__}: {exc}')
            row['cameras'][name] = {'valid': bool(valid),
                                    'received': self._wall(item[1], now_wall, now_mono) if item is not None else None}
        try:
            latest = self.report()
            if latest is not None:
                row['report'] = compact_report(latest[0])
                row['report_t'] = self._wall(latest[1], now_wall, now_mono)
        except Exception as exc:
            self._error(f'report: {type(exc).__name__}: {exc}')
        try:
            command = self.command()
            if command is not None:
                row['command'] = [float(command[0]), float(command[1]), float(command[2])]
        except Exception as exc:
            self._error(f'command: {type(exc).__name__}: {exc}')
        self.rows.append(row)

    def _error(self, text):
        if len(self.errors) < 20:
            self.errors.append(text[:300])

    def stop(self):
        """Finish both videos; returns the recording (videos, rows, pixel stats, times, errors)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.ended_at = time.time()
        videos = {}
        for name, writer in self.writers.items():
            try:
                writer.close()
                videos[name] = str(writer.path)
            except Exception as exc:
                self._error(str(exc))
        frames = len(self.rows)
        mismatched = [name for name, writer in self.writers.items() if writer.frames != frames]
        if mismatched:
            self._error(f'frame count differs from the record for {", ".join(mismatched)}')
        return {'videos': videos, 'rows': self.rows, 'fps': self.fps, 'size': list(self.size),
                'stats': {name: stats.result(frames) for name, stats in self.stats.items()},
                'started_at': self.started_at, 'ended_at': self.ended_at, 'errors': list(self.errors)}
