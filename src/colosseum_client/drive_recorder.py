"""Record the rover's cameras during an AI drive, from the frames the link already decodes.

No waiting for the FrodoBots/Agora recording: each camera's newest frame is sampled at a fixed rate and piped
into ffmpeg (H.264 MP4). A fixed rate keeps the timing simple: frame ``i`` of a camera shows the rover at
``first_frame_at + i / fps`` (wall clock), so the video lines up with the drive commands and GPS track. When a
camera's stream stalls, its last frame repeats; ``unique_frames`` says how many frames were really new.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_FPS = 10


def available():
    return shutil.which('ffmpeg') is not None


class CameraWriter:
    """One camera's MP4: raw RGB frames in, H.264 out. The size is fixed by the first frame (even, for yuv420p)."""

    def __init__(self, path, width, height, fps):
        self.path = Path(path)
        self.width, self.height = width - width % 2, height - height % 2
        self.fps = fps
        self.frames = 0
        self.process = subprocess.Popen(
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
             '-s', f'{self.width}x{self.height}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
             '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, rgb):
        if rgb.shape[0] != self.height or rgb.shape[1] != self.width:
            from PIL import Image
            rgb = np.asarray(Image.fromarray(rgb).resize((self.width, self.height)))
        self.process.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self, timeout=60):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        error = self.process.stderr.read().decode(errors='replace').strip() if self.process.stderr else ''
        if self.process.returncode != 0:
            raise RuntimeError(f'ffmpeg failed for {self.path.name}: {error[:200]}')


class DriveRecorder:
    """Sample ``frames()`` (camera → (RGB array, receive time)) at ``fps`` and write ``<folder>/<name>.mp4``."""

    def __init__(self, frames, folder, cameras, fps=DEFAULT_FPS, clock=time.time):
        self.frames = frames
        self.folder = Path(folder)
        self.cameras = dict(cameras)  # file name → link camera name, e.g. {'front': 'front_image'}
        self.fps = fps
        self.clock = clock
        self.writers = {}
        self.first = {}  # file name → wall-clock time of its first frame
        self.unique = {}
        self.seen = {}  # file name → receive time of the last frame written
        self.errors = []
        self.started_at = None
        self.ended_at = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.started_at = self.clock()
        self._thread = threading.Thread(target=self._loop, name='colosseum-drive-recorder', daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        period = 1.0 / self.fps
        tick = time.monotonic()
        while not self._stop.is_set():
            self.sample()
            tick += period
            delay = tick - time.monotonic()
            if delay < -period:  # fell behind (a slow encoder or a busy machine): skip ahead, do not burst
                tick = time.monotonic()
                delay = 0
            self._stop.wait(max(0.0, delay))

    def sample(self):
        """Write one frame per camera that has delivered at least one; called fps times a second."""
        try:
            latest = self.frames() or {}
        except Exception as exc:
            self._error(f'frames: {type(exc).__name__}: {exc}')
            return
        for name, camera in self.cameras.items():
            if camera not in latest:
                continue
            rgb, received = latest[camera]
            try:
                writer = self.writers.get(name)
                if writer is None:
                    height, width = rgb.shape[:2]
                    writer = self.writers[name] = CameraWriter(self.folder / f'{name}.mp4', width, height, self.fps)
                    self.first[name] = self.clock()
                    self.unique[name] = 0
                if self.seen.get(name) != received:
                    self.unique[name] += 1
                    self.seen[name] = received
                writer.write(rgb)
            except Exception as exc:
                self._error(f'{name}: {type(exc).__name__}: {exc}')
                self.cameras.pop(name, None)  # stop feeding a broken writer; the other camera keeps recording

    def _error(self, text):
        if len(self.errors) < 20:
            self.errors.append(text[:300])

    def stop(self):
        """Finish every file; returns {name: {path, frames, unique_frames, width, height, fps, first_frame_at}}."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.ended_at = self.clock()
        videos = {}
        for name, writer in self.writers.items():
            try:
                writer.close()
            except Exception as exc:
                self._error(str(exc))
                continue
            if writer.frames and writer.path.is_file() and writer.path.stat().st_size > 0:
                videos[name] = {'path': str(writer.path), 'frames': writer.frames, 'unique_frames': self.unique.get(name, 0),
                                'width': writer.width, 'height': writer.height, 'fps': self.fps,
                                'first_frame_at': self.first.get(name)}
        return videos
