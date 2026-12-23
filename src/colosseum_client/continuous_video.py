"""Bounded compressed source segments; capture clocks remain in frame JSONL."""
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np

STORAGE = 'continuous_video_v1'


class VideoWriter:
    """One encoder per camera with native segmentation; stalled pipes fail closed."""
    def __init__(self, folder, size, segment_frames=1800, timeout=30, *, input_size=None, pixel_format="rgb24", preset="ultrafast"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.size, self.segment_frames = tuple(size), segment_frames
        self.input_size = tuple(input_size or size)
        self.pixel_format = pixel_format
        self.preset = preset
        if pixel_format not in ("rgb24", "bgr24") or segment_frames < 1:
            raise ValueError("Invalid source encoder parameters")
        self.timeout, self.count = timeout, 0
        self.process = self.log = None
        self.closed = False
        self.expired = False
        self.active_since = None
        self.max_rotation_s = 0.
        self.max_pipe_write_s = 0.
        self.stop = threading.Event()
        self.guard = threading.Thread(target=self._watch, name='video-pipe-watchdog')
        self.guard.start()

    def _watch(self):
        while not self.stop.wait(.1):
            proc, started = self.process, self.active_since
            if proc is not None and started is not None and time.monotonic()-started > self.timeout:
                self.expired = True
                try:
                    proc.kill()
                except OSError:
                    pass

    def _finish(self):
        if self.process is None:
            return
        proc = self.process
        try:
            self.active_since = time.monotonic()
            proc.stdin.close()
            code = proc.wait(timeout=self.timeout)
            if code or self.expired:
                self.log.seek(0)
                raise RuntimeError('Source video encoder failed: '+self.log.read().decode(errors='replace')[-2000:])
            for segment in range((self.count+self.segment_frames-1)//self.segment_frames):
                pending = self.folder / ('segment-%06d.pending.mp4' % segment)
                final = self.folder / ('segment-%06d.mp4' % segment)
                if not pending.is_file() or final.exists():
                    raise ValueError('Missing source segment or existing destination')
                pending.replace(final)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            self.active_since = None
            self.process = None
            self.log.close()

    def start(self):
        """Start the encoder before subscribing a real camera callback."""
        if self.closed or self.expired:
            raise RuntimeError("Source video writer closed or timed out")
        if self.process is None:
            rotation_started = time.monotonic()
            if list(self.folder.glob('segment-*.mp4')):
                raise ValueError('Source video segment already exists')
            self.log = tempfile.TemporaryFile()
            try:
                self.process = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-n',
                    '-filter_threads', '1', '-f', 'rawvideo', '-pix_fmt', self.pixel_format,
                    '-s', '%dx%d' % self.input_size, '-r', '30', '-i', 'pipe:0',
                    '-vf', 'scale=%d:%d:flags=lanczos' % self.size,
                    '-an', '-c:v', 'libx264', '-preset', self.preset, '-threads', '1',
                    '-crf', '23', '-bf', '0', '-g', str(self.segment_frames),
                    '-keyint_min', str(self.segment_frames), '-sc_threshold', '0',
                    '-pix_fmt', 'yuv420p', '-f', 'segment', '-segment_time', str(self.segment_frames/30),
                    '-segment_time_delta', '0.000001', '-reset_timestamps', '1',
                    # Internal segments are not served while recording. faststart would
                    # reread/rewrite each segment and block this real-time input pipe.
                    '-segment_format', 'mp4',
                    str(self.folder/'segment-%06d.pending.mp4')],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
            except BaseException:
                self.log.close()
                raise
            self.max_rotation_s = max(self.max_rotation_s, time.monotonic()-rotation_started)

    def write(self, pixels):
        if self.closed or self.expired:
            raise RuntimeError('Source video writer closed or timed out')
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (self.input_size[1], self.input_size[0], 3):
            raise ValueError('Source video pixel shape/type changed')
        index = self.count % self.segment_frames
        self.start()
        self.active_since = time.monotonic()
        try:
            self.process.stdin.write(pixels.tobytes())
            self.process.stdin.flush()
        finally:
            self.max_pipe_write_s = max(self.max_pipe_write_s, time.monotonic()-self.active_since)
            self.active_since = None
        self.count += 1
        return dict(video_file='segment-%06d.mp4' % ((self.count-1)//self.segment_frames), video_frame_index=index)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._finish()
        finally:
            self.stop.set()
            self.guard.join(timeout=2)


def source_path(folder, name):
    path = Path(folder) / name
    if Path(name).name != name or not name.startswith('segment-') or not name.endswith('.mp4'):
        raise ValueError('Unsafe source video name')
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or unsafe source video')
    return path


def validate_segments(folder, records):
    groups = {}
    previous = None
    for row in records:
        name = row['video_file']
        if name != previous and name in groups:
            raise ValueError('Reordered source video segments')
        indices = groups.setdefault(name, [])
        if row['video_frame_index'] != len(indices):
            raise ValueError('Noncontiguous source video indices')
        indices.append(row)
        previous = name
    for name, entries in groups.items():
        result = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-count_frames', '-show_entries', 'stream=width,height,nb_read_frames', '-of', 'json',
            str(source_path(folder, name))]))['streams']
        if len(result) != 1 or int(result[0]['nb_read_frames']) != len(entries):
            raise ValueError('Source video frame count mismatch')
        size = [result[0]['width'], result[0]['height']]
        if any(row['size'] != size for row in entries):
            raise ValueError('Source video dimensions mismatch')


def decode_frames(folder, records):
    """Sequential bounded decoding; callers must close this generator on failure."""
    proc = None
    current = None
    try:
        for row in records:
            name = row['video_file']
            if name != current:
                if proc is not None:
                    if proc.stdout.read(1) or proc.wait(timeout=30):
                        raise ValueError('Source video has excess frames or decode failure')
                    proc.stdout.close()
                proc = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-xerror',
                    '-i', str(source_path(folder, name)), '-map', '0:v:0', '-vsync', '0',
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                current = name
            width, height = row['size']
            data = proc.stdout.read(width*height*3)
            if len(data) != width*height*3:
                raise ValueError('Truncated source video')
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        if proc is not None and (proc.stdout.read(1) or proc.wait(timeout=30)):
            raise ValueError('Source video has excess frames or decode failure')
    finally:
        if proc is not None:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


def encode_training(folder, records, selected, destination):
    """Decode each source once; reuse causal selections and compute exact histograms."""
    if not selected or any(b < a for a, b in zip(selected, selected[1:])):
        raise ValueError('Invalid training frame selection')
    width, height = records[0]['size']
    hist = np.zeros((3, 256), dtype=np.int64)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reuse the guarded encoder with a single segment, then move its finalized output.
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        writer = VideoWriter(work, (width, height), segment_frames=len(selected)+1, preset='fast')
        frames = decode_frames(folder, records)
        index = 0
        try:
            for source_index, pixels in enumerate(frames):
                repeats = 0
                while index < len(selected) and selected[index] == source_index:
                    writer.write(pixels)
                    index += 1
                    repeats += 1
                if repeats:
                    for channel in range(3):
                        hist[channel] += repeats*np.bincount(pixels[..., channel].ravel(), minlength=256)
            if index != len(selected):
                raise ValueError('Missing selected training frame')
        finally:
            frames.close()
            writer.close()
        (Path(work)/'segment-000000.mp4').replace(destination)
    levels = np.arange(256)/255
    total = hist.sum(axis=1)
    mean = (hist*levels).sum(axis=1)/total
    std = np.sqrt(np.maximum((hist*levels**2).sum(axis=1)/total-mean**2, 0))
    stats = {k: np.asarray(v).reshape(3, 1, 1).tolist() for k, v in dict(
        mean=mean, std=std, min=[levels[np.flatnonzero(h)[0]] for h in hist],
        max=[levels[np.flatnonzero(h)[-1]] for h in hist]).items()}
    stats['count'] = [len(selected)]
    return dict(stats=stats, width=width, height=height)


def preview_video(run, camera, destination):
    """Preview uses the continuous source track, never per-action snapshots."""
    from .franka_continuous import CAMERAS
    from .franka_roboeval_shared import encode_timestamped_video
    import os
    run, destination = Path(run), Path(destination)
    if camera not in CAMERAS:
        raise ValueError('Unknown preview camera')
    destination.parent.mkdir(parents=True, exist_ok=True)
    delivered = run/'lerobot/videos'/('observation.images.'+camera)/'chunk-000/file-000.mp4'
    if delivered.is_file():
        pending = destination.with_suffix('.pending.mp4')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(delivered),
                        '-map','0:v:1','-c','copy',str(pending)],check=True)
        pending.replace(destination)
        return destination
    root = run/'roboeval'
    status = json.loads((root/'recording.json').read_text())
    if not status.get('complete'):
        return None
    setup = json.loads((root/'setup.json').read_text())
    wrist = camera == setup['wrist_camera']
    parent = root/'arms'/setup['arm_id'] if wrist else root/'shared/cameras'
    name = 'wrist' if wrist else camera
    records = [json.loads(line) for line in (parent/(name+'.jsonl')).read_text().splitlines() if line.strip()]
    folder = parent/(name+'_frames')
    validate_segments(folder, records)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        names = list(dict.fromkeys(r['video_file'] for r in records))
        for i, name in enumerate(names):
            os.link(source_path(folder, name), work/('%06d.mp4' % i))
        listing = work/'segments.txt'
        listing.write_text(''.join("file '%06d.mp4'\n" % i for i in range(len(names))), encoding='ascii')
        encode_timestamped_video(work, destination, [r['captured_ns']/1e9 for r in records],
                                 input_video=listing.resolve())
    return destination
