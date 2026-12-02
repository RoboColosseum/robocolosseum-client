"""One rover run as a one-episode LeRobot v3.0 dataset, in the Router's run dataset layout.

The content follows the RoboColosseum Earth Rover datasets (for example earth-rover-mini-plus-wuhan-level-1), which
use LeRobot's own ``earthrover_mini_plus`` schema at 10 Hz:

- ``action``: the command the model held, ``[linear_velocity, angular_velocity]`` in [-1, 1];
- ``observation.state``: LeRobot's 22-value Earth Rover state, from the rover's own reports (fields a report lacks
  are 0, as LeRobot writes them);
- ``extra.*``: GPS in float64, its quality, the position and the goal in metres, camera validity, capture time,
  robot index and the age of the command behind each action. A run has no navigation goal, so ``extra.goal_gps``
  is where the run ended (its final GPS fix).

The Router's run dataset route fixes the file layout, the robot type (``earth_rover_mini_plus``) and the video keys
(``observation.images.front_image`` / ``rear_image``); ``meta/colosseum.json`` records how they map to the published
dataset (``observation.images.front`` / ``rear``, ``earthrover_mini_plus``).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .lerobot_export import _json, _stats
from .navigation import ROVER_TYPE

SCHEMA = 'earthrover_mini_plus'
STATE_NAMES = ('speed', 'battery_level', 'orientation', 'gps_latitude', 'gps_longitude', 'gps_signal', 'signal_level',
               'vibration', 'lamp', 'accelerometer_x', 'accelerometer_y', 'accelerometer_z', 'gyroscope_x',
               'gyroscope_y', 'gyroscope_z', 'magnetometer_filtered_x', 'magnetometer_filtered_y',
               'magnetometer_filtered_z', 'wheel_rpm_0', 'wheel_rpm_1', 'wheel_rpm_2', 'wheel_rpm_3')
ACTION_NAMES = ('linear_velocity', 'angular_velocity')
VIDEO_KEYS = {'front_image': 'front', 'rear_image': 'rear'}  # Router camera → published dataset camera
EARTH_RADIUS_M = 6371000.0


def _number(value):
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _sample(report, key, count):
    """The first ``count`` values of a series' newest sample (a raw report holds a list of samples, a recorded
    one only the newest)."""
    values = (report or {}).get(key)
    if isinstance(values, (list, tuple)) and values and isinstance(values[-1], (list, tuple)):
        values = values[-1]
    values = list(values)[:count] if isinstance(values, (list, tuple)) else []
    return [_number(value) for value in values] + [0.0] * (count - len(values))


def state_vector(report):
    """LeRobot's 22 Earth Rover state values from one rover report (missing fields are 0)."""
    r = report or {}
    return ([_number(r.get('speed')), _number(r.get('battery')), _number(r.get('orientation')),
             _number(r.get('latitude')), _number(r.get('longitude')), _number(r.get('gps_signal')),
             _number(r.get('signal_level')), _number(r.get('vibration')), _number(r.get('lamp'))]
            + _sample(r, 'accels', 3) + _sample(r, 'gyros', 3) + _sample(r, 'mags', 3) + _sample(r, 'rpms', 4))


def _fix(report):
    """(latitude, longitude, altitude) when the report holds a real GPS fix, else None."""
    if not report:
        return None
    lat, lon = report.get('latitude'), report.get('longitude')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lat, lon)):
        return None
    if lat == 0 and lon == 0:
        return None
    return float(lat), float(lon), _number(report.get('altitude'))


def metres(origin, point):
    """East and north metres of ``point`` from ``origin`` (latitude, longitude), equirectangular."""
    lat0 = math.radians(origin[0])
    east = math.radians(point[1] - origin[1]) * math.cos(lat0) * EARTH_RADIUS_M
    north = math.radians(point[0] - origin[0]) * EARTH_RADIUS_M
    return east, north


def frame_rows(recording):
    """Per-frame values: action, state and the extra columns, computed from the recorder's rows."""
    rows = recording['rows']
    if not rows:
        raise ValueError('The run recorded no frames')
    fixes = [_fix(row['report']) for row in rows]
    known = [fix for fix in fixes if fix is not None]
    start = known[0] if known else None
    goal = known[-1] if known else None  # no navigation goal: the run's final position stands in for it
    started = recording['started_at'] or rows[0]['t']
    columns = {key: [] for key in ('action', 'observation.state', 'extra.gps', 'extra.gps_quality', 'extra.goal_gps',
                                   'extra.position_m', 'extra.goal_m', 'extra.camera_valid', 'extra.capture_time_ms',
                                   'extra.bot_index', 'extra.control_age_s')}
    last_fix, fix_since = None, None
    for row, fix in zip(rows, fixes):
        t = row['t']
        command = row['command']
        columns['action'].append([command[0], command[1]] if command else [0.0, 0.0])
        columns['extra.control_age_s'].append(max(0.0, t - command[2]) if command else max(0.0, t - started))
        columns['observation.state'].append(state_vector(row['report']))
        if fix is not None and fix[:2] != (last_fix or (None, None))[:2]:
            last_fix, fix_since = fix, row['report_t'] or t
        current = last_fix
        columns['extra.gps'].append(list(current) if current else [0.0, 0.0, 0.0])
        columns['extra.gps_quality'].append([0.0, 0.0, max(0.0, t - fix_since) if fix_since else 0.0])
        columns['extra.goal_gps'].append(list(goal[:2]) if goal else [0.0, 0.0])
        columns['extra.position_m'].append(list(metres(start, current)) if start and current else [0.0, 0.0])
        columns['extra.goal_m'].append(list(metres(start, goal)) if start and goal else [0.0, 0.0])
        cameras = row['cameras']
        columns['extra.camera_valid'].append([float(cameras.get(name, {}).get('valid', False)) for name in VIDEO_KEYS])
        received = cameras.get('front_image', {}).get('received')
        columns['extra.capture_time_ms'].append(int(round((received if received else t) * 1000)))
        columns['extra.bot_index'].append(0)
    return columns, {'start_gps': list(start) if start else None, 'goal_gps': list(goal) if goal else None}


VECTOR_TYPES = {'action': (np.float32, ACTION_NAMES), 'observation.state': (np.float32, STATE_NAMES),
                'extra.gps': (np.float64, ('latitude', 'longitude', 'altitude')),
                'extra.gps_quality': (np.float32, ('fix_quality', 'hdop', 'fix_age_s')),
                'extra.goal_gps': (np.float64, ('goal_latitude', 'goal_longitude')),
                'extra.position_m': (np.float32, ('east_m', 'north_m')),
                'extra.goal_m': (np.float32, ('goal_east_m', 'goal_north_m')),
                'extra.camera_valid': (np.float32, ('front', 'rear'))}
SCALAR_TYPES = {'extra.capture_time_ms': np.int64, 'extra.bot_index': np.int64, 'extra.control_age_s': np.float32}


def _tasks_table(task):
    # LeRobot's tasks.parquet keeps the task text as the pandas index (as lerobot_export writes it).
    table = pa.table({'task_index': pa.array([0], type=pa.int64()), '__index_level_0__': [task]})
    metadata = {'index_columns': ['__index_level_0__'], 'column_indexes': [], 'columns': [
        {'name': 'task_index', 'field_name': 'task_index', 'pandas_type': 'int64', 'numpy_type': 'int64', 'metadata': None},
        {'name': None, 'field_name': '__index_level_0__', 'pandas_type': 'unicode', 'numpy_type': 'object', 'metadata': None}],
        'creator': {'library': 'pyarrow', 'version': pa.__version__}, 'pandas_version': '2.2.3'}
    return table.replace_schema_metadata({b'pandas': json.dumps(metadata).encode()})


def build(recording, destination, *, task, context):
    """Write the run's LeRobot dataset to ``destination`` (replaced if present); returns its path.

    ``context`` must hold ``run_id`` and ``assignment_id`` (the Router checks them) and may hold anything else worth
    keeping with the run (the side, the model, the FrodoBots ride)."""
    destination = Path(destination)
    fps = int(recording['fps'])
    width, height = recording['size']
    columns, positions = frame_rows(recording)
    count = len(recording['rows'])
    if set(recording['videos']) != set(VIDEO_KEYS):
        raise ValueError('The run needs both camera recordings')
    staging = destination.with_name(destination.name + '.partial')
    if staging.exists():
        shutil.rmtree(staging)
    (staging / 'meta').mkdir(parents=True)
    features, table, stats = {}, {}, {}
    for key, (dtype, names) in VECTOR_TYPES.items():
        array = np.asarray(columns[key], dtype=dtype)
        features[key] = {'dtype': str(array.dtype), 'shape': [array.shape[1]], 'names': list(names)}
        table[key] = pa.array(array.tolist(), type=pa.list_(pa.from_numpy_dtype(array.dtype), array.shape[1]))
        stats[key] = _stats(array)
    scalars = {'timestamp': np.arange(count, dtype=np.float32) / fps, 'frame_index': np.arange(count, dtype=np.int64),
               'episode_index': np.zeros(count, dtype=np.int64), 'index': np.arange(count, dtype=np.int64),
               'task_index': np.zeros(count, dtype=np.int64),
               **{key: np.asarray(columns[key], dtype=dtype) for key, dtype in SCALAR_TYPES.items()}}
    for key, values in scalars.items():
        features[key] = {'dtype': str(values.dtype), 'shape': [1], 'names': None}
        table[key] = pa.array(values)
        stats[key] = _stats(values)
    data = staging / 'data/chunk-000/file-000.parquet'
    data.parent.mkdir(parents=True)
    pq.write_table(pa.table(table), data)
    pq.write_table(_tasks_table(task), staging / 'meta/tasks.parquet')
    episode = {'episode_index': 0, 'tasks': [task], 'length': count, 'dataset_from_index': 0, 'dataset_to_index': count,
               'data/chunk_index': 0, 'data/file_index': 0, 'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0}
    for camera in VIDEO_KEYS:
        key = f'observation.images.{camera}'
        target = staging / f'videos/{key}/chunk-000/file-000.mp4'
        target.parent.mkdir(parents=True)
        shutil.copyfile(recording['videos'][camera], target)
        features[key] = {'dtype': 'video', 'shape': [height, width, 3], 'names': ['height', 'width', 'channels'],
                         'info': {'video.height': height, 'video.width': width, 'video.codec': 'h264',
                                  'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False, 'video.fps': fps,
                                  'video.channels': 3, 'has_audio': False}}
        stats[key] = recording['stats'][camera]
        episode.update({f'videos/{key}/chunk_index': 0, f'videos/{key}/file_index': 0,
                        f'videos/{key}/from_timestamp': 0.0, f'videos/{key}/to_timestamp': count / fps})
    for key, values in stats.items():
        episode.update({f'stats/{key}/{name}': value for name, value in values.items()})
    episodes = staging / 'meta/episodes/chunk-000/file-000.parquet'
    episodes.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([episode]), episodes)
    _json(staging / 'meta/stats.json', stats)
    _json(staging / 'meta/info.json', {
        'codebase_version': 'v3.0', 'robot_type': ROVER_TYPE, 'total_episodes': 1, 'total_frames': count,
        'total_tasks': 1, 'fps': fps, 'chunks_size': 1000, 'data_files_size_in_mb': 100,
        'video_files_size_in_mb': 500, 'splits': {'train': '0:1'},
        'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4', 'features': features})
    files = {str(path.relative_to(staging)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(staging.rglob('*')) if path.is_file()}
    _json(staging / 'meta/colosseum.json', {
        **context, 'robot_type': ROVER_TYPE, 'task': task, 'fps': fps, 'cameras': list(VIDEO_KEYS),
        'schema': SCHEMA, 'published_names': {'robot_type': SCHEMA, **{
            f'observation.images.{camera}': f'observation.images.{name}' for camera, name in VIDEO_KEYS.items()}},
        'timestamp_semantics': 'frame_index / 10 Hz recording clock',
        'capture_timestamp_semantics': 'extra.capture_time_ms: when the client received the front frame (UTC ms)',
        'action_semantics': 'the command the model held at the frame, normalized [-1, 1]; +angular turns left',
        'state_source': 'the rover\'s live reports (RTM); fields a report lacks are 0',
        'goal_semantics': 'no navigation goal: extra.goal_gps is the run\'s final GPS fix', **positions,
        'recording': {key: recording.get(key) for key in ('started_at', 'ended_at', 'errors')}, 'files': files})
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    return destination
