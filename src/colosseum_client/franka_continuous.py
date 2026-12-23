"""Device-free causal alignment. Reused targets are references, never sends.

All *_ns fields use one MiniPC monotonic clock. Hardware timestamps are
preserved in source records; they are not assumed to share this clock.
"""
from bisect import bisect_right
import math

VERSION = 1
PERIOD_NS = 10_000_000
IMAGE_MAX_AGE_NS = 200_000_000  # Same age limit as UVC snapshot(); receipt remains causal.
STATE_REFERENCE_AGE_NS = 20_000_000
CAMERAS = ('head_image', 'left_image', 'right_image')
ACTION_DIMENSIONS = {'joint_position': 8, 'joint_velocity': 8,
                     'cartesian_position': 7}
EXPECTED_ITEMS = tuple(['A%d' % i for i in range(1, 12)] +
                       ['B1', 'B2', 'B3', 'B5', 'B6'] +
                       ['C1', 'C2', 'C3', 'C4', 'C5', 'C8'])


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError('Invalid nonnegative integer: ' + name)
    return value


def _vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError('Invalid dimension: ' + name)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError('Nonfinite/non-numeric value: ' + name)
    return list(value)


def _stream(rows, time_key):
    if not rows:
        raise ValueError('Missing source stream: ' + time_key)
    times = [_integer(r[time_key], time_key) for r in rows]
    ids = [_integer(r['source_id'], 'source_id') for r in rows]
    if len(set(ids)) != len(ids) or any(b <= a for a, b in zip(ids, ids[1:])):
        raise ValueError('Repeated/reordered source IDs')
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError('Reordered source time')
    if len({r['clock_id'] for r in rows}) != 1:
        raise ValueError('Mixed source clocks')
    return times


def _select(rows, times, stamp):
    index = bisect_right(times, stamp) - 1
    if index < 0:
        raise ValueError('No causal source at grid time %d' % stamp)
    return rows[index], stamp - times[index]


def align(*, states, frames, executions, commands, policies, end_ns, action_space, clock_id, fps=100):
    """Return a complete grid or fail; never delete inconvenient grid points.

Executions require explicit success, send evidence, and a returned call.
Policy actions and final driver commands remain distinct. State records are
real RPC snapshots with per-component source identities, including repeated
hardware feedback; the receipt time is a conservative availability boundary.
"""
    if type(fps) is not int or fps not in (30, 100):
        raise ValueError('Alignment FPS must be 30 or 100')
    if action_space not in ACTION_DIMENSIONS:
        raise ValueError('Unsupported Franka action space')
    dim = ACTION_DIMENSIONS[action_space]
    end_ns = _integer(end_ns, 'end_ns')
    if not isinstance(clock_id, str) or not clock_id:
        raise ValueError('Missing clock identity')
    _stream(executions, 'event_ns')
    command_map = {c['source_id']: c for c in commands}
    policy_map = {p['source_id']: p for p in policies}
    if len(command_map) != len(commands) or len(policy_map) != len(policies):
        raise ValueError('Duplicate command/policy source IDs')
    targets = []
    for event in executions:
        result = event['result']
        if result not in ('succeeded', 'skipped', 'failed', 'unknown'):
            raise ValueError('Unknown execution result')
        if result != 'succeeded':
            if event.get('completed_ns') is not None:
                raise ValueError('Unsuccessful event claims successful completion')
            continue
        completed = _integer(event['completed_ns'], 'completed_ns')
        sent = _integer(event['send_started_ns'], 'send_started_ns')
        if sent > completed or completed > event['event_ns'] or event['event_ns'] > end_ns:
            raise ValueError('Execution times outside causal episode boundary')
        if event.get('sent') is not True or not event.get('command_ids'):
            raise ValueError('Successful target has no send evidence')
        if event['action_space'] != action_space:
            raise ValueError('Mixed action spaces in episode')
        _vector(event['policy_action'], dim, 'policy_action')
        if event.get('policy_source_id') is None:
            raise ValueError('Missing raw-policy association')
        policy = policy_map.get(event['policy_source_id'])
        if policy is None or not policy.get('native_outputs') or not policy.get('model_identity'):
            raise ValueError('Missing raw policy evidence')
        if policy['clock_id'] != clock_id or policy['received_ns'] > sent:
            raise ValueError('Noncausal policy association')
        policy_target = policy['targets'][event['chunk_index']]
        if _vector(policy_target, dim, 'native associated target') != event['policy_action']:
            raise ValueError('Execution target differs from associated policy target')
        for command_id in event['command_ids']:
            command = command_map.get(command_id)
            if command is None or command.get('execution_id') != event['source_id']:
                raise ValueError('Missing/mismatched command evidence')
            if command['clock_id'] != clock_id or command.get('result') != 'returned':
                raise ValueError('Command did not return successfully')
            if not sent <= command['send_started_ns'] <= command['returned_ns'] <= completed:
                raise ValueError('Invalid command evidence timeline')
            command_dim = ACTION_DIMENSIONS.get(command['action_space'])
            if command_dim is None:
                raise ValueError('Unknown submitted command space')
            _vector(command['command'], command_dim, 'submitted command')
        targets.append(event)
    if not targets:
        raise ValueError('No successfully executed policy target')
    action_times = _stream(targets, 'completed_ns')
    state_times = _stream(states, 'received_ns')
    if set(frames) != set(CAMERAS):
        raise ValueError('Exactly three Franka camera streams required')
    frame_times = {c: _stream(frames[c], 'received_ns') for c in CAMERAS}
    all_streams = [states, executions] + [frames[c] for c in CAMERAS]
    if any(r['clock_id'] != clock_id for stream in all_streams for r in stream):
        raise ValueError('Sources do not share episode monotonic clock')
    for state in states:
        if state.get('valid') is not True or not state.get('component_sources'):
            raise ValueError('Invalid/unattributed robot feedback')
        if _integer(state['sampled_ns'], 'sampled_ns') < state['received_ns']:
            raise ValueError('Feedback copied before receipt')
        _vector(state['joint_position_rad'], 7, 'joint_position_rad')
        if not math.isfinite(state['gripper_width_m']):
            raise ValueError('Invalid gripper width')
    for camera in CAMERAS:
        size = frames[camera][0].get("size")
        if size not in ([640, 480], [1280, 720], [512, 288]):
            raise ValueError("Unsupported calibrated source dimensions")
        for frame in frames[camera]:
            if frame.get('valid') is not True or frame.get('size') != size:
                raise ValueError('Invalid/inconsistent source frame dimensions')
            if _integer(frame['captured_ns'], 'captured_ns') > frame['received_ns']:
                raise ValueError('Frame received before capture')
    start = action_times[0]
    if end_ns < start:
        raise ValueError('Invalid episode end')
    result = []
    ages = []
    image_ages = []
    previous = None
    for index in range(((end_ns - start + 1) * fps - 1) // 1_000_000_000 + 1):
        stamp = start + index * 1_000_000_000 // fps
        target, action_age = _select(targets, action_times, stamp)
        state, state_age = _select(states, state_times, stamp)
        image_refs = {}
        for camera in CAMERAS:
            frame, receipt_age = _select(frames[camera], frame_times[camera], stamp)
            capture_age = stamp - frame['captured_ns']
            if capture_age > IMAGE_MAX_AGE_NS:
                raise ValueError('Image older than 200ms: %s at row %d (%.3fms)' % (camera, index, capture_age / 1e6))
            image_ages.append(capture_age)
            image_refs[camera] = dict(source_id=frame['source_id'],
                captured_ns=frame['captured_ns'], received_ns=frame['received_ns'],
                capture_age_ns=capture_age, receipt_age_ns=receipt_age)
        ages.append(state_age)
        row = dict(index=index, timestamp=index / fps, grid_ns=stamp,
            action=list(target['policy_action']), action_space=action_space,
            action_source_id=target['source_id'],
            policy_source_id=target['policy_source_id'],
            command_ids=list(target['command_ids']),
            action_completed_ns=target['completed_ns'], action_age_ns=action_age,
            action_reused=previous is not None and previous['action_source_id']==target['source_id'],
            joint_position_rad=list(state['joint_position_rad']),
            gripper_width_m=state['gripper_width_m'],
            state_source_id=state['source_id'], state_received_ns=state['received_ns'],
            state_age_ns=state_age, state_age_over_20ms=state_age>STATE_REFERENCE_AGE_NS,
            state_reused=previous is not None and previous['state_source_id']==state['source_id'],
            image_sources=image_refs)
        result.append(row)
        previous = row
    return dict(version=VERSION, fps=fps, start_ns=start, end_ns=end_ns,
        clock_id=clock_id, action_semantics='last successfully submitted policy target; no resend',
        state_age_policy='record_only', rows=result,
        quality=dict(image_age_limit_ns=IMAGE_MAX_AGE_NS, image_max_age_ns=max(image_ages),
            image_over_100ms_count=sum(a > 100_000_000 for a in image_ages),
            state_max_age_ns=max(ages),
            state_over_20ms_count=sum(a>STATE_REFERENCE_AGE_NS for a in ages),
            state_over_20ms_fraction=sum(a>STATE_REFERENCE_AGE_NS for a in ages)/len(ages)))
