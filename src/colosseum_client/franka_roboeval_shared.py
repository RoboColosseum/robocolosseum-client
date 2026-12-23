"""Shared episode metadata; imports never open a camera or robot connection."""
from __future__ import annotations

import base64
import json
import hashlib
import math
import os
from pathlib import Path
import re
import threading
import time
import uuid

import numpy as np

SHARED_STREAMS = ['B1', 'B2', 'B3', 'B5', 'B6']
FEEDBACK_PREFIX = '@roboeval-feedback:'
B6_FIELDS = ('drops', 'damage', 'spills')
B6_VALUES = ('yes', 'no', 'unknown', 'not_applicable')

def episode_window_package(path):
    """Derive in-episode camera streams; retain original metadata and PNGs untouched."""
    import shutil
    import tempfile
    source = Path(path)/'roboeval'
    setup = json.loads((source/'setup.json').read_text())
    status = json.loads((source/'recording.json').read_text())
    arm = source/'arms'/setup['arm_id']
    cameras = [('wrist', arm/'wrist.jsonl')]
    cameras += [(role, source/'shared/cameras'/(role+'.jsonl')) for role in setup.get('scene_cameras', {})]
    selections = []
    for role, file in cameras:
        rows = [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines() if line.strip()]
        if (len(rows) < 2 or len(rows) != status['counts'][role]
                or [r['frame_index'] for r in rows] != list(range(len(rows)))
                or len({r['source_sequence'] for r in rows}) != len(rows)):
            raise ValueError('Invalid source camera records: '+role)
        stamps = [r['timestamp_s'] for r in rows]
        if not all(isinstance(t,(float,int)) and math.isfinite(t) for t in stamps) or any(b<=a for a,b in zip(stamps,stamps[1:])):
            raise ValueError('Invalid source camera timestamps: '+role)
        excluded = [r for r in rows if r['timestamp_s'] < 0]
        # Only one leading pre-roll frame, no older than the existing coverage budget.
        if excluded and (len(excluded)!=1 or excluded[0] is not rows[0] or stamps[0] < -(1/15+.001)):
            raise ValueError('Unexpected pre-roll camera range: '+role)
        kept = [r for r in rows if r['timestamp_s'] >= 0]
        if len(kept)<2 or kept[0]['timestamp_s'] > 1/15+.001:
            raise ValueError('Insufficient in-episode camera coverage: '+role)
        selections.append((role,file,rows,kept,excluded))
    if not any(excluded for _,_,_,_,excluded in selections):
        return source
    # Only metadata is copied. Camera images are hard-linked, never re-timestamped.
    inputs = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.rglob('*') if p.is_file()
        and not any(part.endswith('_frames') for part in p.relative_to(source).parts)
        and p.suffix != '.mp4' and p.name not in ('validation.json','manifest.json')}
    target = Path(path)/'roboeval-episode-window'
    if target.exists():
        receipt = json.loads((target/'episode-window.json').read_text())
        if receipt['source_metadata_sha256'] != inputs:
            raise ValueError('Source changed since episode-window derivation')
        for relative, digest in receipt['derived_metadata_sha256'].items():
            if hashlib.sha256((target/relative).read_bytes()).hexdigest()!=digest:
                raise ValueError('Derived metadata changed: '+relative)
        return target
    temporary = Path(tempfile.mkdtemp(prefix='.roboeval-window-',dir=path))
    try:
        for relative in inputs:
            dest = temporary/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/relative,dest)
        mappings = {}
        for role,file,rows,kept,excluded in selections:
            relative = file.relative_to(source)
            output_rows = [dict(r,frame_index=i,source_frame_index=r['frame_index']) for i,r in enumerate(kept)]
            (temporary/relative).write_text(''.join(json.dumps(r)+'\n' for r in output_rows))
            frames = temporary/relative.parent/(role+'_frames')
            frames.mkdir(parents=True,exist_ok=True)
            for i,row in enumerate(kept):
                original = file.parent/(role+'_frames')/f"{row['frame_index']:06d}.png"
                os.link(original,frames/f'{i:06d}.png')
            status['counts'][role] = len(kept)
            mappings[role] = dict(source_count=len(rows),export_count=len(kept),
                excluded_pre_roll=excluded,source_jsonl=str(file),timestamp_shift_s=0)
        (temporary/'recording.json').write_text(json.dumps(status))
        derived = {relative:hashlib.sha256((temporary/relative).read_bytes()).hexdigest() for relative in inputs}
        receipt = dict(source_directory=str(source),source_metadata_sha256=inputs,
            derived_metadata_sha256=derived,cameras=mappings,
            policy='Export nonnegative episode timestamps; preserve original frames and timestamps')
        (temporary/'episode-window.json').write_text(json.dumps(receipt,indent=2))
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)  # Only this invocation's generated temporary directory.
    return target

def encode_timestamped_video(frames, video, stamps, *, input_video=None):
    """Encode exact recorded PTS without concat-demuxer per-file options."""
    import subprocess
    from .recording import ffmpeg_vfr_args
    frames, video = Path(frames), Path(video)
    ticks = [round((float(t)-float(stamps[0]))*1_000_000) for t in stamps]
    if len(ticks) < 2 or any(b <= a for a,b in zip(ticks,ticks[1:])):
        raise ValueError('Video timestamps must increase at microsecond resolution')
    def expression(lo, hi):
        if hi-lo == 1:
            return str(ticks[lo])
        mid = (lo+hi)//2
        return f'if(lt(N,{mid}),{expression(lo,mid)},{expression(mid,hi)})'
    script = frames/'recorded-pts.filter'
    script.write_text("settb=expr=1/1000000,setpts='"+expression(0,len(ticks))+"'", encoding='ascii')
    pending = video.with_name(video.stem+'.pending.mp4')
    source_args = (['-f','concat','-safe','0','-i',str(input_video)] if input_video else
                   ['-framerate','30','-start_number','0','-i','%06d.png'])
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',
        *source_args,
        '-filter_script:v',script.name,*ffmpeg_vfr_args(),'-frames:v',str(len(ticks)),
        '-enc_time_base','1:1000000','-video_track_timescale','1000000',
        '-c:v','libx264','-bf','0','-pix_fmt','yuv420p','-movflags','+faststart',
        str(pending.resolve())],cwd=frames,check=True)
    pending.replace(video)

# The score remains a continuous 0--100 value. Exact milestone scores get
# their own stage; the two intervening bands keep every possible score
# representable without asking the operator to enter a second stage field.
SCORE_STAGES = (
    (0, 0, 'no_effective_attempt', '未形成有效尝试', 'No effective attempt'),
    (1, 24, 'effective_attempt_started', '开始有效尝试', 'Effective attempt started'),
    (25, 25, 'key_operation_failed', '有效尝试但关键操作失败', 'Effective attempt, key operation failed'),
    (26, 49, 'substantive_progress_before_halfway', '有实质进展，未到半程', 'Substantive progress, before halfway'),
    (50, 50, 'halfway_milestone', '达到半程里程碑', 'Halfway milestone reached'),
    (51, 74, 'past_halfway_before_late_milestone', '超过半程，未到后半程里程碑', 'Past halfway, before the late milestone'),
    (75, 75, 'late_milestone_incomplete', '达到后半程里程碑，尚未完整完成', 'Late milestone reached, incomplete'),
    (76, 99, 'late_progress_incomplete', '后半程继续完成，尚未完整完成', 'Late progress, incomplete'),
    (100, 100, 'fully_correct_completed', '全部正确完成', 'Fully and correctly completed'),
)


def score_stage(score):
    """Return the stable B6 stage for an inclusive 0--100 score."""
    if score is None:
        return None
    try:
        score = float(score)
    except (TypeError, ValueError):
        raise ValueError('B6 score must be numeric') from None
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError('B6 score must be between 0 and 100')
    for minimum, maximum, stage_id, label_zh, label_en in SCORE_STAGES:
        if minimum <= score <= maximum:
            return dict(id=stage_id, score_0_100=score, label_zh=label_zh,
                        label_en=label_en)
    raise ValueError('B6 score has no stage mapping')


def normalize_b6_value(value):
    """Normalize a button value; missing/legacy values remain explicit unknown."""
    return value if value in B6_VALUES else 'unknown'


def structured_b6_labels(outcome, annotations=None):
    """Build B6 labels from the score and button annotations only.

    Overall feedback is intentionally excluded from this function. It remains
    available as human-readable context in ``feedback_raw``.
    """
    annotations = annotations if isinstance(annotations, dict) else {}
    partial = outcome.get('partial_success')
    score = outcome.get('score_0_100')
    if score is None and partial is not None:
        score = float(partial) * 100
    stage = score_stage(score) if score is not None else None
    success = outcome.get('success')
    if success is None and score is not None:
        success = float(score) == 100.0
    labels = dict(task_success=success,
                  stage=stage['id'] if stage else None,
                  stage_label_zh=stage['label_zh'] if stage else None,
                  stage_label_en=stage['label_en'] if stage else None,
                  score_0_100=stage['score_0_100'] if stage else None,
                  drops=normalize_b6_value(annotations.get('drops')),
                  damage=normalize_b6_value(annotations.get('damage')),
                  spills=normalize_b6_value(annotations.get('spills')),
                  stages_reached=None, main_issue=None,
                  human_takeover=None, e_stop=None,
                  protective_stop=None, manual_reset_steps=None)
    return labels


def boot_id():
    source = Path('/proc/sys/kernel/random/boot_id')
    return source.read_text().strip() if source.exists() else None


def episode_clock(origin):
    return dict(clock_id=str(uuid.uuid4()), source='MiniPC CLOCK_MONOTONIC',
                origin_monotonic_s=origin, boot_id=boot_id(), unit='s',
                remote_clock_semantics='NUC/AI timestamps retain their own clock; never directly subtract')


def validate_aperture(calibration):
    if calibration.get('larger_is_more_open') is not True:
        raise ValueError('C4 width direction must be larger=more open')
    if calibration.get('aperture_verified') is True:
        return  # Compatibility with the previously verified setup format.
    points = calibration.get('paired_measurements', [])
    if (calibration.get('verification_status') != 'two_point_checked'
            or calibration.get('minimum_source') != 'user_confirmed'
            or calibration.get('min_width_m') != 0.0
            or calibration.get('max_width_m') != .0855
            or len(points) != 2
            or [p.get('actual_width_m') for p in points] != [.0855, .043]
            or not all(p.get('source_sha256') and p.get('native_width_m') is not None for p in points)):
        raise ValueError('C4 physical aperture evidence is missing')


def camera_calibration(setup, assets, image_size):
    """Describe the image actually recorded, including PIL pixel-center resize."""
    source = json.loads(assets['camera_calibration'].read_text(encoding='utf-8'))
    mounts = json.loads(assets['camera_mounts'].read_text(encoding='utf-8'))
    result = {}
    for role, spec in source.items():
        if str(spec['serial']) != str(setup['camera_serials'][role]):
            raise ValueError('C5 calibration serial mismatch: ' + role)
        width, height = spec['source_image_size']
        sx, sy = image_size[0] / width, image_size[1] / height
        pixel_transform = np.array([[sx, 0, (sx - 1)/2], [0, sy, (sy - 1)/2], [0, 0, 1]])
        K = np.asarray(spec['K_source'], dtype=float)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError('Invalid C5 image intrinsics')
        mount = dict(mounts[role])
        if str(mount.get('serial')) != str(spec['serial']):
            raise ValueError('C5 mount serial mismatch: ' + role)
        xyz, quat = mount.get('translation_m'), mount.get('quaternion_wxyz')
        if (xyz is None) != (quat is None):
            raise ValueError('C5 mount needs both translation and orientation: ' + role)
        if xyz is None:
            mount.update(status='unavailable', T_parent_camera=None)
        else:
            xyz, quat = np.asarray(xyz, dtype=float), np.asarray(quat, dtype=float)
            if (xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all()
                    or not np.isfinite(quat).all() or abs(np.linalg.norm(quat)-1) > 1e-5):
                raise ValueError('Invalid C5 camera mount: ' + role)
            w, x, y, z = quat
            matrix = np.eye(4)
            matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                               [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                               [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
            matrix[:3, 3] = xyz
            mount.update(status='provided', T_parent_camera=matrix.tolist())
        expected_parent = 'panda_link8' if role == setup['wrist_camera'] else 'panda_link0'
        if mount['parent_frame'] != expected_parent:
            raise ValueError('C5 unexpected camera parent frame: ' + role)
        result[role] = {**spec, 'recorded_image_size': list(image_size),
            'K_recorded': (pixel_transform @ K).tolist(),
            'source_to_recorded_pixels': pixel_transform.tolist(), 'mount': mount}
    if set(result) != {setup['wrist_camera'], *setup['scene_cameras']}:
        raise ValueError('C5 must describe all three recorded cameras')
    return dict(cameras=result, world_frame='panda_link0',
                world_extrinsics_complete=all(c['mount']['status']=='provided' for c in result.values()),
                wrist_world_relation='T_world_flange(t) from A3/A4 @ T_flange_camera',
                missing_mounts_block_recording=False)


def decode_feedback(value):
    if value.startswith('@roboeval-feedback-file:'):
        operator_log = os.environ.get('COLOSSEUM_OPERATOR_LOG')
        if not operator_log:
            raise ValueError('Feedback file token requires the Web session log')
        raw = Path(operator_log).with_suffix('.feedback.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != value.split(':', 1)[1]:
            raise ValueError('Feedback file checksum mismatch')
        text = json.loads(raw.decode('utf-8'))
        if not isinstance(text, str):
            raise ValueError('Feedback must be text')
        return text
    if value.startswith(FEEDBACK_PREFIX):
        return base64.b64decode(value[len(FEEDBACK_PREFIX):], altchars=b'-_', validate=True).decode('utf-8')
    return value


def _answer(value):
    text = value.strip().rstrip('。．.').lower()
    return {'是': True, '否': False, 'yes': True, 'no': False, 'true': True,
            'false': False, '不适用': 'not_applicable', 'n/a': 'not_applicable',
            'not applicable': 'not_applicable', '未知': None, 'unknown': None}.get(text)


def parse_feedback(text, side):
    """Legacy parser retained for old records; new B6 export never calls it."""
    labels = dict(task_success=None, stages_reached=None, drops=None, damage=None,
                  spills=None, main_issue=None, human_takeover=None, e_stop=None,
                  protective_stop=None, manual_reset_steps=None)
    headers = list(re.finditer(r'(?:模型\s*|Model\s+)([AB])\s*[:：]', text, re.I))
    selected = [i for i, match in enumerate(headers) if match.group(1).upper() == side]
    if len(selected) != 1:
        return labels, {}
    i = selected[0]
    block = text[headers[i].end():headers[i+1].start() if i+1 < len(headers) else len(text)]
    aliases = {'任务成功': 'task_success', 'task success': 'task_success', 'success': 'task_success',
        '已完成步骤': 'stages_reached', 'completed steps': 'stages_reached',
        '掉落': 'drops', 'drops': 'drops', '损坏': 'damage', 'damage': 'damage',
        '溢出': 'spills', 'spills': 'spills', '主要问题': 'main_issue', 'main issue': 'main_issue',
        '人工接管': 'human_takeover', 'human takeover': 'human_takeover',
        '急停': 'e_stop', 'e-stop': 'e_stop', '保护停': 'protective_stop', 'protective stop': 'protective_stop',
        '人工复位步骤': 'manual_reset_steps', 'manual reset steps': 'manual_reset_steps'}
    evidence = {}
    for field in re.split(r'[;；\r\n]+', block):
        match = re.fullmatch(r'\s*([^=＝:：]+?)\s*[=＝:：]\s*(.*?)\s*', field, re.S)
        if not match:
            continue
        key = aliases.get(match.group(1).strip().lower())
        if key is None:
            continue
        value = match.group(2).strip()
        if key in evidence:
            labels[key] = None  # Conflicting/repeated fields are not silently resolved.
            continue
        evidence[key] = match.group(0)
        if key in {'stages_reached', 'manual_reset_steps'}:
            labels[key] = [s.strip() for s in re.split(r'→|->', value) if s.strip()] or None
        elif key == 'main_issue':
            labels[key] = value or None
        else:
            labels[key] = _answer(value)
    return labels, evidence


def record_outcome(run_path, assignment, run, result):
    from .franka_roboeval import write_json
    root = Path(run_path) / 'roboeval'
    if not (root / 'clock.json').exists():
        return None
    clock = json.loads((root / 'clock.json').read_text(encoding='utf-8'))
    outcome = result['outcomes'][run['side']]
    partial = outcome.get('partial_success')
    score = outcome.get('score_0_100', round(partial * 100, 10) if partial is not None else None)
    robot_id = assignment.get('robot_id') or assignment.get('robot_type') or assignment.get('robot')
    if robot_id == 'franka':
        review_notes = Path(run_path).parent / 'review-notes.json'
        try:
            notes = json.loads(review_notes.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            notes = {}
        annotations = (notes.get('b6', {}).get(run['side'], {})
                       if isinstance(notes.get('b6'), dict) else {})
        labels = structured_b6_labels({**outcome, 'score_0_100': score}, annotations)
        evidence = {'source': 'ui-b6-buttons-v1',
                    'fields': {field: annotations.get(field) for field in B6_FIELDS}}
        parser = 'ui-b6-buttons-v1'
    else:
        labels, evidence = parse_feedback(result.get('feedback', ''), run['side'])
        parser = 'explicit-side-fields-v1'
    content = dict(assignment_id=assignment['id'], run_id=run['id'], side=run['side'],
        compared_runs={r['side']: r['id'] for r in assignment['runs']},
        score_0_100=score, outcome=outcome, preference=result.get('preference'),
        feedback_raw=result.get('feedback', ''), labels=labels, evidence=evidence,
        parser=parser, event_times_from_feedback=None)
    target = root / 'shared/outcome.json'
    if target.exists():
        existing = json.loads(target.read_text(encoding='utf-8'))
        if {k: existing[k] for k in content} != content:
            raise ValueError('Final feedback differs from existing episode labels; refusing mutation')
        return existing
    same_boot = clock['boot_id'] == boot_id()
    content.update(clock_id=clock['clock_id'],
        timestamp_s=time.monotonic()-clock['origin_monotonic_s'] if same_boot else None,
        timestamp_status='annotation_materialized' if same_boot else 'unavailable_after_reboot')
    write_json(target, content)
    return content


def append_operator(recorder, event, **details):
    from .franka_roboeval import write_json
    stamp = time.monotonic()-recorder.started
    row = dict(timestamp_s=stamp, clock_id=recorder.clock['clock_id'], event=event,
               source='client', event_time_s=stamp)
    row.update(details)
    with recorder._event_lock:
        with (recorder.path / 'shared/operator.jsonl').open('a', encoding='utf-8') as output:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            output.flush()


def operator_events(path):
    """Read optional Web actions without treating normal stop as an e-stop."""
    source = Path(path)
    if not source.is_file():
        return []
    return [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]


def import_web_actions(recorder, side, source):
    for row in operator_events(source):
        if row.get('side') != side or row.get('monotonic_s', -1) < recorder.started:
            continue
        recorder.operator(row['event'], source='web_ui',
            event_time_s=row['monotonic_s']-recorder.started, web_action=row)


def finalize_shared(root, status, setup, arm_data):
    from .franka_roboeval import _rows
    import subprocess
    clock = json.loads((root / 'clock.json').read_text(encoding='utf-8'))
    calibration = json.loads((root / 'camera-calibration.json').read_text(encoding='utf-8'))
    inference = _rows(root / 'shared/inference.jsonl')
    events = _rows(root / 'shared/operator.jsonl')
    labels = json.loads((root / 'shared/outcome.json').read_text(encoding='utf-8'))
    if not inference or len(inference) != status['counts']['inference']:
        raise ValueError('B2 missing inference calls')
    if [row['call_id'] for row in inference] != list(range(len(inference))):
        raise ValueError('B2 invalid call IDs')
    successful = {row['plan_id']: row for row in inference if row['error'] is None}
    if set(successful) != {row['plan_id'] for row in arm_data['policy']}:
        raise ValueError('B2 calls do not match raw policy plans')
    for row in inference:
        if not 0 <= row['observation_time_s'] <= row['request_sent_s'] <= row['timestamp_s']:
            raise ValueError('B2 inference timestamps are out of order')
        if row['error'] is None and not row['request_sent_s'] <= row['action_ready_s'] <= row['timestamp_s']:
            raise ValueError('B2 action-ready boundary is missing/invalid')
    for row in arm_data['command']:
        call = successful.get(row['plan_id'])
        if call is None or not 0 <= row['chunk_index'] < call['action_count']:
            raise ValueError('B2 command chunk index has no matching policy call')
    if not {'episode_start', 'episode_end', 'reset_start'} <= {r['event'] for r in events}:
        raise ValueError('B5 missing episode/reset lifecycle')
    if not {'reset_end', 'reset_failed'} & {r['event'] for r in events}:
        raise ValueError('B5 reset did not finish logging')
    streams = [*arm_data.values(), inference, events]
    cameras = {}
    for role in setup['scene_cameras']:
        parent = root / 'shared/cameras'
        rows = _rows(parent / (role+'.jsonl'))
        streams.append(rows)
        stamps = np.array([r['timestamp_s'] for r in rows], dtype=float)
        intervals = np.diff(stamps)
        if (len(rows) < 2 or len(rows) != status['counts'][role]
                or [r['frame_index'] for r in rows] != list(range(len(rows)))
                or len({r['source_sequence'] for r in rows}) != len(rows)
                or not np.isfinite(stamps).all() or np.any(intervals <= 0)):
            raise ValueError('B3 missing/repeated scene frames: '+role)
        fps = (len(stamps)-1)/(stamps[-1]-stamps[0])
        if (fps < 15 or intervals.max() > 1/15+.001 or stamps[0] < 0
                or stamps[0] > 1/15+.001 or status['duration_s']-stamps[-1] > 1/15+.001):
            raise ValueError('B3 scene stream does not cover episode at >=15fps: '+role)
        frames = parent / (role+'_frames')
        video = parent / (role+'.mp4')
        if not video.exists():
            encode_timestamped_video(frames, video, stamps)
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(video)]))
        encoded = [float(r['best_effort_timestamp_time']) for r in probe['frames']]
        if len(encoded) != len(rows) or not np.allclose(encoded, stamps-stamps[0], atol=3e-6, rtol=0):
            raise ValueError('B3 encoded timestamps/frame count mismatch: '+role)
        cameras[role] = dict(unique_fps=float(fps), max_gap_s=float(intervals.max()),
                             frame_count=len(rows), video_timestamp_offset_s=float(stamps[0]))
    for rows in streams:
        stamps = [r.get('timestamp_s') for r in rows]
        if (any(r.get('clock_id') != clock['clock_id'] for r in rows)
                or not all(isinstance(t, (int, float)) and np.isfinite(t) and t >= 0 for t in stamps)
                or any(b < a for a, b in zip(stamps, stamps[1:]))):
            raise ValueError('B1 stream has a different clock or invalid timestamps')
    if labels.get('clock_id') != clock['clock_id']:
        raise ValueError('B6 annotation clock mismatch')
    run = json.loads((root / 'run.json').read_text(encoding='utf-8'))
    if labels['run_id'] != run['episode_id']:
        raise ValueError('B6 annotation run mismatch')
    return dict(shared_streams=SHARED_STREAMS, static=['C1','C2','C3','C4','C5','C8'],
        excluded=['A12','A13','B4','C6','C7'], scene_cameras=cameras,
        world_extrinsics_complete=calibration['world_extrinsics_complete'],
        limitations={'A5_full_range_aperture_accuracy': 'not_validated',
            'B5_physical_safety_input_classification': 'not_validated; raw SDK diagnostics/operator evidence retained',
            'B6_unmentioned_labels': 'unknown', 'C5_missing_world_mounts':
            [r for r, c in calibration['cameras'].items() if c['mount']['status'] != 'provided']})
