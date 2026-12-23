"""A1-A11/C1-C4,C8 recording included in the formal Client dataset upload.

Importing this module does not import DROID or open any device. Camera frames
come from the existing UVC stream; feedback owns a separate read-only RPC connection.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image

from .tensors import tensor_to_numpy
from . import franka_roboeval_shared as shared


STREAMS = [f"A{i}" for i in range(1, 12)]
STATIC = ["C1", "C2", "C3", "C4", "C8"]
_failure_lock = threading.Lock()


def record_failure(path, stage, error):
    """Report supplemental failures without replacing the original trial outcome."""
    reason = dict(stage=stage, error_type=type(error).__name__, reason=str(error), source='client_supplement')
    with _failure_lock:
        target = Path(path) / 'roboeval-errors.json'
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            report = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'complete': False, 'errors': []}
            if any(all(item.get(k) == v for k, v in reason.items()) for item in report['errors']):
                return
            print(f'RoboEval additional data INCOMPLETE [{stage}]: {error}', file=sys.stderr, flush=True)
            report['errors'].append(dict(reason, first_observed_monotonic_s=time.monotonic(),
                first_observed_unix_ns=time.time_ns()))
            write_json(target, report)
        except Exception as save_error:
            print(f'RoboEval additional data INCOMPLETE [{stage}]: {error}; '
                  f'cannot save failure report: {save_error}', file=sys.stderr, flush=True)


def diagnostic_errors(value):
    if not isinstance(value, dict):
        return ['B5 SDK diagnostics missing']
    errors = []
    if value.get('robot_diagnostics_valid') is not True:
        errors.append('B5 SDK diagnostics validity missing or false')
    if type(value.get('robot_mode')) is not int or value['robot_mode'] not in range(7):
        errors.append('B5 SDK robot mode missing or invalid')
    if type(value.get('robot_state_error_code')) is not int:
        errors.append('B5 SDK state error code missing or invalid')
    for key in ('robot_current_errors', 'robot_last_motion_errors'):
        values = value.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
            errors.append('B5 SDK ' + key + ' missing or invalid')
    return errors


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vector(value, size, name):
    result = np.asarray(value, dtype=np.float64).reshape(-1)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Missing or invalid {name}: expected {size} finite values")
    return result.tolist()


def load_setup(path):
    source = Path(path).resolve()
    setup = json.loads(source.read_text(encoding="utf-8"))
    if setup.get("schema_version") != 1 or setup.get("robot_model") != "FR3":
        raise ValueError("Expected FR3 RoboEval setup schema_version 1")
    arm = setup.get("arm_id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", arm):
        raise ValueError("Invalid RoboEval arm_id")
    if setup.get('arm_ids') != [arm] or not setup.get('wrist_camera'):
        raise ValueError('Expected exactly one arm ID and a wrist camera')
    matrix = np.asarray(setup.get("base_to_world"), dtype=float)
    if matrix.shape != (4, 4) or not np.array_equal(matrix, np.eye(4)):
        raise ValueError("This single-arm recorder requires world=base")
    if setup.get("end_effector_frame") != "panda_link8":
        raise ValueError("Recorder setup must identify the current flange FK frame panda_link8")
    calibration = setup["gripper_calibration"]
    driver_max = calibration.get('installed_driver_max_width_m', calibration.get('max_width_m'))
    if driver_max != .085 or calibration.get('larger_is_more_open') is not True:
        raise ValueError('Setup differs from the installed Robotiq mapping')
    for name in ("joint_position_lower_rad", "joint_position_upper_rad", "joint_speed_limits_rad_s", "joint_torque_limits_nm"):
        vector(setup.get(name), 7, name)
    assets = {}
    names = ['urdf', 'runtime_urdf', 'control_limits']
    if setup.get('shared_streams'):
        names += ['camera_calibration', 'camera_mounts', 'aperture_evidence']
        if setup['shared_streams'] != shared.SHARED_STREAMS:
            raise ValueError('Unexpected shared-stream scope')
        shared.validate_aperture(calibration)
    for name in names:
        asset = (source.parent / setup[name]).resolve()
        if not asset.is_relative_to(source.parent) or not asset.is_file():
            raise ValueError("Setup asset is absent or outside setup directory: " + name)
        assets[name] = asset
    if setup.get('shared_streams'):
        shared.camera_calibration(setup, assets, (512, 288))
    version = hashlib.sha256(source.read_bytes() + json.dumps(
        {name: file_hash(asset) for name, asset in assets.items()}, sort_keys=True).encode()).hexdigest()
    return setup, assets, version


def require_recording_space(path, minimum_gib):
    path = Path(path)
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    if free < minimum_gib * 1024**3:
        raise RuntimeError("Recording disk space insufficient: %.2f GiB free; require %.0f GiB" %
                           (free / 1024**3, minimum_gib))


class RoboEvalRecorder:
    def __init__(self, path, setup_path, *, run_id, task, model, control_hz,
                 image_size=(512, 288), execution_enabled=True, synthetic=False, queue_size=128, video_storage=False):
        self.setup, assets, setup_hash = load_setup(setup_path)
        self.started = time.monotonic()
        self.clock = shared.episode_clock(self.started)
        self.shared_enabled = bool(self.setup.get('shared_streams'))
        self._event_lock = threading.Lock()
        self._fault_signature = None
        self.camera_paths = {}
        self.path = Path(path) / "roboeval"
        self.path.mkdir(exist_ok=False)
        self.arm = self.path / "arms" / self.setup["arm_id"]
        self.frames_path = self.arm / "wrist_frames"
        self.frames_path.mkdir(parents=True)
        self.camera_paths['wrist'] = self.arm
        if self.shared_enabled:
            (self.path / 'shared/cameras').mkdir(parents=True)
            for role in self.setup['scene_cameras']:
                self.camera_paths[role] = self.path / 'shared/cameras'
                (self.path / 'shared/cameras' / (role + '_frames')).mkdir()
            write_json(self.path / 'clock.json', self.clock)
            write_json(self.path / 'camera-calibration.json', shared.camera_calibration(self.setup, assets, image_size))
        for name, source in assets.items():
            shutil.copyfile(source, self.path / source.name)
            self.setup[name] = source.name
        write_json(self.path / "setup.json", self.setup)
        self.run_metadata = dict(episode_id=run_id, task=task, policy=model,
            robot_calibration_version=setup_hash, execution_enabled=bool(execution_enabled),
            synthetic=bool(synthetic), control_hz=control_hz)
        write_json(self.path / "run.json", self.run_metadata)
        self.image_size = image_size
        self.video_storage = video_storage
        self._queue = queue.Queue(maxsize=queue_size)
        # Image encoding must not block robot feedback, commands or policy output.
        self._camera_queues = {name: queue.Queue(maxsize=max(1, queue_size // len(self.camera_paths)))
                               for name in self.camera_paths}
        self.writer_metrics = {name: dict(written_frames=0, queue_peak=0, max_write_s=0., total_write_s=0.)
                               for name in self.camera_paths}
        self._error = None
        self._reported_failures = set()
        self._failure_report_lock = threading.Lock()
        self._closed = False
        self.trial_completed = False
        self._lock = threading.Lock()
        self.counts = {"state": 0, "command": 0, "policy": 0, "wrist": 0, "execution": 0}
        if self.shared_enabled:
            self.counts.update({role: 0 for role in self.setup['scene_cameras']})
            self.counts['inference'] = 0
            self.operator('episode_start')
        self._video_writers = {}
        if self.video_storage:
            from .continuous_video import VideoWriter
            try:
                for name, parent in self.camera_paths.items():
                    writer = VideoWriter(parent / (name + '_frames'), self.image_size,
                                         input_size=(1280, 720), pixel_format='bgr24')
                    self._video_writers[name] = writer
                    writer.start()
            except BaseException:
                for writer in self._video_writers.values():
                    try:
                        writer.close()
                    except Exception:
                        pass  # Preserve the initial preparation failure.
                raise
        self._worker = threading.Thread(target=self._write_loop, name="roboeval-recording")
        self._camera_workers = [threading.Thread(target=self._write_loop,
            args=(self._camera_queues[name], [name]), name='roboeval-' + name)
            for name in self.camera_paths]
        self._worker.start()
        for worker in self._camera_workers:
            worker.start()

    def check(self):
        if self._error is not None:
            raise RuntimeError("RoboEval recording is incomplete: " + str(self._error)) from self._error

    def fail(self, stage, error):
        if self._error is None:
            self._error = error
        # A repeated fault must not perform disk I/O on every camera/RPC callback.
        with self._failure_report_lock:
            signature = (stage, type(error).__name__, str(error))
            if signature in self._reported_failures:
                return
            self._reported_failures.add(signature)
        record_failure(self.path.parent, stage, error)
        if self._closed:
            try:
                self._save_status()
            except Exception as save_error:
                record_failure(self.path.parent, 'recording_status', save_error)

    def capture(self, method, *args, **kwargs):
        try:
            return getattr(self, method)(*args, **kwargs)
        except Exception as error:
            self.fail(method, error)

    def _enqueue(self, kind, value):
        failure = None
        with self._lock:
            if self._closed:
                return  # A camera callback may have been copied just before unsubscribe.
            if isinstance(value, dict):
                value.setdefault('timestamp_s', time.monotonic() - self.started)
                value['clock_id'] = self.clock['clock_id']
                value.setdefault('source_id', self.counts[kind])
            try:
                self._camera_queues.get(kind, self._queue).put_nowait((kind, value))
            except queue.Full:
                failure = RuntimeError("RoboEval writer queue full; no silent frame dropping")
            else:
                self.counts[kind] += 1
                if kind in getattr(self, 'writer_metrics', {}):
                    metric = self.writer_metrics[kind]
                    metric['queue_peak'] = max(metric['queue_peak'], self._camera_queues[kind].qsize())
        if failure is not None:
            self.fail('queue', failure)
            raise failure

    def accept_wrist(self, bgr, event):
        self.accept_camera('wrist', bgr, event)

    def accept_camera(self, role, bgr, event):
        # Never let a disk/recorder failure terminate the existing camera worker.
        try:
            if self._closed:
                return
            received_ns = time.monotonic_ns()
            if bgr.shape != (720, 1280, 3) or bgr.dtype != np.uint8:
                raise ValueError(f"Continuous camera shape/dtype {bgr.shape}/{bgr.dtype}; expected native1280x720 BGR uint8")
            self._enqueue(role, (np.array(bgr, dtype=np.uint8, copy=True),
                dict(event, received_ns=received_ns)))
        except Exception as error:
            self.fail('camera_' + role, error)

    def add_state(self, observation):
        sampled_ns = time.monotonic_ns()
        feedback = observation.telemetry
        diagnostics = {key: feedback.get(key) for key in
            ('robot_state_error_code', 'robot_mode', 'robot_current_errors', 'robot_last_motion_errors', 'robot_diagnostics_valid')}
        signature = json.dumps(diagnostics, sort_keys=True)
        if self.shared_enabled and signature != self._fault_signature:
            self.capture('operator', 'robot_diagnostics', diagnostics=diagnostics,
                          physical_e_stop=None, protective_stop=None)
            self._fault_signature = signature
        if self.shared_enabled:
            errors = diagnostic_errors(diagnostics)
            if errors:
                self.fail('diagnostics', ValueError('; '.join(errors)))
        if feedback.get("gripper_state_valid") is not True or feedback.get("robot_state_error_code") is None:
            raise ValueError("NUC feedback is invalid or recorder patch is missing")
        quaternion = vector(feedback.get("cartesian_quaternion_wxyz"), 4, "A4 quaternion")
        if abs(np.linalg.norm(quaternion) - 1.0) > 1e-4:
            raise ValueError("NUC quaternion is not normalized")
        width = vector(feedback.get("gripper_width"), 1, "A5 measured width")[0]
        if feedback.get("gripper_max_width") is None or abs(float(feedback["gripper_max_width"]) - 0.085) > 1e-6:
            raise ValueError("NUC gripper calibration differs from setup")
        if not -1e-6 <= width <= 0.085 + 1e-6:
            raise ValueError("Measured width outside calibrated range")
        current = vector(feedback.get("gripper_motor_current"), 1, "A11 motor current")[0]
        raw_current = feedback.get("gripper_motor_current_raw")
        if not isinstance(raw_current, int) or not 0 <= raw_current <= 255 or abs(current - raw_current * 0.01) > 1e-6:
            raise ValueError("Robotiq current register/unit mismatch")
        received_ns = feedback.get("received_monotonic_ns")
        if type(received_ns) is not int or not feedback.get("source_timestamps"):
            raise ValueError("Missing feedback receipt/component source timestamps")
        record = dict(received_ns=received_ns, sampled_ns=sampled_ns, valid=True,
            component_sources=dict(feedback["source_timestamps"]),
            timestamp_s=time.monotonic() - self.started,
            joint_position_rad=vector(observation.joints, 7, "A1 joint position"),
            joint_velocity_rad_s=vector(feedback.get("joint_velocities"), 7, "A2 joint velocity"),
            ee_position_m=vector(observation.cartesian_position, 6, "Cartesian pose")[:3],
            gripper_position=vector(observation.gripper, 1, "gripper position"),
            ee_quaternion_wxyz=quaternion, gripper_width_m=width,
            joint_torque_nm=vector(feedback.get("motor_torques_measured"), 7, "A9 joint torque"),
            external_joint_torque_estimate_nm=vector(feedback.get("motor_torques_external"), 7, "A10 external torque estimate"),
            gripper_motor_current_a=current, gripper_motor_current_raw=raw_current,
            diagnostics=diagnostics,
            gripper_width_semantics='installed encoder/nominal mapping in m; physical checkpoints in C4; full-range accuracy unvalidated',
            source_timestamps=dict(feedback.get("source_timestamps", {})))
        self._enqueue("state", record)

    def add_policy(self, plan):
        received_ns = time.monotonic_ns()
        outputs = {}
        checkpoint = {"effective_model": dict(self.run_metadata.get("policy") or {})}
        semantics = ""
        if plan.action_evidence_json:
            evidence = json.loads(plan.action_evidence_json)
            semantics = str(evidence.get("source", "action_evidence_json"))
            raw_outputs = evidence.get("policy_outputs") or {}
            if isinstance(raw_outputs, dict):
                for name, values in raw_outputs.items():
                    array = np.asarray(values, dtype=np.float64)
                    if not np.isfinite(array).all():
                        raise ValueError("Non-finite raw policy output")
                    outputs[name] = dict(dtype=str(array.dtype), shape=list(array.shape), values=array.tolist())
            for block in evidence.get("blocks", []):
                values = block.get("values")
                if values is None:
                    continue
                array = np.asarray(values, dtype=np.float64)
                if not np.isfinite(array).all():
                    raise ValueError("Non-finite raw policy output block")
                key = f"native.block_{block.get('id', len(outputs))}"
                outputs[key] = dict(dtype=str(array.dtype), shape=list(array.shape), values=array.tolist())
            meta = evidence.get("checkpoint_metadata")
            if isinstance(meta, dict):
                checkpoint.update(meta)
            if "tool_calls" in evidence:
                checkpoint["tool_calls"] = evidence["tool_calls"]
        elif plan.HasField("raw_actions"):
            array = tensor_to_numpy(plan.raw_actions)
            if not np.isfinite(array).all():
                raise ValueError("Non-finite raw policy output")
            outputs["native.raw_actions"] = dict(dtype=str(array.dtype), shape=list(array.shape), values=array.tolist())
            semantics = plan.raw_action_source or "raw_actions"
        else:
            raise ValueError("Policy raw-output evidence is missing; update both Policy and Client")
        if not any(name.startswith("native.") for name in outputs):
            raise ValueError("Native policy output is absent; refusing to relabel processed actions as raw")
        effective = checkpoint.get("effective_model", {})
        if not effective.get("url") or not effective.get("revision"):
            raise ValueError("Resolved checkpoint identity is missing")
        self._enqueue("policy", dict(source_id=int(plan.plan_id), received_ns=received_ns,
            targets=tensor_to_numpy(plan.actions).tolist(), native_outputs=outputs, model_identity=checkpoint,
            plan_id=int(plan.plan_id), start_step=int(plan.start_step),
            outputs=outputs, semantics=semantics, checkpoint=checkpoint))

    def add_execution(self, receipt, policy_target, step, plan_id, chunk_index):
        if receipt.get('sent') is not True or receipt.get('result') != 'succeeded':
            raise ValueError('Execution requires driver completion evidence')
        execution_id = self.counts['execution']
        command_id = self.counts['command']
        self._enqueue('command', dict(execution_id=execution_id, result='returned',
            send_started_ns=receipt['send_started_ns'], returned_ns=receipt['completed_ns'],
            action_space=receipt['action_space'], command=receipt['submitted_command'],
            submitted_target=receipt['submitted_command'], submitted=True,
            control_step=step, plan_id=plan_id, chunk_index=chunk_index))
        self._enqueue('execution', dict(event_ns=time.monotonic_ns(),
            completed_ns=receipt['completed_ns'], send_started_ns=receipt['send_started_ns'],
            result='succeeded', sent=True, policy_source_id=plan_id, chunk_index=chunk_index,
            policy_action=np.asarray(policy_target).tolist(), action_space=receipt['action_space'],
            command_ids=[command_id]))

    def operator(self, event, **details):
        if self.shared_enabled:
            shared.append_operator(self, event, **details)

    def add_inference(self, *, observation_time, request_sent, action_ready=None,
                      plan_id=None, control_step, action_count=None, error=None):
        if self.shared_enabled:
            self._enqueue('inference', dict(call_id=self.counts['inference'],
                observation_time_s=observation_time-self.started,
                request_sent_s=request_sent-self.started,
                action_ready_s=action_ready-self.started if action_ready is not None else None,
                timestamp_s=time.monotonic()-self.started, control_step=control_step,
                plan_id=plan_id, chunk_id=plan_id, first_chunk_index=0,
                action_count=action_count, error=error,
                timing_semantics='MiniPC observation ready to action received; includes transport'))

    def _write_loop(self, work_queue=None, kinds=None):
        work_queue = self._queue if work_queue is None else work_queue
        kinds = [name for name in self.counts if name not in self.camera_paths] if kinds is None else kinds
        handles = {}
        video_writers = {name: self._video_writers[name] for name in kinds if name in self._video_writers}
        try:
            for name in kinds:
                parent = self.camera_paths.get(name, self.path / 'shared' if name == 'inference' else self.arm)
                handles[name] = (parent / (name + ".jsonl")).open("x", encoding="utf-8")
            frame_indices = {name: 0 for name in self.camera_paths}
            next_space_check = 0.0
            while True:
                item = work_queue.get()
                try:
                    if item is None:
                        return
                    kind, value = item
                    if time.monotonic() >= next_space_check:
                        require_recording_space(self.path, 2)
                        next_space_check = time.monotonic() + 1.0
                    if kind in self.camera_paths:
                        write_started = time.monotonic()
                        frame_index = frame_indices[kind]
                        bgr, event = value
                        source_size = [bgr.shape[1], bgr.shape[0]]
                        if source_size[0] * self.image_size[1] != source_size[1] * self.image_size[0]:
                            raise ValueError("Recording resize must preserve camera aspect ratio")
                        frame_path = self.camera_paths[kind] / (kind + '_frames')
                        prepared_at = time.monotonic()
                        video_reference = {}
                        if self.video_storage:
                            from .continuous_video import VideoWriter
                            video_reference = video_writers[kind].write(bgr)
                        else:
                            rgb = np.ascontiguousarray(bgr[..., :3][..., ::-1])
                            image = Image.fromarray(rgb)
                            if image.size != self.image_size:
                                image = image.resize(self.image_size, Image.Resampling.LANCZOS)
                            image.save(frame_path / f"{frame_index:06d}.png", compress_level=0)
                        value = dict(frame_index=frame_index, source_id=frame_index, valid=True, size=list(self.image_size), source_size=source_size,
                            captured_ns=round(float(event["driver_time"]) * 1_000_000_000),
                            received_ns=event["received_ns"],
                            timestamp_s=float(event["driver_time"]) - self.started,
                            source_sequence=int(event["sequence"]),
                            clock_id=self.clock['clock_id'],
                            timestamp_source="V4L2 CLOCK_MONOTONIC driver timestamp")
                        value.update(video_reference)
                        frame_indices[kind] += 1
                        metric = self.writer_metrics[kind]
                        elapsed = time.monotonic() - write_started
                        metric['written_frames'] += 1
                        metric['max_write_s'] = max(metric['max_write_s'], elapsed)
                        metric['total_write_s'] += elapsed
                        metric['preprocess_s'] = metric.get('preprocess_s', 0.) + prepared_at-write_started
                        metric['encode_s'] = metric.get('encode_s', 0.) + time.monotonic()-prepared_at
                        if self.video_storage:
                            writer = video_writers[kind]
                            metric['max_rotation_s'] = writer.max_rotation_s
                            metric['max_pipe_write_s'] = writer.max_pipe_write_s
                    handles[kind].write(json.dumps(value, allow_nan=False) + "\n")
                except Exception as error:
                    self.fail('writer_' + kind, error)
                finally:
                    work_queue.task_done()
        except Exception as error:
            self.fail('writer_open', error)
            # Keep consuming so close() cannot deadlock on a full queue.
            while work_queue.get() is not None:
                work_queue.task_done()
        finally:
            for writer in video_writers.values():
                try:
                    writer.close()
                except Exception as error:
                    self.fail('video_close', error)
            for handle in handles.values():
                try:
                    handle.close()
                except Exception as error:
                    self.fail('writer_close', error)

    def _save_status(self):
        write_json(self.path / "recording.json", dict(complete=self._error is None,
            counts=self.counts, duration_s=self.ended, end_ns=self.end_ns,
            image_storage="continuous_video_v1" if self.video_storage else "png",
            writer_metrics=self.writer_metrics,
            format_version="franka-continuous-30hz-v1", trial_completed=self.trial_completed,
            error=None if self._error is None else type(self._error).__name__,
            reason=None if self._error is None else str(self._error)))

    def close(self):
        if not self._closed:
            self.capture('operator', 'episode_end', trial_completed=self.trial_completed)
            self.end_ns = time.monotonic_ns()
            self.ended = self.end_ns / 1_000_000_000 - self.started
            with self._lock:
                self._closed = True
            self._queue.put(None)
            for work_queue in self._camera_queues.values():
                work_queue.put(None)
            self._worker.join()
            for worker in self._camera_workers:
                worker.join()
            self._save_status()
        self.check()


def _feedback_worker(recorder, factory, hz, stop):
    """Create, use and close the feedback connection on one dedicated thread."""
    reader = None
    period = 1.0 / hz
    try:
        reader = factory()
        while not stop.is_set():
            started = time.monotonic()
            recorder.add_state(reader.read())
            # Preserve normal cadence, but never catch up with near-zero read gaps.
            finished = time.monotonic()
            deadline = max(started + period, finished + period / 2)
            stop.wait(max(0.0, deadline - time.monotonic()))
    except Exception as error:
        recorder.fail('feedback', error)
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception as error:
                recorder.fail('feedback_cleanup', error)


async def sample_feedback(recorder, robot_call, robot, hz, stop):
    factory_method = getattr(robot, 'recording_reader_factory', None)
    if factory_method is not None:
        thread_stop = threading.Event()
        worker = None
        try:
            factory = await robot_call(factory_method)
            worker = asyncio.create_task(asyncio.to_thread(_feedback_worker, recorder, factory, hz, thread_stop))
            await stop.wait()
        except Exception as error:
            recorder.fail('feedback', error)
        except asyncio.CancelledError:
            recorder.fail('feedback', RuntimeError('Feedback sampling cancelled before recording cleanup'))
            raise
        finally:
            thread_stop.set()
            if worker is not None:
                await asyncio.shield(worker)
        return
    deadline = time.monotonic()
    try:
        while not stop.is_set():
            try:
                observation = await robot_call(robot.get_recording_observation)
                recorder.add_state(observation)
            except Exception as error:
                recorder.fail('feedback', error)
            deadline += 1.0 / hz
            # Do not issue bursts of reads after a slow RPC/action.
            deadline = max(deadline, time.monotonic() + 0.5 / hz)
            try:
                await asyncio.wait_for(stop.wait(), max(0.0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                pass
    except Exception as error:
        recorder.fail('feedback', error)
    except asyncio.CancelledError:
        recorder.fail('feedback', RuntimeError('Feedback sampling cancelled before recording cleanup'))
        raise


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def finalize_package(path):
    """Validate source samples before encoding/copying into the upload dataset."""
    root = shared.episode_window_package(path)
    status = json.loads((root / "recording.json").read_text())
    setup = json.loads((root / "setup.json").read_text())
    arm = root / "arms" / setup["arm_id"]
    errors = []
    run = json.loads((root / 'run.json').read_text())
    if not status["complete"] or not status.get('trial_completed'):
        errors.append("Recording did not complete")
    failure_path = Path(path) / 'roboeval-errors.json'
    if failure_path.exists():
        errors.extend(f"{item['stage']}: {item['reason']}" for item in
                      json.loads(failure_path.read_text(encoding='utf-8'))['errors']
                      if item['stage'] not in {'finalize', 'copy_package'})
    if not run['execution_enabled'] or run['synthetic']:
        errors.append('Not an executed real-robot episode')
    try:
        shared.validate_aperture(setup['gripper_calibration'])
    except ValueError as error:
        errors.append(str(error))
    data = {kind: _rows(arm / (kind + ".jsonl")) for kind in ("state", "command", "policy", "wrist")}
    if setup.get('shared_streams'):
        for row in data['state']:
            for error in diagnostic_errors(row.get('diagnostics')):
                if error not in errors:
                    errors.append(error)
    for kind, rows in data.items():
        if not rows or len(rows) != status["counts"][kind]:
            errors.append("Missing/inconsistent stream: " + kind)
    stamps = [row["timestamp_s"] for row in data["wrist"]]
    if [row['frame_index'] for row in data['wrist']] != list(range(len(stamps))):
        errors.append('A8: wrist frame indices are not contiguous')
    sequences = [row["source_sequence"] for row in data["wrist"]]
    fps = 0.0
    max_gap = None
    if len(stamps) >= 2:
        intervals = np.diff(stamps)
        max_gap = float(intervals.max())
        if np.any(intervals <= 0) or len(set(sequences)) != len(sequences):
            errors.append("Wrist timestamps/sequences repeat or regress")
        else:
            fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        if fps < 15 or max_gap > 1.0 / 15 + 0.001:
            errors.append("A8: unique wrist frames do not meet continuous >=15 fps")
        if stamps[0] > 1.0 / 15 + 0.001 or status["duration_s"] - stamps[-1] > 1.0 / 15 + 0.001:
            errors.append("A8: wrist stream does not cover episode start/end")
    else:
        errors.append("A8: too few wrist frames")
    plan_ids = {row["plan_id"] for row in data["policy"]}
    if len(plan_ids) != len(data['policy']):
        errors.append('A7: duplicate policy plan IDs')
    if any(row["plan_id"] not in plan_ids for row in data["command"]):
        errors.append("A7: a command has no corresponding raw policy output")
    state_stamps = [row['timestamp_s'] for row in data['state']]
    state_gaps = np.diff(state_stamps)
    if len(state_gaps) < 1 or np.any(state_gaps <= 0):
        errors.append('Robot feedback timestamps do not increase')
    feedback_hz = (len(state_gaps) / (state_stamps[-1] - state_stamps[0])
        if len(state_gaps) and np.all(state_gaps > 0) else 0)
    target_hz = float(run['control_hz'])
    if feedback_hz < target_hz * .95 or (len(state_gaps) and state_gaps.max() > 2/target_hz):
        errors.append('Robot feedback rate/gaps do not meet the recorded control-rate budget')
    for prefix in ('robot', 'gripper'):
        try:
            source_stamps = [int(row['source_timestamps'][prefix+'_timestamp_seconds'])*10**9
                + int(row['source_timestamps'][prefix+'_timestamp_nanos']) for row in data['state']]
            if any(b <= a for a,b in zip(source_stamps,source_stamps[1:])):
                errors.append(prefix + ' source feedback is repeated/stale')
        except KeyError:
            errors.append('Missing ' + prefix + ' source feedback timestamps')
    report = dict(complete=False, encoding_verified=False, streams=STREAMS, static=STATIC,
        excluded=["A12", "A13", "B1-B6", "C5-C7"], errors=errors,
        wrist_unique_fps=fps, wrist_max_gap_s=max_gap, counts=status["counts"],
        feedback_hz=feedback_hz, feedback_target_hz=target_hz,
        feedback_acceptance={'minimum_rate_fraction': .95, 'maximum_gap_control_periods': 2},
        feedback_max_gap_s=float(state_gaps.max()) if len(state_gaps) else None,
        source_semantics={"A9": "libfranka tau_J measured link-side torque",
            "A10": "libfranka tau_ext_hat_filtered; model estimate, already low-pass filtered",
            "A11": "Robotiq motor-drive CURRENT register, 0.01 A/count"})
    write_json(root / "validation.json", report)
    if errors:
        raise ValueError("RoboEval package is incomplete: " + "; ".join(errors))
    video = arm / "wrist.mp4"
    # Revalidate cached video against the exact recorded frame clock on every export.
    if not video.exists():
        shared.encode_timestamped_video(arm / "wrist_frames", video, stamps)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(video)]))
    encoded_stamps = [float(frame['best_effort_timestamp_time']) for frame in probe['frames']]
    if len(encoded_stamps) != len(stamps) or not np.allclose(encoded_stamps, np.array(stamps) - stamps[0], rtol=0, atol=3e-6):
        raise ValueError('A8 encoded wrist frame count/timestamps differ from recorded frames')
    report['wrist_video_frame_count'] = len(encoded_stamps)
    report['wrist_video_timestamp_offset_s'] = stamps[0]
    if setup.get('shared_streams'):
        try:
            report.update(shared.finalize_shared(root, status, setup, data))
        except ValueError as error:
            report['errors'].append(str(error))
            write_json(root / 'validation.json', report)
            raise
    report['complete'] = True
    report['encoding_verified'] = True
    write_json(root / 'validation.json', report)
    files = {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*")
             if p.is_file() and not any(part.endswith('_frames') for part in p.parts) and p.name != "manifest.json"}
    write_json(root / "manifest.json", {"schema_version": 1, "files": files})
    return root


def copy_package(source, destination):
    source, destination = Path(source), Path(destination)
    manifest = json.loads((source / "manifest.json").read_text())
    for relative, digest in manifest["files"].items():
        path = source / relative
        if not path.resolve().is_relative_to(source.resolve()) or file_hash(path) != digest:
            raise ValueError("RoboEval package changed before upload export")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(source / "manifest.json", destination / "manifest.json")


def validate_upload(root, run_id):
    """Verify the scoped supplement before entering the existing upload flow."""
    root = Path(root)
    package = root / 'roboeval'
    marker_path = root / 'meta/colosseum.json'
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    from .franka_continuous_export import FORMAT, LEGACY_FORMAT, validate_export
    if marker.get("format_version") in (FORMAT, LEGACY_FORMAT):
        validate_export(root, run_id)
        return
    required = marker.get('roboeval_manifest_sha256')
    if marker.get('roboeval') and not required:
        raise ValueError('RoboEval supplement manifest is missing from the dataset marker')
    if not required and not package.exists():
        return  # Historical datasets remain supported.
    if not required or file_hash(package / 'manifest.json') != required:
        raise ValueError('RoboEval supplement is absent or its manifest changed')
    if json.loads((package / 'run.json').read_text())['episode_id'] != run_id:
        raise ValueError('RoboEval supplement belongs to a different run ID')
    if not json.loads((package / 'validation.json').read_text()).get('complete'):
        raise ValueError('RoboEval supplement failed validation')
    manifest = json.loads((package / 'manifest.json').read_text())
    expected = set(manifest['files']) | {'manifest.json'}
    actual = {p.relative_to(package).as_posix() for p in package.rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError('RoboEval supplement file set changed')
    for relative, digest in manifest['files'].items():
        path = package / relative
        if not path.resolve().is_relative_to(package.resolve()) or file_hash(path) != digest:
            raise ValueError('RoboEval supplement checksum mismatch: ' + relative)
