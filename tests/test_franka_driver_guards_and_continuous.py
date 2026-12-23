"""Offline unit tests for Franka driver telemetry, motion guards, and 30Hz continuous alignment."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from colosseum_client import colosseum_pb2 as pb
from colosseum_client.diagnostics import ACTION_EXECUTION_SKIPPED
from colosseum_client.franka_continuous import align
from colosseum_client.franka_roboeval import RoboEvalRecorder
from colosseum_client.g05_motion_guard import G05MotionGuard, execute_g05_guarded_action
from colosseum_client.lingbot_smoothing import make_lingbot_smoother
from colosseum_client.robots.franka import DroidRobot
from colosseum_client.tensors import tensor_from_numpy


class _FakeDroidEnv:
    def __init__(self):
        self.stepped = []
        self.reset_calls = 0

    def get_observation(self):
        img = np.zeros((4, 6, 3), dtype=np.uint8)
        return {
            'image': {'cam1_left': img},
            'robot_state': {
                'joint_positions': np.zeros(7, dtype=np.float32),
                'gripper_position': np.array([0.2], dtype=np.float32),
                'cartesian_position': np.zeros(6, dtype=np.float32),
                'joint_velocities': np.zeros(7, dtype=np.float32),
                'motor_torques_measured': np.zeros(7, dtype=np.float32),
                'gripper_width': np.array([0.05], dtype=np.float32),
                'gripper_state_valid': True,
                'robot_state_error_code': 0,
            },
            'timestamp': {'robot_state': {'read_start': 1, 'robot_timestamp_seconds': 10}},
        }

    def get_state(self):
        obs = self.get_observation()
        return obs['robot_state'], {'robot_timestamp_seconds': 10}

    def step(self, action):
        self.stepped.append(action.copy())

    def reset(self):
        self.reset_calls += 1


def test_droid_robot_telemetry_receipt_reset_and_stop_guard():
    env = _FakeDroidEnv()
    robot = DroidRobot({'head_image': 'cam1'}, image_size=(6, 4), environment=env)
    obs = robot.get_observation()
    assert obs.telemetry['gripper_state_valid'] is True
    assert obs.telemetry['source_timestamps'] == {'robot_timestamp_seconds': 10}

    robot.reset()
    assert env.reset_calls == 1

    action = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32)
    assert robot.execute(action) is None
    assert robot.last_execution_receipt['sent'] is True
    assert robot.last_execution_receipt['submitted_command'][-1] == 1.0

    robot.execution_stop_requested = lambda: True
    assert robot.execute(action) is ACTION_EXECUTION_SKIPPED
    assert len(env.stepped) == 1


def test_g05_guard_and_lingbot_smoother():
    env = _FakeDroidEnv()
    robot = DroidRobot({'head_image': 'cam1'}, image_size=(6, 4), environment=env)
    guard = G05MotionGuard(max_step=0.05, max_speed=0.75, max_interval=0.10)
    raw = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    limited = execute_g05_guarded_action(robot, raw, guard, enabled=True)
    assert limited[0] == pytest.approx(0.05, abs=1e-6)
    robot.execution_stop_requested = lambda: True
    assert execute_g05_guarded_action(robot, raw, guard, enabled=True) is ACTION_EXECUTION_SKIPPED

    smoother = make_lingbot_smoother({
        'url': 'https://huggingface.co/robbyant/lingbot-vla-v2-6b',
        'revision': '11c703bf6a5c1f45b3b69168482da11fdbba53d7',
        'control_hz': 15,
    })
    assert smoother is not None
    smoother.observe(np.zeros(7))
    shaped, details = smoother.shape(raw, now=1.0)
    assert shaped.shape == (8,)
    assert details['max_modification_rad'] > 0


def test_franka_roboeval_add_policy_reads_official_action_plan_fields():
    captured = []
    recorder = object.__new__(RoboEvalRecorder)
    recorder.run_metadata = {'policy': {'url': 'https://huggingface.co/example/m', 'revision': 'a' * 40}}
    recorder._enqueue = lambda kind, value: captured.append((kind, value))

    evidence = {
        'version': 1,
        'source': 'franka_vla',
        'blocks': [{'id': '0', 'values': [[0.0] * 8]}],
        'policy_outputs': {'native.raw': [[0.1] * 8]},
        'checkpoint_metadata': {'checkpoint': 'test-ckpt'},
    }
    plan = pb.ActionPlan(
        plan_id=1,
        start_step=0,
        actions=tensor_from_numpy(np.zeros((1, 8), dtype=np.float32)),
        action_evidence_json=json.dumps(evidence).encode(),
    )
    recorder.add_policy(plan)
    assert len(captured) == 1
    kind, row = captured[0]
    assert kind == 'policy'
    assert 'native.raw' in row['native_outputs']
    assert row['checkpoint']['checkpoint'] == 'test-ckpt'

    plan_raw = pb.ActionPlan(
        plan_id=2,
        start_step=1,
        actions=tensor_from_numpy(np.zeros((1, 8), dtype=np.float32)),
        raw_actions=tensor_from_numpy(np.zeros((1, 8), dtype=np.float32)),
        raw_action_source='model_output_before_action_safety_clipping',
    )
    recorder.add_policy(plan_raw)
    assert len(captured) == 2
    assert 'native.raw_actions' in captured[1][1]['native_outputs']


def test_franka_continuous_align_30hz_causal():
    clock_id = 'clk-1'
    states = [{
        'source_id': i, 'clock_id': clock_id, 'valid': True,
        'received_ns': 100_000_000 + i * 10_000_000,
        'sampled_ns': 100_000_000 + i * 10_000_000,
        'component_sources': {'robot': i},
        'joint_position_rad': [0.0] * 7,
        'gripper_width_m': 0.04,
    } for i in range(10)]
    frames = {
        cam: [{
            'source_id': i, 'clock_id': clock_id, 'valid': True,
            'captured_ns': 90_000_000 + i * 33_333_333,
            'received_ns': 100_000_000 + i * 33_333_333,
            'size': [512, 288],
        } for i in range(4)]
        for cam in ('head_image', 'left_image', 'right_image')
    }
    policies = [{
        'source_id': 1, 'clock_id': clock_id, 'received_ns': 105_000_000,
        'targets': [[0.0] * 8], 'native_outputs': {'native.raw': [[0.0] * 8]},
        'model_identity': {'url': 'https://huggingface.co/example/m', 'revision': 'a' * 40},
    }]
    commands = [{
        'source_id': 0, 'execution_id': 0, 'clock_id': clock_id,
        'result': 'returned', 'send_started_ns': 110_000_000, 'returned_ns': 115_000_000,
        'action_space': 'joint_position', 'command': [0.0] * 8,
    }]
    executions = [{
        'source_id': 0, 'clock_id': clock_id, 'result': 'succeeded', 'sent': True,
        'send_started_ns': 110_000_000, 'completed_ns': 115_000_000, 'event_ns': 116_000_000,
        'action_space': 'joint_position', 'policy_action': [0.0] * 8,
        'policy_source_id': 1, 'chunk_index': 0, 'command_ids': [0],
    }]
    aligned = align(
        states=states, frames=frames, executions=executions, commands=commands,
        policies=policies, end_ns=180_000_000, action_space='joint_position',
        clock_id=clock_id, fps=30,
    )
    assert len(aligned['rows']) >= 2
