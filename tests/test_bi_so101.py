import json
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from colosseum_client import RobotClientConfig, make_robot
from colosseum_client import adapters
from colosseum_client.droid_robot import RobotObservation
from colosseum_client.lerobot_export import BI_SO101_NAMES, export_trial
from colosseum_client.recording import TrialRecorder
from colosseum_client.robots import bi_so101, so101

LOW, HIGH = [-100, -100, -100, -100, -170], [100, 100, 100, 100, 170]
CAMERAS = {'head_image': '123456789012', 'left_image': '/dev/video0', 'right_image': '/dev/video2'}


def config(cameras=CAMERAS, **settings):
    return RobotClientConfig(url='ws://localhost', token='test', robot_type='bi_so101', control_hz=30,
        image_width=4, image_height=2, cameras=dict(cameras),
        adapter_config={'left_port': '/dev/ttyACM0', 'right_port': '/dev/ttyACM1', 'robot_id': 'bimanual',
                        'left_joint_low': LOW, 'left_joint_high': HIGH,
                        'right_joint_low': LOW, 'right_joint_high': HIGH, **settings})


@pytest.fixture
def hardware(monkeypatch):
    opened = []

    class Follower:
        def __init__(self, port, robot_id, calibration_dir, cameras, max_relative_target):
            self.arguments = (port, robot_id, calibration_dir, max_relative_target)
            self.cameras, self.commands, self.disconnected = cameras, [], 0
            base = 10. * len(opened)
            self.position = np.array([1., 2., 3., 4., 5., 40.]) + base
            self.config = SimpleNamespace(num_read_retries=0)
            self.bus = SimpleNamespace(sync_read=lambda _, num_retry: dict(zip(so101.MOTORS, self.position)))
            opened.append(self)
        def get_observation(self):
            raw = {f'{motor}.pos': value for motor, value in zip(so101.MOTORS, self.position)}
            for role in self.cameras:
                raw[role] = np.full((2, 4, 3), len(role), np.uint8)
            return raw
        def send_action(self, action):
            self.commands.append([action[f'{motor}.pos'] for motor in so101.MOTORS])
            self.position = np.asarray(self.commands[-1])
        def disconnect(self):
            self.disconnected += 1

    monkeypatch.setattr(so101, '_open_follower', Follower)
    monkeypatch.setattr(so101.time, 'sleep', lambda _: None)
    return opened


def test_two_arms_use_bimanual_calibration_ids_and_split_cameras(hardware):
    robot = make_robot(config(max_relative_target=20, calibration_dir='/calib'))
    assert isinstance(robot, bi_so101.BiSO101Robot)
    left, right = hardware
    assert left.arguments == ('/dev/ttyACM0', 'bimanual_left', '/calib', 20.0)
    assert right.arguments == ('/dev/ttyACM1', 'bimanual_right', '/calib', 20.0)
    # The scene camera opens with the left arm, as bi_so_follower's top-level cameras do.
    assert set(left.cameras) == {'head_image', 'left_image'} and set(right.cameras) == {'right_image'}
    assert left.cameras['head_image'][0] == 'realsense' and right.cameras['right_image'][0] == 'opencv'
    assert (robot.joint_count, robot.action_dim, robot.action_space_name) == (10, 12, 'joint_position')


def test_observation_and_action_follow_bi_so_follower_order(hardware):
    robot = make_robot(config())
    obs = robot.get_observation()
    np.testing.assert_allclose(obs.joints, [1, 2, 3, 4, 5, 11, 12, 13, 14, 15])
    np.testing.assert_allclose(obs.gripper, [40, 50])
    assert obs.joints.dtype == obs.gripper.dtype == np.float32 and obs.cartesian_position.size == 0
    assert set(obs.images) == set(CAMERAS) and obs.images['right_image'].shape == (2, 4, 3)
    robot.execute(np.arange(12, dtype=np.float32) + 1)
    assert hardware[0].commands == [[1, 2, 3, 4, 5, 6]]
    assert hardware[1].commands == [[7, 8, 9, 10, 11, 12]]


@pytest.mark.parametrize('action', [np.zeros(6), np.zeros(14), [0] * 11 + [float('nan')]])
def test_invalid_action_moves_neither_arm(hardware, action):
    robot = make_robot(config())
    with pytest.raises(ValueError, match='12 finite'):
        robot.execute(action)
    assert not hardware[0].commands and not hardware[1].commands


def test_each_arm_is_clamped_to_its_own_limits(hardware):
    robot = make_robot(config(right_joint_low=[-10] * 5, right_joint_high=[10] * 5))
    robot.execute([150, 0, 0, 0, 0, 120, 150, 0, 0, 0, 0, -5])
    assert hardware[0].commands == [[100, 0, 0, 0, 0, 100]]
    assert hardware[1].commands == [[10, 0, 0, 0, 0, 0]]


def test_close_returns_both_arms_and_releases_even_if_one_fails(hardware):
    robot = make_robot(config())
    robot.execute([11, 2, 3, 4, 5, 40, 21, 12, 13, 14, 15, 50])
    def fail(_):
        raise RuntimeError('bus lost')
    hardware[0].send_action = fail
    with pytest.raises(RuntimeError, match='Bimanual SO101 shutdown failed'):
        robot.close()
    robot.close()
    assert hardware[0].disconnected == hardware[1].disconnected == 1
    np.testing.assert_allclose(hardware[1].commands[-1], [11, 12, 13, 14, 15, 50])
    with pytest.raises(RuntimeError, match='closed'):
        robot.get_observation()


def test_right_arm_failure_releases_left_arm(hardware, monkeypatch):
    original = so101._open_follower
    def open_follower(port, *args):
        if port == '/dev/ttyACM1':
            raise RuntimeError("SO101 'bimanual_right' is not calibrated")
        return original(port, *args)
    monkeypatch.setattr(so101, '_open_follower', open_follower)
    with pytest.raises(RuntimeError, match='bimanual_right'):
        make_robot(config())
    assert len(hardware) == 1 and hardware[0].disconnected == 1


def test_start_poses_are_split_per_arm(hardware):
    pose = [0, -30, 30, 50, 0, 10, 0, -20, 20, 40, 0, 20]
    robot = make_robot(config(start_poses={'g05-bi-so101': pose}, return_step_deg=10))
    assert robot.prepare_for_model({'runtime_profile': 'g05-bi-so101'}) == 'g05-bi-so101'
    np.testing.assert_allclose(hardware[0].commands[-1], pose[:6])
    np.testing.assert_allclose(hardware[1].commands[-1], pose[6:])
    assert robot.prepare_for_model({'runtime_profile': 'other'}) is None


@pytest.mark.parametrize('settings, message', [
    ({'port': '/dev/ttyACM0'}, 'Unknown bimanual SO101 settings'),
    ({'right_port': '/dev/ttyACM0'}, 'different serial port'),
    ({'robot_id': ''}, 'robot_id'),
    ({'right_cameras': ['wrist']}, 'right_cameras'),
    ({'right_cameras': []}, 'at least one camera on the right arm'),
    ({'camera_types': {'right_image': 'usb'}}, 'camera_types'),
    ({'start_poses': {'x': [0] * 6}}, '12 finite'),
    ({'right_joint_low': [0] * 4}, 'right_joint_low must contain 5'),
    ({'right_joint_high': [-200] * 5}, 'right_joint_low < right_joint_high'),
    ({'start_poses': {'x': [0] * 11 + [101]}}, 'outside the right arm'),
])
def test_invalid_settings_fail_before_any_arm_opens(hardware, settings, message):
    with pytest.raises(ValueError, match=message):
        make_robot(config(**settings))
    assert not hardware


def test_synthetic_robot_has_the_bimanual_contract():
    cfg = RobotClientConfig(url='ws://localhost', token='test', robot_type='bi_so101', test=True, control_hz=30,
                            cameras=dict.fromkeys(CAMERAS, 'dummy'))
    robot = make_robot(cfg)
    assert isinstance(robot, adapters.TestRobot)
    assert adapters.remote_test_contract(cfg) == {'action_space': 'joint_position', 'action_dim': 12}
    robot.configure_model({'action_space': 'joint_position', 'action_dim': 12})
    robot.execute(np.arange(12, dtype=np.float32))
    obs = robot.get_observation()
    np.testing.assert_allclose(obs.joints, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
    np.testing.assert_allclose(obs.gripper, [5, 11])
    assert obs.cartesian_position.size == 0 and set(obs.images) == set(CAMERAS)
    with pytest.raises(ValueError, match='12-D'):
        robot.configure_model({'action_space': 'joint_position', 'action_dim': 14})


def test_export_uses_bi_so_follower_names(tmp_path):
    recorder = TrialRecorder(tmp_path, list(CAMERAS))
    obs = RobotObservation({c: np.zeros((24, 32, 3), np.uint8) for c in recorder.cameras},
                           np.arange(10, dtype=np.float32), np.array([40., 60.]), np.empty(0))
    recorder.add(obs, np.arange(12) + .5)
    recorder.close()
    output = export_trial(tmp_path, recorder.cameras, fps=30, robot_type='bi_so101', task='fold', metadata={})
    info = json.loads((output / 'meta/info.json').read_text())
    table = pq.read_table(output / 'data/chunk-000/file-000.parquet').to_pydict()
    assert table['observation.state'][0] == [0, 1, 2, 3, 4, 40, 5, 6, 7, 8, 9, 60]
    assert table['action'][0] == [x + .5 for x in range(12)]
    names = info['features']['observation.state']['names']
    assert names == list(BI_SO101_NAMES) == info['features']['action']['names']
    assert names[0] == 'left_shoulder_pan.pos' and names[5] == 'left_gripper.pos' and names[11] == 'right_gripper.pos'
    assert 'observation.cartesian_position' not in info['features']


def test_export_rejects_a_single_arm_recording(tmp_path):
    recorder = TrialRecorder(tmp_path, ['head_image'])
    obs = RobotObservation({'head_image': np.zeros((24, 32, 3), np.uint8)},
                           np.arange(5, dtype=np.float32), np.array([40.]), np.empty(0))
    recorder.add(obs, np.arange(6))
    recorder.close()
    with pytest.raises(ValueError, match='10 joints, 2 grippers and 12-D'):
        export_trial(tmp_path, recorder.cameras, fps=30, robot_type='bi_so101', task='fold', metadata={})


def test_local_mode_announces_the_bimanual_contract(tmp_path, monkeypatch):
    import asyncio
    from colosseum_client import evaluation as evaluation_module, local_policy
    from colosseum_client.local_policy import ProtocolError
    seen = {}

    class Client:
        def __init__(self, config, api_base, **kwargs):
            seen.update(kwargs)
        async def connect(self, **kwargs):
            raise ProtocolError('stop after construction')
        async def close(self):
            return None

    monkeypatch.setattr(local_policy, 'LocalPolicyClient', Client)
    cfg = RobotClientConfig(url='ws://unused', token='unused', cameras={}, robot_type='bi_so101',
                            policy_server_url='ws://unused', recording=False)
    assignment = {'inference_mode': 'local', 'task': {'instruction': 'fold', 'cameras': [], 'max_steps': 1}}
    with pytest.raises(ProtocolError):
        asyncio.run(evaluation_module.run_trial(cfg, assignment, {'id': 'run'}, tmp_path, None,
                                                robot_factory=lambda *a, **k: pytest.fail('no robot yet'),
                                                confirm_live=lambda *a: True))
    assert seen['robot_type'] == 'bi_so101' and seen['joint_count'] == 10
    assert seen['action_spaces'] == {'joint_position': 12}
