"""adapter_config.camera_fps: 15 FPS lets three YAM cameras share one USB 2 bus."""
import numpy as np
import pytest

from colosseum_client import RobotClientConfig, make_robot
from colosseum_client.robots import yam


def config(**adapter):
    return RobotClientConfig(url='ws://localhost', token='test', robot_type='yam', control_hz=30,
        cameras=dict(zip(yam.CAMERAS, ('top', 'left', 'right'))),
        adapter_config=dict(left_channel='can_left', right_channel='can_right',
                            left_gripper_limits=[0, 1], right_gripper_limits=[0, 1],
                            joint_low=[-3]*12, joint_high=[3]*12, joint_max_step=[.1]*12, **adapter))


@pytest.fixture
def opened(monkeypatch):
    rates = []

    class Camera:
        def __init__(self, serial, timeout, depth=False, *, continuous=False, fps=30):
            rates.append(fps)

        def read(self):
            return np.zeros((480, 640, 3), np.uint8)

        def close(self):
            pass

    class Arm:
        def __init__(self, channel, limits):
            pass

        def get_joint_pos(self):
            return np.r_[np.zeros(6), .5]

        def close(self):
            pass

    monkeypatch.setattr(yam, '_RealSenseCamera', Camera)
    monkeypatch.setattr(yam, '_open_arm', Arm)
    return rates


@pytest.mark.parametrize('adapter, fps', [({}, 30), ({'camera_fps': 30}, 30), ({'camera_fps': 15}, 15)])
def test_camera_fps_applies_to_every_camera(opened, adapter, fps):
    make_robot(config(**adapter)).close()
    assert opened == [fps] * 3


@pytest.mark.parametrize('value', [0, 10, 60, 15.0, '15', True, None])
def test_invalid_camera_fps_opens_no_hardware(opened, value):
    with pytest.raises(ValueError, match='camera_fps must be 15 or 30'):
        make_robot(config(camera_fps=value))
    assert opened == []


def test_continuous_capture_rejects_15_fps(opened):
    class Continuous:  # only the attributes YAMRobot reads before opening hardware
        def __init__(self, base):
            self.__dict__.update({k: getattr(base, k) for k in ('adapter_config', 'cameras', 'control_hz')})
            self.roboeval_state_hz = 200
    with pytest.raises(ValueError, match='requires camera_fps: 30'):
        yam.YAMRobot(Continuous(config(camera_fps=15)))
    assert opened == []
