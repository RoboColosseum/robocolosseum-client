from __future__ import annotations

import asyncio
import io

import numpy as np
from PIL import Image
import pytest

from colosseum_client import ProtocolError, RobotObservation
from colosseum_client import colosseum_pb2 as pb
from colosseum_client.robot_runner import action_chunk, add_history, protobuf_observation, wait_until_still
from colosseum_client.tensors import tensor_from_numpy, tensor_to_numpy


def test_robot_observation_is_serialized_for_policy():
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    source = RobotObservation(
        images={"head_image": image},
        joints=np.arange(7, dtype=np.float32),
        gripper=np.array([0.5], dtype=np.float32),
        cartesian_position=np.arange(6, dtype=np.float32),
    )

    message = protobuf_observation(source, instruction="pick cube", control_step=12)

    assert message.control_step == 12
    assert message.instruction == "pick cube"
    np.testing.assert_array_equal(tensor_to_numpy(message.state["joint_position"]), source.joints)
    np.testing.assert_array_equal(tensor_to_numpy(message.state["gripper_position"]), [0.5])
    assert message.sensors[0].sensor_id == "head_image"
    assert message.sensors[0].encoding == pb.RAW_RGB
    assert message.sensors[0].data == image.tobytes()


def test_action_chunk_validates_timing_and_dimension():
    plan = pb.ActionPlan(
        start_step=4,
        valid_until_step=5,
        actions=tensor_from_numpy(np.zeros((2, 8), dtype=np.float32)),
    )
    assert action_chunk(plan, control_step=4).shape == (2, 8)

    plan.start_step = 3
    with pytest.raises(ProtocolError, match="starts at step"):
        action_chunk(plan, control_step=4)

    plan.start_step = 4
    plan.actions.CopyFrom(tensor_from_numpy(np.zeros((2, 7), dtype=np.float32)))
    with pytest.raises(ProtocolError, match="shape"):
        action_chunk(plan, control_step=4)


def test_extra_state_and_done_plans():
    source = RobotObservation(
        images={"front_image": np.zeros((2, 3, 3), dtype=np.uint8), "goal_image": np.zeros((2, 3, 3), dtype=np.uint8)},
        joints=np.zeros(0, dtype=np.float32), gripper=np.zeros(0, dtype=np.float32),
        cartesian_position=np.zeros(0, dtype=np.float32),
        extra_state={"navigation_state": np.array([1.23456789012, 2.0], dtype=np.float64)},
    )
    message = protobuf_observation(source, instruction="go", control_step=0)
    assert tensor_to_numpy(message.state["navigation_state"]).dtype == np.float64
    np.testing.assert_array_equal(tensor_to_numpy(message.state["navigation_state"]), [1.23456789012, 2.0])
    assert tensor_to_numpy(message.state["joint_position"]).size == 0
    assert {sensor.sensor_id for sensor in message.sensors} == {"front_image", "goal_image"}
    with pytest.raises(ValueError, match="duplicate observation state joint_position"):
        protobuf_observation(RobotObservation({}, np.zeros(0), np.zeros(0), np.zeros(0), {"joint_position": np.ones(1)}),
                             instruction="go", control_step=0)

    plan = pb.ActionPlan(start_step=4, valid_until_step=4, actions=tensor_from_numpy(np.zeros((1, 2), dtype=np.float32)), done=True)
    assert action_chunk(plan, control_step=4, expected_dim=2).shape == (1, 2)
    plan.actions.CopyFrom(tensor_from_numpy(np.array([[0.1, 0.0]], dtype=np.float32)))
    with pytest.raises(ProtocolError, match="done"):
        action_chunk(plan, control_step=4, expected_dim=2)


def test_add_history_sends_every_state_and_sixteen_frames_per_camera():
    def observation(step):
        return RobotObservation({'head_image': np.full((4, 6, 3), step, np.uint8)}, np.full(12, step, np.float32),
                                np.full(2, step / 100, np.float32), np.empty(0, np.float32))
    message = pb.Observation()
    add_history(message, [observation(step) for step in range(40)])  # 5 steps short of 1.5 s
    states = tensor_to_numpy(message.state['history_joint_position'])
    assert states.shape == (45, 12) and tensor_to_numpy(message.state['history_gripper_position']).shape == (45, 2)
    assert states[:, 0].tolist() == [0] * 5 + list(range(40))
    frames = {sensor.sensor_id: sensor for sensor in message.sensors}
    lags = [45, 42, 39, 37, 34, 31, 28, 25, 23, 20, 17, 14, 11, 8, 6, 3]
    assert list(frames) == [f'head_image_history_{lag}' for lag in lags]
    for lag in lags:
        image = np.asarray(Image.open(io.BytesIO(frames[f'head_image_history_{lag}'].data)))
        assert image.shape == (4, 6, 3) and abs(int(image[0, 0, 0]) - max(0, 40 - lag)) <= 2


@pytest.mark.parametrize('moving, reads', [(3, 9), (100, 60)])
def test_wait_until_still_needs_six_slow_ticks_or_two_seconds(monkeypatch, moving, reads):
    clock = [0.]
    async def sleep(seconds): clock[0] += seconds
    monkeypatch.setattr('colosseum_client.robot_runner.asyncio.sleep', sleep)
    monkeypatch.setattr('colosseum_client.robot_runner.time.monotonic', lambda: clock[0])
    def observation(tick):  # 0.3 rad/s, then still
        return RobotObservation({}, np.full(12, min(tick, moving) * .01, np.float32), np.zeros(2, np.float32),
                                np.empty(0, np.float32))
    ticks = iter(range(1, 200))
    async def observe(): return observation(next(ticks))
    history = []
    current = asyncio.run(wait_until_still(observe, observation(0), history))
    assert next(ticks) == reads + 1
    assert current.joints[0] == pytest.approx(min(reads, moving) * .01)
    assert [round(float(o.joints[0]) * 100) for o in history] == list(range(min(reads, moving)))
