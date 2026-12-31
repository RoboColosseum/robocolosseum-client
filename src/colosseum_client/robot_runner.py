from __future__ import annotations

import asyncio
import io
import time

import numpy as np

from . import colosseum_pb2 as pb
from .client import ColosseumClient, ProtocolError
from .robots.franka import DroidRobot
from .robot_interface import RobotObservation
from .diagnostics import read_observation, execute_robot_action
from .robot_config import RobotClientConfig
from .tensors import tensor_from_numpy, tensor_to_numpy


def _jpeg(rgb: np.ndarray, quality: int) -> bytes:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def protobuf_observation(
    observation: RobotObservation,
    *,
    instruction: str,
    control_step: int,
    image_encoding: str = "raw",
    jpeg_quality: int = 85,
) -> pb.Observation:
    if image_encoding not in ('raw', 'raw_rgb', 'jpeg', 'png'):
        raise ValueError('image_encoding must be raw, raw_rgb, jpeg or png')
    message = pb.Observation(
        robot_time_ns=time.time_ns(),
        control_step=control_step,
        instruction=instruction,
    )
    message.state["joint_position"].CopyFrom(tensor_from_numpy(observation.joints))
    message.state["gripper_position"].CopyFrom(tensor_from_numpy(observation.gripper))
    message.state["cartesian_position"].CopyFrom(
        tensor_from_numpy(observation.cartesian_position)
    )
    for key, value in observation.extra_state.items():
        if key in message.state:
            raise ValueError(f"duplicate observation state {key}")
        message.state[key].CopyFrom(tensor_from_numpy(np.asarray(value)))
    capture_time_ns = time.time_ns()
    if image_encoding == 'png':
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        def encode(item):
            image_id, image = item
            rgb = np.ascontiguousarray(image, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f'{image_id} must have RGB shape (height, width, 3)')
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format='PNG', compress_level=1)
            return image_id, rgb.shape[1], rgb.shape[0], buffer.getvalue()
        # PNG's native compression releases the GIL. Three independent images
        # can compress concurrently without changing their pixels or order.
        with ThreadPoolExecutor(max_workers=min(3, max(1, len(observation.images)))) as pool:
            for image_id, width, height, data in pool.map(encode, observation.images.items()):
                message.sensors.add(sensor_id=image_id, encoding=pb.PNG,
                    capture_time_ns=capture_time_ns, width=width, height=height, data=data)
        return message
    for image_id, image in observation.images.items():
        rgb = np.ascontiguousarray(image, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"{image_id} must have RGB shape (height, width, 3)")
        frame = message.sensors.add(
            sensor_id=image_id,
            encoding=pb.JPEG if image_encoding == "jpeg" else pb.RAW_RGB,
            capture_time_ns=capture_time_ns,
            width=rgb.shape[1],
            height=rgb.shape[0],
        )
        frame.data = _jpeg(rgb, jpeg_quality) if image_encoding == "jpeg" else rgb.tobytes()
    return message


# 1.5 s at 30 Hz: every arm state, and 16 evenly spaced frames per camera.
HISTORY_STEPS = 45
HISTORY_FRAME_LAGS = tuple(int(n * HISTORY_STEPS / 16 + .5) for n in range(16, 0, -1))


def add_history(message: pb.Observation, past, jpeg_quality: int = 85) -> None:
    """Add the last 1.5 s to an observation, for a Policy Server that asks for history.

    ``past`` holds one observation per executed control step, oldest first. States go
    out as (45, n) tensors, frames as JPEG sensors ``<camera>_history_<steps ago>``.
    Time is counted in control steps because the arms hold still while a request is
    pending. The first observation stands in for steps before the trial started.
    """
    past = [past[0]] * (HISTORY_STEPS - len(past)) + list(past)
    message.state["history_joint_position"].CopyFrom(tensor_from_numpy(np.stack([o.joints for o in past])))
    message.state["history_gripper_position"].CopyFrom(tensor_from_numpy(np.stack([o.gripper for o in past])))
    for lag in HISTORY_FRAME_LAGS:
        for name, rgb in past[-lag].images.items():
            message.sensors.add(sensor_id=f"{name}_history_{lag}", encoding=pb.JPEG,
                                width=rgb.shape[1], height=rgb.shape[0], data=_jpeg(rgb, jpeg_quality))


async def wait_until_still(observe, current, history):
    """Return the observation to request with, once the arms stand still.

    Optimist's own client does this before every request: slower than 0.05 rad/s for 6
    ticks in a row, or 2 s at most. Ticks in which the arms still move join the history.
    """
    still = 0
    for _ in range(60):
        started = time.monotonic()
        await asyncio.sleep(1 / 30)
        previous, current = current, await observe()
        speed = np.abs(current.joints - previous.joints).max() / (time.monotonic() - started)
        if speed > .05:
            history.append(previous)
            still = 0
        else:
            still += 1
            if still == 6:
                break
    return current


def action_chunk(plan: pb.ActionPlan, *, control_step: int, expected_dim: int = 8) -> np.ndarray:
    actions = tensor_to_numpy(plan.actions)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != expected_dim:
        raise ProtocolError(f"policy action chunk must have shape (horizon, {expected_dim}), got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ProtocolError("policy action chunk contains non-finite values")
    if getattr(plan, "done", False) and np.any(actions != 0):
        raise ProtocolError("a done action plan must contain only zero actions")
    if plan.start_step != control_step:
        raise ProtocolError(
            f"policy action starts at step {plan.start_step}, expected {control_step}"
        )
    if plan.valid_until_step < control_step + len(actions) - 1:
        raise ProtocolError("policy action chunk expires before its final action")
    return np.asarray(actions, dtype=np.float32)


async def run_robot(
    config: RobotClientConfig,
    instruction: str,
    *,
    robot: DroidRobot | None = None,
    max_control_steps: int | None = None,
    execute_action: bool = True,
) -> None:
    if robot is None and (config.test or config.robot_type != 'franka'):
        raise ValueError('--inference-only currently supports real franka only; use evaluation mode for other adapters or test: true')
    robot = robot or DroidRobot(
        config.cameras,
        action_space="joint_position",
        image_size=(config.image_width, config.image_height),
    )
    client = ColosseumClient(
        config.url,
        config.token,
        client_id="",
        robot_type="franka",
        joint_count=7,
        has_gripper=True,
        control_hz=config.control_hz,
        action_spaces={"joint_position": 8},
        ping_interval=config.policy_ping_interval,
        ping_timeout=config.policy_ping_timeout,
    )
    control_step = 0
    period = 1.0 / config.control_hz
    try:
        metadata = await client.connect()
        if "joint_position" not in metadata.action_spaces:
            raise ProtocolError("matched policy does not support joint_position actions")
        print(
            f"connected client={client.client_id} policy={client.policy_id} "
            f"session={client.session_id}"
        )
        print(f'Action execution: {"enabled" if execute_action else "disabled"}.', flush=True)
        while max_control_steps is None or control_step < max_control_steps:
            current = read_observation(robot, control_step, 'before_inference')
            request = protobuf_observation(
                current,
                instruction=instruction,
                control_step=control_step,
                image_encoding=config.image_encoding,
                jpeg_quality=config.jpeg_quality,
            )
            plan = await client.infer(request, deadline_ms=config.deadline_ms)
            actions = action_chunk(plan, control_step=control_step)
            print(f'Received action chunk at step {control_step}: {len(actions)} actions (execution {"enabled" if execute_action else "skipped"}).', flush=True)

            for action in actions:
                if max_control_steps is not None and control_step >= max_control_steps:
                    break
                started = time.monotonic()
                execute_robot_action(robot, action, control_step, execute_action)
                control_step += 1
                remaining = period - (time.monotonic() - started)
                if remaining > 0:
                    await asyncio.sleep(remaining)
    finally:
        try:
            await client.close()
        finally:
            robot.close()
