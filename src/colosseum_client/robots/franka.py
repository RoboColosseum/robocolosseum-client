from __future__ import annotations

from functools import partial
import time
from typing import Any, Mapping, Protocol

import numpy as np
from PIL import Image

from ..robot_interface import Robot, RobotObservation


class _RecordingReader:
    """Own a read-only-use RPC connection entirely on the sampler thread."""

    def __init__(self, ip, convert):
        from droid.misc.server_interface import ServerInterface
        self.connection = ServerInterface(ip_address=ip, launch=False)
        self.convert = convert

    def read(self):
        started = time.time_ns() // 1_000_000
        state, timestamps = self.connection.get_robot_state()
        received_ns = time.monotonic_ns()
        timestamps = dict(timestamps, read_start=started, read_end=time.time_ns() // 1_000_000,
                          received_monotonic_ns=received_ns)
        return self.convert(state, {}, timestamps)

    def close(self):
        self.connection.close()


class RobotEnvironment(Protocol):
    def get_observation(self) -> Mapping[str, Any]: ...

    def step(self, action: np.ndarray) -> Any: ...


class DroidRobot(Robot):
    """Small adapter around DROID/R2D2's RobotEnv."""

    joint_count = 7
    has_gripper = True
    action_dim = 8
    action_space_name = 'joint_position'

    def __init__(
        self,
        cameras: Mapping[str, str],
        *,
        action_space: str = "joint_position",
        image_size: tuple[int, int] = (512, 288),
        environment: RobotEnvironment | None = None,
        camera_backend: str = "zed",
        camera_config: str | None = None,
        do_reset: bool | None = None,
    ) -> None:
        if action_space not in {"joint_position", "joint_velocity", "cartesian_position"}:
            raise ValueError(f"unsupported action space: {action_space}")
        if do_reset is not None and type(do_reset) is not bool:
            raise ValueError("do_reset must be a boolean when explicitly configured")
        if environment is None:
            try:
                from droid.robot_env import RobotEnv
            except ModuleNotFoundError:
                try:
                    from r2d2.robot_env import RobotEnv
                except ModuleNotFoundError as exc:
                    raise RuntimeError("DROID or R2D2 must be installed on the robot computer") from exc
            options: dict[str, Any] = {}
            if camera_backend != "zed" or camera_config is not None:
                options.update(camera_backend=camera_backend, camera_config=camera_config)
            if do_reset is not None:
                options["do_reset"] = do_reset
            environment = RobotEnv(action_space=action_space, gripper_action_space="position", **options)
        self.environment = environment
        self.cameras = dict(cameras)
        self.action_space = action_space
        self.action_space_name = action_space
        self.action_dim = 8 if action_space.startswith("joint") else 7
        self.image_size = image_size
        self.execution_stop_requested = lambda: False
        self.last_execution_receipt: dict[str, Any] | None = None

    def get_observation(self) -> RobotObservation:
        raw = self.environment.get_observation()
        raw_images = raw.get("image")
        robot_state = raw.get("robot_state")
        if not isinstance(raw_images, Mapping) or not isinstance(robot_state, Mapping):
            raise ValueError("RobotEnv observation must contain image and robot_state mappings")

        images: dict[str, np.ndarray] = {}
        for image_name, camera_id in self.cameras.items():
            source = next(
                (value for key, value in raw_images.items() if camera_id in str(key) and "left" in str(key)),
                None,
            )
            if source is None:
                raise ValueError(f"camera {image_name} with ID {camera_id} was not found")
            images[image_name] = self._prepare_image(source)

        return self._state_observation(robot_state, images, raw.get("timestamp", {}).get("robot_state", {}))

    def get_recording_observation(self) -> RobotObservation:
        """Read feedback through the existing connection on the robot executor."""
        state, timestamps = self.environment.get_state()
        return self._state_observation(state, {}, timestamps)

    def recording_reader_factory(self):
        """Capture the address on the owner thread; open no connection here."""
        ip = getattr(getattr(self.environment, '_robot', None), 'ip_address', None)
        if not isinstance(ip, str) or not ip:
            raise RuntimeError('Independent feedback recording requires the DROID server address')
        return partial(_RecordingReader, ip, self._state_observation)

    def _state_observation(self, robot_state: Mapping[str, Any], images: Mapping[str, np.ndarray],
                           timestamps: Mapping[str, Any]) -> RobotObservation:
        joints = self._vector(robot_state, "joint_positions")
        gripper = self._vector(robot_state, "gripper_position")
        cartesian = self._vector(robot_state, "cartesian_position")
        if joints.size != 7:
            raise ValueError(f"DROID must report 7 joint positions, got {joints.size}")
        if gripper.size != 1:
            raise ValueError("DROID must report one gripper position")
        feedback_keys = (
            "joint_velocities", "motor_torques_measured", "motor_torques_external",
            "cartesian_quaternion_wxyz", "gripper_width", "gripper_max_width",
            "gripper_motor_current", "gripper_motor_current_raw",
            "gripper_state_valid", "robot_state_error_code",
            "robot_mode", "robot_current_errors", "robot_last_motion_errors", "robot_diagnostics_valid",
        )
        telemetry: dict[str, Any] = {key: robot_state[key] for key in feedback_keys if key in robot_state}
        telemetry["source_timestamps"] = {
            k: v for k, v in timestamps.items()
            if k not in {"received_monotonic_ns", "read_start", "read_end"}
        }
        telemetry["received_monotonic_ns"] = timestamps.get("received_monotonic_ns")
        return RobotObservation(images, joints, gripper, cartesian, telemetry=telemetry)

    def start_wrist_recording(self, camera_id, callback):
        """Subscribe to the already-open UVC stream without another device handle."""
        camera = self.environment.camera_reader.get_camera(str(camera_id))
        if not hasattr(camera, "subscribe"):
            raise RuntimeError("Continuous RoboEval wrist recording requires the UVC subscriber patch")
        return camera.subscribe(callback)

    def execute(self, action: np.ndarray) -> Any:
        self.last_execution_receipt = None
        command = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if command.size != self.action_dim:
            raise ValueError(
                f"DROID {self.action_space} action must have {self.action_dim} values, got {command.size}"
            )
        if not np.all(np.isfinite(command)):
            raise ValueError("action must contain finite values")
        command[-1] = 1.0 if command[-1] > 0.5 else 0.0
        if self.action_space == "joint_velocity":
            command[:-1] = np.clip(command[:-1], -1.0, 1.0)
        if self.execution_stop_requested():
            from ..diagnostics import ACTION_EXECUTION_SKIPPED
            return ACTION_EXECUTION_SKIPPED
        started_ns = time.monotonic_ns()
        submitted = command.tolist()
        self.environment.step(command)
        self.last_execution_receipt = dict(
            sent=True, result="succeeded",
            send_started_ns=started_ns, completed_ns=time.monotonic_ns(),
            action_space=self.action_space, submitted_command=submitted,
        )
        return None

    def reset(self) -> None:
        """Explicit operator-driven reset; construction adds no extra reset call."""
        self.environment.reset()

    def close(self) -> None:
        close = getattr(self.environment, "close", None)
        if callable(close):
            close()

    def _prepare_image(self, value: Any) -> np.ndarray:
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"camera image must have shape (height, width, >=3), got {image.shape}")
        rgb = np.ascontiguousarray(image[..., :3][..., ::-1], dtype=np.uint8)
        width, height = self.image_size
        return np.asarray(Image.fromarray(rgb).resize((width, height), resample=Image.Resampling.LANCZOS))

    @staticmethod
    def _vector(value: Any, name: str) -> np.ndarray:
        if isinstance(value, Mapping):
            value = value.get(name)
        if value is None:
            raise ValueError(f"RobotEnv robot_state is missing {name}")
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain finite values")
        return vector
