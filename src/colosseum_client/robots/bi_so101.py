"""Bimanual SO-ARM101: two LeRobot SO-101 followers driven as one robot.

Each arm is a full SO101Robot (robots/so101.py), so the Feetech connection retries,
camera recovery, start poses, return to start and torque release are the single-arm
driver's. Actions and state follow LeRobot's bi_so_follower order: the left arm's
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll in degrees and its
gripper opening in [0, 100], then the same six for the right arm. Observations keep
the ten joints and the two grippers separate.

The calibration ids are ``<robot_id>_left`` and ``<robot_id>_right``: the files
``lerobot-calibrate --robot.type=bi_so_follower --robot.id=<robot_id>`` writes. In
LeRobot 0.6 both the single-arm and the bimanual follower keep them in the
``robots/so_follower`` calibration directory, so the default directory finds them.
"""
from dataclasses import replace
import logging

import numpy as np

from ..robot_interface import Robot, RobotObservation
from .so101 import GRIPPER_RANGE, MOTORS, SO101Robot, _vector

log = logging.getLogger(__name__)
SIDES = ('left', 'right')
# LeRobot bi_so_follower feature names, in action and state order.
NAMES = tuple(f'{side}_{motor}' for side in SIDES for motor in MOTORS)
# Settings copied unchanged to both arms.
_SHARED = ('calibration_dir', 'camera_width', 'camera_height', 'camera_fps', 'max_relative_target',
           'return_to_start', 'return_step_deg')
_ALLOWED = {'left_port', 'right_port', 'robot_id', 'right_cameras', 'camera_types', 'start_poses',
            *(f'{side}_joint_{end}' for side in SIDES for end in ('low', 'high')), *_SHARED}


class BiSO101Robot(Robot):
    robot_name = 'BiSO101'
    joint_count = 10
    has_gripper = True
    action_dim = 12
    action_space_name = 'joint_position'

    def __init__(self, config):
        settings = dict(config.adapter_config)
        if settings.keys() - _ALLOWED:
            raise ValueError(f'Unknown bimanual SO101 settings: {sorted(settings.keys() - _ALLOWED)}')
        robot_id = settings.get('robot_id')
        ports = {side: settings.get(f'{side}_port') for side in SIDES}
        if any(not isinstance(v, str) or not v.strip() for v in (robot_id, *ports.values())):
            raise ValueError('Bimanual SO101 requires left_port, right_port and robot_id '
                             '(the LeRobot bi_so_follower calibration id)')
        if ports['left'] == ports['right']:
            raise ValueError('Bimanual SO101 requires a different serial port for each arm')
        if not config.cameras or len(set(config.cameras.values())) != len(config.cameras):
            raise ValueError('Bimanual SO101 requires distinct camera IDs')
        right_roles = settings.get('right_cameras', ['right_image'])
        if (not isinstance(right_roles, list) or len(set(right_roles)) != len(right_roles)
                or set(right_roles) - set(config.cameras)):
            raise ValueError('right_cameras must list configured camera roles')
        # The right arm opens its own cameras; every other camera opens with the left arm,
        # as LeRobot's bi_so_follower opens its top-level cameras.
        roles = {'right': [role for role in config.cameras if role in right_roles]}
        roles['left'] = [role for role in config.cameras if role not in right_roles]
        for side in SIDES:
            if not roles[side]:
                raise ValueError(f'Bimanual SO101 needs at least one camera on the {side} arm '
                                 '(set right_cameras)')
        camera_types = settings.get('camera_types', {})
        if (not isinstance(camera_types, dict) or camera_types.keys() - set(config.cameras)
                or set(camera_types.values()) - {'realsense', 'opencv'}):
            raise ValueError('camera_types must map configured camera roles to realsense or opencv')
        start_poses = settings.get('start_poses', {})
        if not isinstance(start_poses, dict) or any(not isinstance(key, str) or not key for key in start_poses):
            raise ValueError('start_poses must map a model runtime_profile, subfolder or URL to twelve values')
        start_poses = {key: _vector(pose, 12, f'start_poses[{key!r}]') for key, pose in start_poses.items()}
        # Check both arms' limits and start poses before either arm is powered.
        for index, side in enumerate(SIDES):
            low = _vector(settings.get(f'{side}_joint_low'), 5, f'{side}_joint_low')
            high = _vector(settings.get(f'{side}_joint_high'), 5, f'{side}_joint_high')
            if np.any(low >= high):
                raise ValueError(f'Bimanual SO101 requires {side}_joint_low < {side}_joint_high in degrees')
            for key, pose in start_poses.items():
                arm = pose[6 * index:6 * index + 6]
                if (np.any(arm[:5] < low) or np.any(arm[:5] > high)
                        or not GRIPPER_RANGE[0] <= arm[5] <= GRIPPER_RANGE[1]):
                    raise ValueError(f'start_poses[{key!r}] is outside the {side} arm joint limits')
        self.arms, self.closed = {}, False
        try:
            for index, side in enumerate(SIDES):
                arm_settings = {
                    'port': ports[side], 'robot_id': f'{robot_id}_{side}',
                    'joint_low': settings.get(f'{side}_joint_low'),
                    'joint_high': settings.get(f'{side}_joint_high'),
                    'camera_types': {role: kind for role, kind in camera_types.items() if role in roles[side]},
                    'start_poses': {key: pose[6 * index:6 * index + 6].tolist() for key, pose in start_poses.items()},
                    **{key: settings[key] for key in _SHARED if key in settings},
                }
                arm_config = replace(config, robot_type='so101', adapter_config=arm_settings,
                                     cameras={role: config.cameras[role] for role in roles[side]})
                try:
                    self.arms[side] = SO101Robot(arm_config)
                except ValueError as exc:
                    raise ValueError(f'{side} arm: {exc}') from exc
        except BaseException:
            try:
                self.close()
            except Exception:
                log.exception('Bimanual SO101 initialization cleanup failed')
            raise

    def get_observation(self):
        if self.closed:
            raise RuntimeError('Bimanual SO101 is closed')
        left, right = (self.arms[side].get_observation() for side in SIDES)
        return RobotObservation({**left.images, **right.images},
                                np.concatenate([left.joints, right.joints]).astype(np.float32),
                                np.concatenate([left.gripper, right.gripper]).astype(np.float32),
                                np.empty(0, dtype=np.float32))

    def execute(self, action):
        if self.closed:
            raise RuntimeError('Bimanual SO101 is closed')
        # Validate the whole command before either arm moves.
        value = _vector(action, 12, 'Bimanual SO101 action')
        self.arms['left'].execute(value[:6])
        self.arms['right'].execute(value[6:])

    def prepare_for_model(self, model):
        """Move both arms to the start pose configured for the assigned model, if any."""
        if self.closed:
            raise RuntimeError('Bimanual SO101 is closed')
        matched = [self.arms[side].prepare_for_model(model) for side in SIDES]
        return matched[0]

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        # Each arm returns to its start pose and releases torque, even when the other failed.
        for side in SIDES:
            arm = self.arms.get(side)
            if arm is None:
                continue
            try:
                arm.close()
            except Exception as exc:
                log.error('Bimanual SO101 %s arm shutdown failed: %s', side, exc)
                errors.append(exc)
        if errors:
            raise RuntimeError('Bimanual SO101 shutdown failed') from errors[0]

