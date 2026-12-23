"""LingBot target smoothing using existing observations; no extra robot reads."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    control_hz: int
    max_target_speed_rad_s: float = 0.3
    max_target_accel_rad_s2: float = 1.0


def make_lingbot_smoother(model):
    if (model.get('url'), model.get('revision')) != (
        'https://huggingface.co/robbyant/lingbot-vla-v2-6b',
        '11c703bf6a5c1f45b3b69168482da11fdbba53d7',
    ):
        return None
    return JointTargetLimiter(Profile(control_hz=model['control_hz']))


class JointTargetLimiter:
    def __init__(self, profile):
        self.profile = profile
        self.position = None
        self.velocity = np.zeros(7)
        self.last_time = None
        self.steps = 0  # audit index, NOT an execution budget guard

    def observe(self, joints):
        # Use the existing Client's already-validated first observation. Later
        # observations never reset the command history at a chunk boundary.
        if self.position is None:
            self.position = np.asarray(joints, dtype=np.float64).copy()

    def shape(self, action, *, now):
        # Same input semantics as original DroidRobot.execute. In particular,
        # flatten the action and do not add a [0,1] gripper range restriction.
        target = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if target.size != 8:
            raise ValueError(f'DROID joint_position action must have 8 values, got {target.size}')
        if not np.all(np.isfinite(target)):
            raise ValueError('action must contain finite values')
        p = self.profile
        period = 1 / p.control_hz
        initial = self.last_time is None
        elapsed = period if initial else now - self.last_time
        dt = min(period, max(0., elapsed))
        gap = not initial and elapsed > 2 * period
        previous = self.position.copy()
        prior_velocity = np.zeros(7) if initial or gap else self.velocity.copy()
        command = target.copy()
        if dt > 0:
            dv = p.max_target_accel_rad_s2 * dt
            low_v = np.maximum(-p.max_target_speed_rad_s, prior_velocity - dv)
            high_v = np.minimum(p.max_target_speed_rad_s, prior_velocity + dv)
            error = target[:7].astype(np.float64) - previous
            braking_speed = np.sqrt(dv * dv + 2 * p.max_target_accel_rad_s2 * np.abs(error)) - dv
            desired_velocity = np.sign(error) * braking_speed
            velocity = np.clip(desired_velocity, low_v, high_v)
            command[:7] = previous + velocity * dt
            velocity = (command[:7].astype(np.float64) - previous) / dt
            acceleration = (velocity - prior_velocity) / dt
        else:
            command[:7] = previous
            velocity, acceleration = prior_velocity, np.zeros(7)
        details = {
            'control_step': self.steps,
            'raw_action': target.tolist(),
            'limited_action': command.tolist(),
            'previous_target': previous.tolist(),
            'previous_virtual_velocity': prior_velocity.tolist(),
            'virtual_velocity': velocity.tolist(),
            'virtual_acceleration': acceleration.tolist(),
            'effective_dt_s': dt,
            'elapsed_s': elapsed,
            'gap_velocity_restart': gap,
            'command_monotonic': now,
            'changed_joints': (np.abs(command[:7]-target[:7]) > 1e-6).tolist(),
            'max_modification_rad': float(np.max(np.abs(command[:7]-target[:7]))),
        }
        self.position = command[:7].astype(np.float64)
        self.velocity = velocity
        self.last_time = now
        self.steps += 1
        return command, details
