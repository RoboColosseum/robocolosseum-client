"""Apply the requested G05 joint-target limits before original DROID dispatch."""

from __future__ import annotations

import time

import numpy as np


class G05MotionGuard:
    def __init__(self, *, max_step=0.05, max_speed=0.75, max_interval=0.10,
                 max_excursion=None):
        # max_excursion is accepted for existing local trial wrappers. The
        # retired trial-start envelope is deliberately not applied.
        self.max_step = max_step
        self.max_speed = max_speed
        self.max_interval = max_interval
        self.previous_time = None

    def validate_feedback(self, state, timestamps):
        # Match the original Client's joint shape/finite-value requirements.
        # Controller flags, velocities and timestamps add no exit conditions.
        joints = np.asarray(state.get("joint_positions"), dtype=np.float64).reshape(-1)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("DROID must report 7 finite joint positions")
        return joints

    def constrain(self, raw_action, current_joints, *, now=None):
        raw = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        current = np.asarray(current_joints, dtype=np.float64).reshape(-1)
        if raw.shape != (8,) or current.shape != (7,):
            raise ValueError("G05 requires 8D action and 7D joint state")
        if not np.isfinite(raw).all() or not np.isfinite(current).all():
            raise ValueError("G05 requires finite action and joint state")

        timestamp = time.monotonic() if now is None else now
        interval = (self.max_interval if self.previous_time is None else
                    min(max(timestamp - self.previous_time, 0.0), self.max_interval))
        step_limit = min(self.max_step, self.max_speed * interval)
        limited = raw.copy()
        limited[:7] = current + np.clip(raw[:7] - current, -step_limit, step_limit)
        self.previous_time = timestamp
        return limited.astype(np.float32)


def execute_g05_guarded_action(robot, raw_action, guard, enabled=True):
    if not enabled:
        return np.asarray(raw_action, dtype=np.float32)
    state, timestamps = robot.environment.get_state()
    current = guard.validate_feedback(state, timestamps)
    limited = guard.constrain(raw_action, current)
    sent = robot.execute(limited)
    from .diagnostics import ACTION_EXECUTION_SKIPPED
    if sent is ACTION_EXECUTION_SKIPPED:
        return ACTION_EXECUTION_SKIPPED
    return limited
