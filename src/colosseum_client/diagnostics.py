"""Robot I/O helpers shared by evaluation and inference-only runners."""

import logging
import sys


# GUI stop guards return this only when the execution call was skipped.
# None remains a valid result from legacy robot execute methods.
ACTION_EXECUTION_SKIPPED = object()


class ActionSkipped(RuntimeError):
    """No action was submitted because the operator stopped the trial."""


async def close_resources(resources):
    """Attempt every cleanup; preserve a pending error or raise the first close error."""
    original = sys.exc_info()[1]
    first_error = None
    for label, close in resources:
        try:
            await close()
        except Exception as exc:
            # Exception text can contain credentials or signed URLs.
            logging.getLogger(__name__).warning('%s cleanup failed (%s)', label, type(exc).__name__)
            if first_error is None:
                first_error = exc
    if original is None and first_error is not None:
        raise first_error


def read_observation(robot, step, phase):
    return robot.get_observation()


def execute_robot_action(robot, action, step, enabled=True):
    if enabled:
        return robot.execute(action)


async def execute_robot_action_async(robot, action, step, robot_call, enabled=True):
    if not enabled:
        return None
    execute = getattr(robot, 'execute_async', None)
    try:
        if execute is not None:
            return await execute(action, robot_call)
        return await robot_call(execute_robot_action, robot, action, step, True)
    except ActionSkipped:
        return ACTION_EXECUTION_SKIPPED
