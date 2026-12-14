"""The Router assigns a robot agent harness: the Client prepares it on the local Policy Server."""
import asyncio

import pytest

from colosseum_client import local_policy
from colosseum_client.client import ColosseumClient
from colosseum_client.llm_credentials import HARNESS_DEADLINE_MS, is_harness_model, local_preparation
from colosseum_client.local_policy import LocalPolicyClient
from colosseum_client.local_protocol import decode_control, encode_control
from colosseum_client.robot_config import RobotClientConfig

# The registrations requested for the Router: one entry per robot type and harness.
SHARED = dict(model_type='llm', url='https://api.anthropic.com/v1', revision='harness-bench-3f04a1e',
              action_space='joint_position', control_hz=30, max_horizon=150)
YAM = ('show-harness', 'uni-agent', 'amp1-basic')
SO101 = ('show-harness', 'uni-agent', 'amp1-basic', 'orah')
REGISTERED = ([('yam', dict(SHARED, name=f'claude-fable-5-2-{h}', action_dim=14)) for h in YAM]
              + [('so101', dict(SHARED, name=f'claude-fable-5-2-{h}', action_dim=6)) for h in SO101])


def config(robot, **extra):
    return RobotClientConfig(url='ws://router', token='token', cameras={}, robot_type=robot,
                             policy_server_url='ws://127.0.0.1:8000', control_hz=30, **extra)


def policy_client(robot, cfg):
    if robot == 'yam':
        return LocalPolicyClient(cfg, 'http://router', robot_type='yam', joint_count=12, has_gripper=True,
                                 control_hz=30, action_spaces={'joint_position': 14})
    return LocalPolicyClient(cfg, 'http://router', robot_type='so101', joint_count=5, control_hz=30,
                             action_spaces={'joint_position': 6})


@pytest.mark.parametrize('robot,model', REGISTERED, ids=[f"{r}-{m['name']}" for r, m in REGISTERED])
async def test_an_assigned_harness_is_prepared_with_the_api_key(robot, model, monkeypatch):
    # An SO-101 rig set to EE control still runs a harness: it always commands joints.
    extra = dict(llm_control_mode='eef_delta_pose') if robot == 'so101' else {}
    cfg = config(robot, llm_api_keys={'anthropic': 'sk-test'}, **extra)
    c = policy_client(robot, cfg)
    preparation = dict(type='prepare', protocol_version=1, run_id='run', preparation_id='p', model=model,
                       test=False, task={'instruction': 'Pick up the connector'})
    sent = {}

    class Router:
        first = True

        async def recv(self):
            if self.first:
                self.first = False
                return encode_control(preparation)
            await asyncio.Event().wait()

        async def send(self, raw):
            pass

    class Policy:
        async def recv(self):
            return encode_control({**preparation, 'type': 'ready', 'control_mode': 'joint_pos',
                                   'internal_action_dim': model['action_dim']})

        async def send(self, raw):
            sent.update(decode_control(raw))

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.Event().wait()

    connections = iter([Router(), Policy()])

    async def connect(*args, **kwargs):
        return next(connections)

    monkeypatch.setattr(local_policy, 'connect', connect)
    try:
        ready = await asyncio.wait_for(c.connect(evaluation_run='run'), 1)
        assert {k: sent['model'][k] for k in model} == model and sent['robot_type'] == robot
        assert sent['api_key'] == 'sk-test'
        assert 'llm_auth' not in sent and 'message' not in sent  # the key, not an account login
        assert ready.control_hz == 30 and ready.max_horizon == 150
        assert list(ready.action_spaces) == ['joint_position']
        assert c.native_control_mode == 'joint_pos'

        deadlines = []

        async def infer(self, observation, *, deadline_ms=1000):
            deadlines.append(deadline_ms)
            raise asyncio.CancelledError

        monkeypatch.setattr(ColosseumClient, 'infer', infer)
        with pytest.raises(asyncio.CancelledError):
            await c.infer(local_policy.pb.Observation(), deadline_ms=30000)
        assert deadlines == [HARNESS_DEADLINE_MS]  # the 30 s default would end the harness run
    finally:
        tasks = [t for t in (c.receiver_task, c.reporting_task, c.heartbeat_task) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_a_harness_without_the_api_key_fails_before_the_robot_moves():
    model = REGISTERED[0][1]
    preparation = {'model': model}
    with pytest.raises(ValueError, match='needs the anthropic API key'):
        local_preparation(preparation, {}, 'ws://127.0.0.1:8000', account_logins={'anthropic': 'claude-code'})


def test_only_harness_names_are_harnesses():
    assert all(is_harness_model(m['name']) for _, m in REGISTERED)
    for name in ('claude-fable-5-2', 'claude-opus-5-5', 'claude-fable-5-2-capx', 'gpt-6-astra', None):
        assert not is_harness_model(name)
    # A plain Claude model keeps using the Claude Code login.
    plain = local_preparation({'model': dict(REGISTERED[0][1], name='claude-fable-5-2')}, {},
                              'ws://127.0.0.1:8000', account_logins={'anthropic': 'claude-code'})
    assert 'api_key' not in plain
