"""Offline A/B pairs from the local Policy Server config, with and without its LLM policies."""
import asyncio
import importlib.util
import json
import secrets
from pathlib import Path

import pytest
import yaml

from colosseum_client.llm_credentials import local_preparation
from colosseum_client.local_protocol import decode_control
from colosseum_client.robot_config import RobotClientConfig

SERVER = {'models': [
    {'name': 'g05', 'model_type': 'vla', 'url': 'https://huggingface.co/x/g05', 'revision': 'a' * 40,
     'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 50,
     'endpoint': 'ws://127.0.0.1:8202'},
    {'name': 'pi05', 'model_type': 'vla', 'url': 'https://huggingface.co/x/pi05', 'revision': 'b' * 40,
     'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 50,
     'endpoint': 'ws://127.0.0.1:8203'},
    {'name': 'claude-opus-5-5-show-harness', 'model_type': 'llm', 'url': 'https://api.anthropic.com/v1',
     'revision': 'harness-bench-3f04a1e', 'action_space': 'joint_position', 'action_dim': 14,
     'control_hz': 30, 'max_horizon': 150, 'endpoint': 'inprocess://inspect-agent'},
    {'name': 'gpt-6-astra-uni-agent', 'model_type': 'llm', 'url': 'https://api.openai.com/v1',
     'revision': 'harness-bench-3f04a1e', 'action_space': 'joint_position', 'action_dim': 14,
     'control_hz': 30, 'max_horizon': 150, 'endpoint': 'inprocess://inspect-agent'},
]}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / 'scripts/offline_router.py'
    spec = importlib.util.spec_from_file_location('offline_router_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = tmp_path / 'local-runtime.yaml'
    server.write_text(yaml.safe_dump(SERVER))
    return module, server


def config(tmp_path, **keys):
    return RobotClientConfig(url='ws://offline.invalid', token='test', test=True, robot_type='yam',
                             cameras={}, control_hz=30, evaluation_dir=str(tmp_path / 'runs'),
                             policy_server_url='ws://127.0.0.1:8000', llm_api_keys=keys)


def names(choices):
    return sorted(name for name, _ in choices)


def test_llm_policies_are_left_out_by_default(offline, tmp_path):
    module, server = offline
    assert names(module.policies(server, config(tmp_path, anthropic='a', openai='o'))) == ['g05', 'pi05']


def test_with_llms_only_policies_with_a_key_are_offered(offline, tmp_path):
    module, server = offline
    module.INCLUDE_LLM = True
    choices = dict(module.policies(server, config(tmp_path, anthropic='a')))
    assert sorted(choices) == ['claude-opus-5-5-show-harness', 'g05', 'pi05']
    # An LLM is described as the Router's typed LLM descriptor, a VLA as before.
    assert choices['claude-opus-5-5-show-harness'] == {
        'url': 'https://api.anthropic.com/v1', 'revision': 'harness-bench-3f04a1e',
        'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 150,
        'model_type': 'llm', 'name': 'claude-opus-5-5-show-harness'}
    assert choices['g05']['subfolder'] == '' and 'model_type' not in choices['g05']
    assert names(module.policies(server, config(tmp_path), keys={'openai': 'o'})) == [
        'g05', 'gpt-6-astra-uni-agent', 'pi05']


def test_an_offline_llm_run_is_prepared_with_the_clients_key(offline, tmp_path, monkeypatch):
    module, server = offline
    module.INCLUDE_LLM = True
    cfg = config(tmp_path, anthropic='client-key')
    api = module.OfflineAPI(cfg, server)
    picked = {}
    monkeypatch.setattr(module.random, 'sample', lambda choices, k: [
        next(c for c in choices if c[0] == 'claude-opus-5-5-show-harness'), choices[0]])
    assignment = api.next({'track': 'open', 'inference_mode': 'local', 'robot_id': 'yam', 'instruction': 'Lift it',
                           'scene': 's', 'max_steps': 10, 'cameras': [], 'evaluator': 'e',
                           'institution': 'i', 'test': True, 'recording': False})
    run = assignment['runs'][0]
    control = module.Control(Path(cfg.evaluation_dir).resolve() / assignment['id'], run['id'])
    prepare = decode_control(asyncio.run(control.recv()))
    picked = local_preparation(prepare, cfg.llm_api_keys, cfg.policy_server_url)
    assert picked['model']['name'] == 'claude-opus-5-5-show-harness'
    assert picked['api_key'] == 'client-key'
    state = json.loads((Path(cfg.evaluation_dir) / assignment['id'] / 'offline.json').read_text())
    assert state['policies'][run['id']]['name'] == 'claude-opus-5-5-show-harness'


def test_without_enough_keyed_policies_there_is_no_pair(offline, tmp_path):
    module, server = offline
    module.INCLUDE_LLM = True
    only_llms = tmp_path / 'llms.yaml'
    only_llms.write_text(yaml.safe_dump({'models': SERVER['models'][2:]}))
    api = module.OfflineAPI(config(tmp_path, anthropic='a'), only_llms)
    with pytest.raises(module.ev.NoAssignment, match="provider's API key"):
        api.next({'track': 'open', 'inference_mode': 'local'})


HARNESS_SERVER = {'models': SERVER['models'] + [
    {'name': 'claude-fable-5-2', 'model_type': 'llm', 'url': 'https://api.anthropic.com/v1', 'revision': 'rig-v1',
     'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 150,
     'endpoint': 'inprocess://inspect-agent'},
    {'name': 'claude-fable-5-2-amp1-basic', 'model_type': 'llm', 'url': 'https://api.anthropic.com/v1',
     'revision': 'harness-bench-3f04a1e', 'action_space': 'joint_position', 'action_dim': 14,
     'control_hz': 30, 'max_horizon': 150, 'endpoint': 'inprocess://inspect-agent'},
    {'name': 'claude-fable-5-2-orah', 'model_type': 'llm', 'url': 'https://api.anthropic.com/v1',
     'revision': 'orah-281f209', 'action_space': 'joint_position', 'action_dim': 6,
     'control_hz': 30, 'max_horizon': 150, 'endpoint': 'inprocess://inspect-agent'},
]}


def test_the_harness_station_pairs_only_harnesses_for_this_robot(offline, tmp_path):
    module, _ = offline
    server = tmp_path / 'harness.yaml'
    server.write_text(yaml.safe_dump(HARNESS_SERVER))
    module.HARNESS_ONLY = True  # set by eval_gui.py --harness, with or without INCLUDE_LLM
    # No VLA (g05, pi05), no plain LLM agent (claude-fable-5-2), and no GPT harness even with an OpenAI
    # key: only Claude harnesses for YAM's 14 values, on the Anthropic key.
    assert names(module.policies(server, config(tmp_path, anthropic='a', openai='o', openrouter='r'))) == [
        'claude-fable-5-2-amp1-basic', 'claude-opus-5-5-show-harness']
    assert names(module.policies(server, config(tmp_path, openai='o', openrouter='r'))) == []
    assert [module.is_harness(n) for n in ('x-orah', 'claude-fable-5-2', '-orah', 'g05')] == [True, False, False, False]
    # One harness is not a pair, whatever else the config serves.
    api = module.OfflineAPI(config(tmp_path, openai='o'), server)
    with pytest.raises(module.ev.NoAssignment, match='two Claude harness policies'):
        api.next({'track': 'open', 'inference_mode': 'local'})


def test_the_harness_station_pairs_the_least_tested_harnesses(offline, tmp_path, monkeypatch):
    module, _ = offline
    monkeypatch.setattr(module, 'HARNESS_ONLY', True)
    choices = [('show', 'm'), ('uni', 'm'), ('amp', 'm')]

    def finish(*names):
        folder = tmp_path / (module.PREFIX + secrets.token_hex(4))
        runs = {f'run_{i}': {'name': n, 'model': 'm'} for i, n in enumerate(names)}
        module.save_state(folder, {'assignment': {}, 'finished': list(runs), 'policies': runs})

    finish('show', 'uni')
    for _ in range(20):  # amp has never run, so it is always in the next pair
        assert 'amp' in [n for n, _ in module.least_tested_pair(choices, tmp_path)]
    finish('amp', 'show')
    assert {n for n, _ in module.least_tested_pair(choices, tmp_path)} == {'uni', 'amp'}
