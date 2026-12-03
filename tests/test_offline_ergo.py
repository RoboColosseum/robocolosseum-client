"""Offline evals can draw amazon-ergo, which runs on the Policy Server host's Kiro login."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from colosseum_client.llm_credentials import local_preparation

spec = importlib.util.spec_from_file_location('offline_router', Path(__file__).parents[1] / 'scripts/offline_router.py')
offline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offline)

LLM = dict(model_type='llm', revision='rig-v1', action_space='joint_position', action_dim=6,
           control_hz=10, max_horizon=150, endpoint='inprocess://inspect-agent')
MODELS = [
    dict(name='pi05', url='https://huggingface.co/lerobot/pi05', revision='a' * 40,
         action_space='joint_position', action_dim=6, control_hz=30, max_horizon=50,
         endpoint='http://127.0.0.1:9101'),
    dict(LLM, name='amazon-ergo-capx', url='https://kiro.dev'),
    dict(LLM, name='grok-4.7', url='https://api.x.ai/v1'),
    dict(LLM, name='amazon-ergo-yam', url='https://kiro.dev', action_dim=14),
]


def test_offline_draws_amazon_ergo_only_with_the_kiro_login(tmp_path):
    server_config = tmp_path / 'server.yaml'
    server_config.write_text(yaml.safe_dump({'models': MODELS}))

    plain = offline.policies(server_config, SimpleNamespace(robot_type='so101', llm_account_logins={}))
    assert [name for name, _ in plain] == ['pi05']

    robot = SimpleNamespace(robot_type='so101', llm_account_logins={'kiro': 'kiro-cli'})
    picked = dict(offline.policies(server_config, robot))
    assert list(picked) == ['pi05', 'amazon-ergo-capx']  # grok needs a key; the YAM entry is 14-D
    assert 'model_type' not in picked['pi05']
    ergo = picked['amazon-ergo-capx']
    # What the Policy Server matches an LLM on (its public_spec) plus the Router's subfolder.
    assert ergo == {'url': 'https://kiro.dev', 'revision': 'rig-v1', 'action_space': 'joint_position',
                    'action_dim': 6, 'control_hz': 10, 'max_horizon': 150, 'subfolder': '',
                    'model_type': 'llm', 'name': 'amazon-ergo-capx'}
    prepared = local_preparation({'model': ergo}, {}, 'ws://127.0.0.1:8000',
                                 account_logins=robot.llm_account_logins)
    assert json.loads(prepared['message'])['client_options']['auth_method'] == 'kiro-cli'


def test_offline_policy_puts_one_model_in_every_pair(tmp_path, monkeypatch):
    import pytest
    server_config = tmp_path / 'server.yaml'
    server_config.write_text(yaml.safe_dump({'models': MODELS + [dict(MODELS[0], name='g05', endpoint='http://127.0.0.1:9104')]}))
    robot = SimpleNamespace(robot_type='so101', llm_account_logins={'kiro': 'kiro-cli'},
                            evaluation_dir=str(tmp_path / 'evals'))
    api = offline.OfflineAPI(robot, server_config)
    body = dict(track='open', inference_mode='local', robot_id='r', instruction='Pick the cube', scene='s',
                max_steps=10, cameras=[], evaluator='e', institution='NUS', test=False, recording=False)
    monkeypatch.setenv('OFFLINE_POLICY', 'amazon-ergo-capx')
    sides = set()
    for _ in range(12):
        a = api.next(body)
        names = [p['name'] for p in offline.load_state(tmp_path / 'evals' / a['id'])['policies'].values()]
        assert 'amazon-ergo-capx' in names and len(set(names)) == 2
        sides.add(names.index('amazon-ergo-capx'))
    assert sides == {0, 1}  # Ergo is not always side A
    monkeypatch.setenv('OFFLINE_POLICY', 'grok-4.7')  # needs a key, so it is not offline
    with pytest.raises(offline.ev.NoAssignment, match='choose one of: pi05, amazon-ergo-capx, g05'):
        api.next(body)
