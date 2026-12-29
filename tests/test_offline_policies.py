"""offline_policies: the Policy Server models that offline mode picks A and B from."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from colosseum_client.robot_config import RobotClientConfig


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('offline_router')


def load(tmp_path, setting=''):
    path = tmp_path / 'robot.yaml'
    path.write_text('url: ws://localhost\ntoken: test\ncameras: {head_image: "123"}\n' + setting)
    return RobotClientConfig.from_yaml(path)


def model(name, model_type=None, action_dim=6):
    return {'name': name, **({'model_type': model_type} if model_type else {}), 'url': 'https://example.invalid/m',
            'revision': 'rig-v1', 'action_space': 'joint_position', 'action_dim': action_dim, 'control_hz': 10,
            'max_horizon': 150}


@pytest.fixture
def server(tmp_path):
    path = tmp_path / 'server.yaml'
    path.write_text(yaml.safe_dump({'models': [model('pi05'), model('molmoact2', 'vla'), model('gpt-6-astra', 'llm'),
                                               model('gpt-6-2-astra', 'llm'), model('yam-only', action_dim=14)]}))
    return path


def rig(*names):
    return SimpleNamespace(robot_type='so101', offline_policies=names)


@pytest.mark.parametrize('setting, expected', [
    ('', ()), ('offline_policies:', ()), ('offline_policies: []', ()),
    ('offline_policies: [pi05, " gpt-6-astra ", pi05]', ('pi05', 'gpt-6-astra'))])
def test_config(tmp_path, setting, expected):
    assert load(tmp_path, setting).offline_policies == expected


@pytest.mark.parametrize('value', ['pi05', '{pi05: true}', '[1]', '[""]', '[pi05, null]'])
def test_config_must_be_a_list_of_names(tmp_path, value):
    with pytest.raises(ValueError, match='offline_policies must be a list'):
        load(tmp_path, f'offline_policies: {value}')


def test_without_the_list_every_local_vla_is_offered(offline, server, monkeypatch):
    monkeypatch.setenv('OFFLINE_INCLUDE_LLM', '1')  # the old switch does nothing
    assert [name for name, _ in offline.policies(server, rig())] == ['pi05', 'molmoact2']
    assert offline.missing(server, rig()) == []


def test_exactly_the_listed_models_are_offered(offline, server):
    picked = dict(offline.policies(server, rig('gpt-6-astra', 'pi05')))
    assert set(picked) == {'gpt-6-astra', 'pi05'}
    # An LLM is matched by type and name as well, as the Router sends it.
    assert (picked['gpt-6-astra']['model_type'], picked['gpt-6-astra']['name']) == ('llm', 'gpt-6-astra')
    assert 'subfolder' not in picked['gpt-6-astra']
    assert picked['pi05']['subfolder'] == '' and 'model_type' not in picked['pi05']


def test_missing_names_absent_models_and_those_for_another_robot(offline, server):
    assert offline.missing(server, rig('pi05', 'typo', 'yam-only')) == ['typo', 'yam-only']


def test_an_eval_gets_two_of_the_listed_models(offline, server, tmp_path):
    config = SimpleNamespace(**vars(rig('gpt-6-astra', 'gpt-6-2-astra')), evaluation_dir=str(tmp_path / 'evals'))
    body = {'track': 'open', 'inference_mode': 'local', 'robot_id': 'so101', 'instruction': 'x', 'scene': '',
            'max_steps': 5, 'cameras': [], 'evaluator': '', 'institution': '', 'test': True, 'recording': True}
    a = offline.OfflineAPI(config, server).request('POST', '/next', body)
    state = offline.load_state(tmp_path / 'evals' / a['id'])
    assert {p['model']['name'] for p in state['policies'].values()} == {'gpt-6-astra', 'gpt-6-2-astra'}
