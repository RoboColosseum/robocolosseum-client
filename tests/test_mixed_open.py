"""Exercise both paths of one Open assignment with synthetic YAM observations."""
import sys
from types import SimpleNamespace

import pytest

from colosseum_client import evaluation as ev, local_policy, robot_cli
from colosseum_client.robot_config import RobotClientConfig
from test_remote_inference import FakeClient, YAM_CAMERAS


def config(tmp_path, **kwargs):
    return RobotClientConfig(**dict(dict(url='ws://localhost:9980', token='fixture',
        policy_server_url='ws://localhost:9981', robot_type='yam', control_hz=30,
        test=True, cameras=YAM_CAMERAS, image_width=64, image_height=48,
        recording=False, instruction='Stack cups', scene='Table',
        evaluation_dir=str(tmp_path)), **kwargs))


def mixed(first):
    second = 'local' if first == 'remote' else 'remote'
    return dict(id='pair', state='pending', track='open', inference_mode='mixed',
                test=True, recording=False, robot_id='yam',
                task=dict(instruction='Stack cups', max_steps=2, cameras=list(YAM_CAMERAS)),
                runs=[dict(id='one', side='A', state='assigned', inference_mode=first),
                      dict(id='two', side='B', state='assigned', inference_mode=second)])


@pytest.mark.parametrize('first', ['local', 'remote'])
@pytest.mark.parametrize('resume', [False, True])
def test_mixed_trial_paths(tmp_path, monkeypatch, first, resume):
    assignment = mixed(first)
    if resume:
        assignment['runs'][0]['state'] = 'finished'
    executed = []
    results = []
    finished = []

    class Local(FakeClient):
        model = dict(action_space='joint_position', action_dim=14, control_hz=30)

        async def before_action(self, step):
            pass

        async def finish(self):
            finished.append('local')

    def local(config, api_url, **options):
        executed.append('local')
        return Local(14)

    def remote(url, token, **options):
        assert url == 'ws://localhost:9980' and token == 'fixture'
        assert 'llm_api_keys' not in options
        executed.append('remote')
        return FakeClient(14)

    def request(method, path, body=None):
        if path == '/reset':
            assert not resume
            return {}
        if path == '/next':
            assert not resume and body['track'] == 'open' and body['inference_mode'] == 'mixed'
            return assignment
        if path == '/assignments/pair':
            assert resume
            return assignment
        if path.endswith('/finish'):
            finished.append('remote')
        elif path.endswith('/result'):
            results.append(body)
        else:
            pytest.fail(path)

    monkeypatch.setattr(ev, 'EvalAPI', lambda cfg: SimpleNamespace(request=request, close=lambda: None))
    monkeypatch.setattr(ev, 'ColosseumClient', remote)
    monkeypatch.setattr(local_policy, 'LocalPolicyClient', local)
    monkeypatch.setattr(ev, 'ask', lambda prompt, **kw: 'tie' if 'Preference' in prompt else '')
    monkeypatch.setattr(ev, 'progress', lambda s: 0.5)
    monkeypatch.setattr(ev, 'yes_no', lambda *args: False)
    ev.run_evaluation(config(tmp_path), mixed_open=not resume, resume='pair' if resume else None)
    assert executed == finished == [r['inference_mode'] for r in assignment['runs'] if r['state'] == 'assigned']
    assert len(results) == 1 and set(results[0]['outcomes']) == {'A', 'B'}


def test_mixed_cli(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, 'argv', ['colosseum-robot', 'robot.yaml', '--mixed-open'])
    monkeypatch.setattr(RobotClientConfig, 'from_yaml', lambda path: config(tmp_path))
    monkeypatch.setattr(ev, 'run_evaluation', lambda cfg, **kw: calls.append(kw))
    robot_cli.main()
    assert calls[0]['mixed_open']


def test_invalid_config_before_reset_or_robot(tmp_path):
    with pytest.raises(ValueError, match='policy_server_url'):
        ev.run_evaluation(config(tmp_path, policy_server_url=''), mixed_open=True)
    with pytest.raises(ValueError, match='Open Track'):
        ev.run_evaluation(config(tmp_path), mixed_open=True, track='fine-tuning')
    with pytest.raises(ValueError, match='PNG'):
        ev.run_evaluation(config(tmp_path, image_encoding='png'), mixed_open=True)
    with pytest.raises(ValueError, match='mode'):
        ev.run_mode(mixed('local'), {'side': 'B'})
    assert ev.run_mode({'inference_mode': 'local'}, {}) == 'local'
    assert ev.run_mode({}, {}) == 'remote'


def test_mixed_next_declares_capability_without_credentials(tmp_path):
    import httpx

    cfg = config(tmp_path, llm_api_keys={'openai': 'fixture-local-key'})
    api = ev.EvalAPI(cfg)
    api.close()

    def respond(request):
        import json
        payload = json.loads(request.content)
        assert request.url.path == '/api/eval/next'
        assert payload['inference_mode'] == 'mixed'
        assert payload['llm_providers'] == ['openai']
        assert b'fixture-local-key' not in request.content
        assert b'policy_server_url' not in request.content
        return httpx.Response(200, json=mixed('local'))

    with httpx.Client(base_url='http://localhost', transport=httpx.MockTransport(respond)) as client:
        api.client = client
        assert api.request('POST', '/next', {'inference_mode': 'mixed'})['id'] == 'pair'
