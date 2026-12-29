"""With a key server, the eval GUI needs no provider keys of its own and offers only enabled ones."""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

GPT, GEMINI, KIMI, DEEPSEEK = 'gpt-6-2-astra', 'gemini-4-neon', 'kimi-k3.1-pro', 'deepseek-v4.1-flash-1017'
PROVIDER = {GPT: 'openai', GEMINI: 'google', KIMI: 'openrouter', DEEPSEEK: 'openrouter'}


def models(**status):
    names = {'gpt': GPT, 'gemini': GEMINI, 'kimi': KIMI, 'deepseek': DEEPSEEK}
    return {names[k]: {'provider': PROVIDER[names[k]], 'status': v} for k, v in status.items()}


@pytest.fixture
def key_server(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('key_server')


@pytest.fixture
def gui(tmp_path, monkeypatch, key_server):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    for name in ('fastapi', 'uvicorn'):
        pytest.importorskip(name, reason='The GUI is an optional extra')
    module = importlib.import_module('eval_gui')
    monkeypatch.setattr(module, 'ARGS', SimpleNamespace(server_dir=tmp_path, server_config='server.yaml'),
                        raising=False)
    monkeypatch.setattr(module, 'S', module.State())
    monkeypatch.setattr(module, 'KEYS', {'openai': 'local-key'})
    monkeypatch.setattr(module, 'KEY_OK', {'openai'})
    monkeypatch.setattr(module, 'KEY_SERVER', {})
    monkeypatch.setattr(module, 'CLAUDE_LOGIN', [True])
    monkeypatch.setattr(module, 'OFFLINE', [False])
    return module


def serve(gui, monkeypatch, status, error='', vla=True, central=True, dream=None):
    config = [{'name': name, 'model_type': 'llm'} for name in status] + [{'name': 'act'}] * vla
    (gui.ARGS.server_dir / 'server.yaml').write_text(yaml.safe_dump(
        {'models': config, **({'key_server': {'url': 'http://keys:9180'}} if central else {})}))
    monkeypatch.setattr(gui.key_server, 'model_status', lambda *a: (status, dream, error))


# ---- which providers the Router is offered
@pytest.mark.parametrize('status, offered', [
    (dict(gpt='enabled', gemini='enabled', kimi='enabled'), {'openai', 'google', 'moonshot'}),
    (dict(gpt='enabled', gemini='no_key', kimi='paused'), {'openai'}),
    (dict(gpt='paused', gemini='no_key'), set()),
    (dict(deepseek='enabled', kimi='enabled'), {'openrouter', 'moonshot'}),
    ({}, set())])
def test_only_enabled_providers_are_offered(key_server, status, offered):
    status = models(**status)
    assert set(key_server.offered(status)) == offered
    assert all(status[name]['status'] != 'enabled' for name in key_server.left_out(status))


def test_openrouter_is_not_offered_when_it_would_cover_a_disabled_model(key_server):
    status = models(deepseek='enabled', kimi='no_key')
    status[KIMI]['provider'] = 'moonshot'  # its own key, which is missing
    assert key_server.offered(status) == []


# ---- the Setup page and a recording
def test_key_server_replaces_local_keys(gui, monkeypatch):
    monkeypatch.setattr(gui, 'verify_key', lambda *a: pytest.fail('a local key was checked'))
    serve(gui, monkeypatch, models(gpt='enabled', kimi='no_key', gemini='paused'))
    gui.check_keys()
    check = gui.S.checks['keys']
    assert check['status'] == 'ok' and KIMI in check['detail'] and GEMINI in check['detail'] and GPT not in check['detail']
    assert {row['provider']: row['ok'] for row in gui.S.keys} == {'openai': True, 'openrouter': False, 'google': False}
    assert gui.trial_credentials() == ({'openai': 'from-key-server'}, {})  # never the local key


@pytest.mark.parametrize('status, error', [(dict(gpt='paused', kimi='no_key'), ''), ({}, 'unreachable')])
def test_no_enabled_key_or_no_answer_offers_no_llm(gui, monkeypatch, status, error):
    serve(gui, monkeypatch, models(**status), error)
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'fail'
    assert gui.trial_credentials() == ({}, {})


def record(gui, monkeypatch):
    asked = []
    monkeypatch.setattr(gui, 'CONFIG', SimpleNamespace(scene='', evaluator='', max_trial_steps=5), raising=False)
    monkeypatch.setattr(gui, 'replace', lambda config, **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gui.record_evals, 'record', lambda config, **kw: asked.append(config) or 'ev')
    assert gui.HW.acquire(blocking=False)
    gui.record_thread({})
    assert gui.HW.acquire(blocking=False)  # the cameras and arms are free again
    gui.HW.release()
    return asked


def test_a_key_paused_after_the_check_is_not_offered(gui, monkeypatch):
    serve(gui, monkeypatch, models(gpt='enabled', gemini='enabled'))
    gui.check_keys()
    serve(gui, monkeypatch, models(gpt='enabled', gemini='paused'))
    assert set(record(gui, monkeypatch)[0].llm_api_keys) == {'openai'}


def test_nothing_is_recorded_when_every_policy_needs_a_disabled_key(gui, monkeypatch):
    serve(gui, monkeypatch, models(gpt='paused'), vla=False)
    assert record(gui, monkeypatch) == [] and gui.S.run['phase'] == 'error'
    serve(gui, monkeypatch, models(gpt='paused'), vla=True)  # the Router can still assign the others
    assert record(gui, monkeypatch)[0].llm_api_keys == {}


def test_without_the_section_local_keys_are_used(gui, monkeypatch):
    monkeypatch.setattr(gui, 'CLAUDE_LOGIN', [False])
    serve(gui, monkeypatch, models(gpt='enabled'), central=False)
    assert gui.trial_credentials() == ({'openai': 'local-key'}, {})


# ---- asking the Policy Server's command
@pytest.mark.parametrize('stdout, stderr, expected', [
    ('noise\n' + json.dumps({'models': models(gpt='enabled')}), '', (models(gpt='enabled'), None, '')),
    (json.dumps({'error': 'no route', 'models': models(gpt='unreachable'),
                 'vla_models': {'dream-1': {'provider': 'dream', 'status': 'unreachable'}}}), '',
     (models(gpt='unreachable'), 'unreachable', 'no route')),
    (json.dumps({'error': 'no route'}), '', ({}, None, 'no route')),
    ('', 'No module named colosseum_policy_server.key_status', ({}, None, 'update the Policy Server: it cannot say which keys are enabled')),
    ('garbage', '', ({}, None, 'the key server check gave no usable answer'))])
def test_command_output(key_server, monkeypatch, stdout, stderr, expected):
    monkeypatch.setattr(key_server.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=stdout, stderr=stderr))
    assert key_server.model_status('.', 'c.yaml') == expected


# ---- this station's own keys
def test_own_key_is_used_only_where_the_key_server_has_none(gui, monkeypatch):
    monkeypatch.setattr(gui, 'KEYS', {'openai': 'my-gpt', 'google': 'my-gemini', 'openrouter': 'my-router'})
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (True, 'works'))
    serve(gui, monkeypatch, models(gpt='enabled', gemini='paused', kimi='no_key'))
    gui.check_keys()
    assert gui.trial_credentials() == ({'openai': 'from-key-server', 'moonshot': 'my-router'}, {})
    check = gui.S.checks['keys']
    assert check['status'] == 'ok' and GEMINI in check['detail'] and KIMI not in check['detail']


@pytest.mark.parametrize('works', [True, False])
def test_own_keys_are_used_while_the_key_server_is_unreachable(gui, monkeypatch, works):
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (works, 'works' if works else 'rejected'))
    serve(gui, monkeypatch, models(gpt='unreachable', gemini='unreachable'), 'no route')
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == ('ok' if works else 'fail')
    assert gui.trial_credentials() == ({'openai': 'local-key'} if works else {}, {})


@pytest.mark.parametrize('central, key, status, source', [
    ('enabled', '', 'ok', 'Key server'), ('no_key', 'dream-key', 'ok', 'API key'), ('no_key', '', 'fail', 'Key server'),
    ('paused', 'dream-key', 'fail', 'Key server'), (None, 'dream-key', 'ok', 'API key'), (None, '', 'fail', 'Key server')])
def test_dream_key_comes_from_the_key_server_or_the_station(gui, monkeypatch, central, key, status, source):
    serve(gui, monkeypatch, models(gpt='enabled', gemini='no_key'), dream=central)
    config = yaml.safe_load((gui.ARGS.server_dir / 'server.yaml').read_text())
    config['models'].append({'name': 'dream-1', 'model_type': 'vla', 'backend_options': {'backend': 'dreamlabs'}})
    (gui.ARGS.server_dir / 'server.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr(gui, 'KEYS', {'dream': key})
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (provider == 'dream', 'works'))
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == status
    row = next(row for row in gui.S.keys if row['provider'] == 'dream')
    assert (row['ok'], row['source']) == (status == 'ok', source)
    assert set(gui.trial_credentials()[0]) == {'openai'}  # never sent by the Client


def test_a_refused_station_is_not_hidden_by_its_own_dream_key(gui, monkeypatch):
    serve(gui, monkeypatch, {}, 'refused this device')
    (gui.ARGS.server_dir / 'server.yaml').write_text(yaml.safe_dump({'key_server': {}, 'models': [
        {'name': 'dream-1', 'backend_options': {'backend': 'dreamlabs'}}]}))
    monkeypatch.setattr(gui, 'KEYS', {'dream': 'dream-key'})
    monkeypatch.setattr(gui, 'verify_key', lambda *a: (True, 'works'))
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'fail' and 'refused this device' in gui.S.checks['keys']['detail']


# ---- the review feedback
@pytest.fixture
def feedback(gui, monkeypatch):
    """Press "Write from my observations"; returns (what the Policy Server was asked, press)."""
    asked = []
    monkeypatch.setattr(gui, 'known', lambda eid: eid)
    monkeypatch.setattr(gui.rv, 'load', lambda eid: {'assignment': {}})
    monkeypatch.setattr(gui.rv, 'runs', lambda d: [])
    monkeypatch.setattr(gui, 'feedback_with_local_key', lambda prompt: 'local text')
    factors = {f: 'none' if f == 'safety' else 'tie' for f in gui.FACTORS}

    def press(answer, central=True):
        serve(gui, monkeypatch, models(gpt='enabled'), central=central)
        monkeypatch.setattr(gui.key_server, 'write_feedback', lambda *a: asked.append(a) or answer)
        return gui.generate_feedback('ev-1', {'notes': {'A': 'fell'}, 'factors': factors})['feedback']
    return asked, press


def test_feedback_comes_from_the_key_servers_claude_key(gui, feedback):
    asked, press = feedback
    assert press(('central text', '', False)) == 'central text'
    assert asked[0][:2] == (gui.ARGS.server_dir, 'server.yaml') and asked[0][3] == 'ev-1'


def test_feedback_uses_the_stations_key_only_when_allowed(gui, feedback):
    _, press = feedback
    assert press(('', 'no key', True)) == 'local text'
    with pytest.raises(gui.HTTPException, match='paused'):
        press(('', 'paused', False))


def test_a_rejected_local_key_says_why_it_was_used(gui, feedback, monkeypatch):
    def rejected(prompt):
        raise gui.HTTPException(502, 'The Anthropic key was rejected')
    monkeypatch.setattr(gui, 'feedback_with_local_key', rejected)
    with pytest.raises(gui.HTTPException) as caught:
        feedback[1](('', 'no route', True))
    assert 'no route' in caught.value.detail and 'rejected' in caught.value.detail


def test_feedback_without_a_key_server_or_with_a_relay_stays_local(gui, feedback, monkeypatch):
    asked, press = feedback
    assert press(('central text', '', False), central=False) == 'local text'
    monkeypatch.setattr(gui, 'relay_url', lambda provider: 'https://relay/v1')
    assert press(('central text', '', False)) == 'local text' and asked == []


@pytest.mark.parametrize('stdout, stderr, expected', [
    ('noise\n{"text": "Policy A"}', '', ('Policy A', '', False)),
    ('{"error": "none", "code": "no_key"}', '', ('', 'none', True)),
    ('{"error": "paused", "code": "provider_not_allowed"}', '', ('', 'paused', False)),
    ('{"error": "rejected", "code": "claude"}', '', ('', 'rejected', False)),
    ('garbage', '', ('', 'the Policy Server gave no usable answer', False))])
def test_feedback_command_output(key_server, monkeypatch, stdout, stderr, expected):
    ran = []
    monkeypatch.setattr(key_server.subprocess, 'run',
                        lambda command, **k: ran.append((command, k)) or SimpleNamespace(stdout=stdout, stderr=stderr))
    assert key_server.write_feedback('.', 'c.yaml', 'my notes', 'ev-1') == expected
    assert ran[0][1]['input'] == 'my notes' and 'my notes' not in ran[0][0]  # not visible in the process list


def test_an_old_policy_server_allows_the_local_key(key_server, monkeypatch):
    monkeypatch.setattr(key_server.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        stdout='', stderr='No module named colosseum_policy_server.review_feedback'))
    text, error, local = key_server.write_feedback('.', 'c.yaml', 'x', 'ev-1')
    assert (text, local) == ('', True) and 'update the Policy Server' in error
