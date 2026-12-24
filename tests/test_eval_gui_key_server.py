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
    monkeypatch.setattr(module, 'KEY_SERVER', [])
    monkeypatch.setattr(module, 'CLAUDE_LOGIN', [True])
    monkeypatch.setattr(module, 'OFFLINE', [False])
    return module


def serve(gui, monkeypatch, status, error='', vla=True, central=True):
    config = [{'name': name, 'model_type': 'llm'} for name in status] + [{'name': 'act'}] * vla
    (gui.ARGS.server_dir / 'server.yaml').write_text(yaml.safe_dump(
        {'models': config, **({'key_server': {'url': 'http://keys:9180'}} if central else {})}))
    monkeypatch.setattr(gui.key_server, 'model_status', lambda *a: (status, error))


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
    ('noise\n' + json.dumps({'models': models(gpt='enabled')}), '', (models(gpt='enabled'), '')),
    (json.dumps({'error': 'no route'}), '', ({}, 'no route')),
    ('', 'No module named colosseum_policy_server.key_status', ({}, 'update the Policy Server: it cannot say which keys are enabled')),
    ('garbage', '', ({}, 'the key server check gave no usable answer'))])
def test_command_output(key_server, monkeypatch, stdout, stderr, expected):
    monkeypatch.setattr(key_server.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=stdout, stderr=stderr))
    assert key_server.model_status('.', 'c.yaml') == expected


@pytest.mark.parametrize('key, status', [('dream-key', 'ok'), ('', 'fail')])
def test_dream_key_is_still_checked_on_the_station(gui, monkeypatch, key, status):
    serve(gui, monkeypatch, models(gpt='enabled', gemini='no_key'))
    config = yaml.safe_load((gui.ARGS.server_dir / 'server.yaml').read_text())
    config['models'].append({'name': 'dream-1', 'model_type': 'vla', 'backend_options': {'backend': 'dreamlabs'}})
    (gui.ARGS.server_dir / 'server.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr(gui, 'KEYS', {'dream': key})
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (provider == 'dream', 'works'))
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == status
    assert {row['provider']: row['ok'] for row in gui.S.keys} == {
        'openai': True, 'google': False, 'dream': bool(key)}
    assert set(gui.trial_credentials()[0]) == {'openai'}
