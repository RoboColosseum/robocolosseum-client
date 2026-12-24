"""With a key server, the eval GUI needs no provider keys of its own and offers what the Policy Server serves."""
import importlib
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

MODELS = [{'name': 'gpt-6-2-astra', 'model_type': 'llm'}, {'name': 'gemini-4-neon', 'model_type': 'llm'},
          {'name': 'kimi-k3.1-pro', 'model_type': 'llm', 'backend_options': {'llm_endpoint': 'openrouter'}},
          {'name': 'dream-1', 'model_type': 'vla'}]


@pytest.fixture
def listener():
    with socket.create_server(('127.0.0.1', 0)) as server:
        yield f'http://127.0.0.1:{server.getsockname()[1]}'


@pytest.fixture
def gui(tmp_path, monkeypatch):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    for name in ('fastapi', 'uvicorn'):
        pytest.importorskip(name, reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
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


def serve(gui, tmp_path, url, mode=0o600, models=MODELS):
    secret = tmp_path / 'key.secret'
    secret.write_text('secret\n')
    secret.chmod(mode)
    (tmp_path / 'server.yaml').write_text(yaml.safe_dump({'models': models, 'key_server': {
        'url': url, 'device_id': 'station-1', 'secret_file': str(secret)}}))


def test_key_server_replaces_local_keys(gui, tmp_path, listener, monkeypatch):
    monkeypatch.setattr(gui, 'verify_key', lambda *a: pytest.fail('a local key was checked'))
    serve(gui, tmp_path, listener)
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'ok'
    assert [row['provider'] for row in gui.S.keys] == ['openai', 'google', 'openrouter']
    keys, logins = gui.trial_credentials()
    assert set(keys) == {'openai', 'google', 'moonshot'} and logins == {}
    assert set(keys.values()) == {'from-key-server'}  # never the local key


@pytest.mark.parametrize('problem', ['unreachable', 'secret_mode', 'no_secret'])
def test_problem_fails_the_check_and_offers_no_llm(gui, tmp_path, listener, problem):
    if problem == 'unreachable':
        with socket.create_server(('127.0.0.1', 0)) as closed:
            listener = f'http://127.0.0.1:{closed.getsockname()[1]}'
    serve(gui, tmp_path, listener, mode=0o644 if problem == 'secret_mode' else 0o600)
    if problem == 'no_secret':
        (tmp_path / 'key.secret').unlink()
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'fail'
    assert gui.trial_credentials() == ({}, {})


def test_without_the_section_local_keys_are_used(gui, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'CLAUDE_LOGIN', [False])
    (tmp_path / 'server.yaml').write_text(yaml.safe_dump({'models': MODELS}))
    assert gui.trial_credentials() == ({'openai': 'local-key'}, {})


@pytest.mark.parametrize('key, status', [('dream-key', 'ok'), ('', 'fail')])
def test_dream_key_is_still_checked_on_the_station(gui, tmp_path, listener, monkeypatch, key, status):
    monkeypatch.setattr(gui, 'KEYS', {'dream': key})
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (provider == 'dream', 'works'))
    dream = {'name': 'dream-1', 'model_type': 'vla', 'backend_options': {'backend': 'dreamlabs'}}
    serve(gui, tmp_path, listener, models=[MODELS[0], dream])
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == status
    assert [row['provider'] for row in gui.S.keys] == ['openai', 'dream']
    assert set(gui.trial_credentials()[0]) == {'openai'}
