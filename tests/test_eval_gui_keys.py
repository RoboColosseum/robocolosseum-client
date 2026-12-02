"""AI API keys in the eval GUI: Gemini and Dream-1 next to GPT, Grok and Claude."""
import importlib
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

KEY_VARS = ('OPENAI_API_KEY', 'XAI_API_KEY', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'DREAM_API_KEY')

GEMINI = {'name': 'gemini-4-hydrogen', 'model_type': 'llm', 'endpoint': 'inprocess://inspect-agent'}
DREAM = {'name': 'dream-1', 'model_type': 'vla', 'endpoint': 'ws://127.0.0.1:8000',
         'backend_options': {'backend': 'dreamlabs', 'robot_type': 'yam'}}
VLA = {'name': 'molmoact2-yam', 'model_type': 'vla', 'endpoint': 'http://127.0.0.1:8202'}


@pytest.fixture
def gui(tmp_path, monkeypatch):
    pytest.importorskip('fastapi', reason='The GUI is an optional extra')
    pytest.importorskip('uvicorn', reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('eval_gui')
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)  # save_keys exports them; undone after the test
    monkeypatch.setattr(module, 'KEYS', {})
    monkeypatch.setattr(module, 'KEY_OK', set())
    monkeypatch.setattr(module, 'DREAM_CREDENTIALS', tmp_path / 'dreamlabs/credentials')
    monkeypatch.setattr(module, 'ARGS', SimpleNamespace(server_dir=tmp_path, server_config='runtime.yaml',
                                                        llm_keys=tmp_path / 'local/llm-keys.env'), raising=False)
    return module


def write_models(gui, *models):
    import yaml
    (gui.ARGS.server_dir / gui.ARGS.server_config).write_text(yaml.safe_dump({'models': list(models)}))


def test_needed_providers_follow_the_policy_server_config(gui):
    write_models(gui, VLA, GEMINI, DREAM)
    assert gui.needed_providers() == {'google', 'dream'}
    write_models(gui, VLA)
    assert gui.needed_providers() == set()
    (gui.ARGS.server_dir / gui.ARGS.server_config).unlink()
    assert gui.needed_providers() == set(gui.PROVIDERS)  # unreadable config: ask for every key


def test_dream_only_config_needs_its_key_without_offering_llms(gui):
    write_models(gui, VLA, DREAM)
    assert not gui.llm_policies()  # Dream-1 runs as a VLA: the Router is offered no LLM keys
    assert gui.needed_providers() == {'dream'}


def test_save_keys_writes_gemini_and_the_dream_sdk_credentials(gui):
    creds = gui.DREAM_CREDENTIALS
    creds.parent.mkdir()
    creds.write_text('DREAM_API_URL=https://platform.example.test\nDREAM_API_KEY=old\n')
    gui.save_keys({'google': ' g-key ', 'dream': 'd-key$1', 'openai': ''})

    saved = gui.source_env(gui.ARGS.llm_keys)
    assert saved['GEMINI_API_KEY'] == 'g-key' and saved['DREAM_API_KEY'] == 'd-key$1'
    assert 'OPENAI_API_KEY' not in saved  # an empty box keeps (here: leaves out) that key
    assert stat.S_IMODE(gui.ARGS.llm_keys.stat().st_mode) == 0o600

    lines = creds.read_text().splitlines()
    assert lines[0] == 'DREAM_API_URL=https://platform.example.test'  # other lines are kept
    assert sum(ln.startswith('DREAM_API_KEY=') for ln in lines) == 1
    assert gui.source_env(creds)['DREAM_API_KEY'] == 'd-key$1'
    assert stat.S_IMODE(creds.stat().st_mode) == 0o600
    assert gui.dream_platform_url() == 'https://platform.example.test'


def test_dream_credentials_untouched_when_no_dream_key_is_entered(gui):
    gui.save_keys({'google': 'g-key', 'dream': ''})
    assert not gui.DREAM_CREDENTIALS.exists()


def test_verify_key_lists_models_for_google_and_dream(gui, monkeypatch):
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, headers))
        return SimpleNamespace(status_code=status, is_success=200 <= status < 300)

    monkeypatch.setattr(gui.httpx, 'get', fake_get)
    status = 200
    assert gui.verify_key('google', 'g') == (True, 'works')
    assert calls[-1] == ('https://generativelanguage.googleapis.com/v1beta/models', {'x-goog-api-key': 'g'})
    assert gui.verify_key('dream', 'd') == (True, 'works')
    assert calls[-1] == ('https://platform.dreamlabs.ai/v1/models', {'Authorization': 'Bearer d'})
    status = 400  # Google's answer to an invalid key
    assert gui.verify_key('google', 'g') == (False, 'rejected')
    status = 401
    assert gui.verify_key('dream', 'd') == (False, 'rejected')


def test_check_keys_flags_only_keys_a_configured_model_needs(gui, monkeypatch):
    monkeypatch.setattr(gui, 'verify_key', lambda provider, key: (True, 'works'))
    monkeypatch.setattr(gui, 'claude_login', lambda: (True, 'works'))
    write_models(gui, VLA, GEMINI, DREAM)
    gui.KEYS.update({'google': 'g'})
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'fail'
    assert 'Dream Labs · Dream-1 key missing' in gui.S.checks['keys']['detail']
    assert 'OpenAI' not in gui.S.checks['keys']['detail']  # no GPT model here, so no GPT key needed

    gui.KEYS.update({'dream': 'd'})
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'ok'
    assert {'google', 'dream'} <= gui.KEY_OK
    assert 'dream' not in gui.LLM_PROVIDERS  # never handed to the Policy Server per trial


def test_vla_only_config_still_says_when_claude_cannot_write_feedback(gui, monkeypatch):
    monkeypatch.setattr(gui, 'claude_login', lambda: (False, 'Claude Code CLI not found'))
    write_models(gui, VLA)
    gui.check_keys()
    assert gui.S.checks['keys']['status'] == 'ok'
    assert gui.S.checks['keys']['detail'].endswith('once a key or login works.')
    monkeypatch.setattr(gui, 'claude_login', lambda: (True, 'works'))
    gui.check_keys()
    assert gui.S.checks['keys']['detail'].endswith('review feedback.')
